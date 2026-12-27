"""BOT 管理器：生命周期、多 BOT 编排、控制台动作（策划案 §10 L2）。"""
from __future__ import annotations

import asyncio
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core import antiai
from ..core.emotion import mood_of
from ..core.llm import Brain, LLMError
from ..core.logging_setup import BUS, get_logger
from ..core.media import MediaService
from ..core.memory import MemoryStore
from ..core.persona import STAGE_PROMPTS, load_persona
from ..core.storage import Database
from ..core.utils import now, truncate
from ..settings import Settings, TASK_REPLY
from .bot import BotRuntime
from .connection import BoxIMConnection
from .output import OutputPlanner
from .scheduler import Scheduler

log = get_logger("manager")


class BotManager:
    """管理一个或多个 BOT 的生命周期。"""

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="humanbot")
        self._bots: List[BotRuntime] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ticker: Optional[threading.Thread] = None
        self._running = False
        self._is_group_ids: set = set()

        # 供控制台直接使用的共享组件（取第一个 BOT 的）
        self.brain: Optional[Brain] = None
        self.memory: Optional[MemoryStore] = None
        self.media: Optional[MediaService] = None
        self.stickers: Any = None
        self.interest: Any = None

    # ------------------------------------------------------------------

    def start(self, loop: asyncio.AbstractEventLoop) -> bool:
        """按配置启动 1~N 个账号。

        单个账号失败不影响其他账号继续跑——多开时一个号掉线了
        不该把别的号也拖下水。
        """
        self._loop = loop

        accounts = self.settings.boxim.account_list()
        if not accounts:
            log.error("未配置任何 BoxIM 账号，BOT 不会启动")
            return False

        for acct in accounts:
            cfg = self.settings.boxim.for_account(acct)
            rt = BotRuntime(self.settings, self.db, self.pool, boxim=cfg)
            try:
                ok = rt.start(loop)
            except Exception as exc:  # noqa: BLE001
                log.exception("账号 %s 启动异常: %s", acct["username"], exc)
                ok = False
            if not ok:
                log.error("账号 %s 启动失败，跳过", acct["username"])
                continue
            self._bots.append(rt)

        if not self._bots:
            log.error("所有账号都启动失败")
            return False

        first = self._bots[0]
        self.brain = first.brain
        self.memory = first.memory
        self.media = first.media
        self.stickers = first.stickers
        self.interest = first.interest
        self._running = True
        self._start_ticker()
        log.info("已启动 %d 个 BOT：%s", len(self._bots),
                 ", ".join(str(b.bot_id) for b in self._bots))
        return True

    def _start_ticker(self) -> None:
        """后台心跳：状态推进、生活事件、主动消息。"""
        def _tick() -> None:
            last_life = 0.0
            last_sticker_sync = time.time()
            while self._running:
                time.sleep(20)
                try:
                    for rt in self._bots:
                        if not rt.bot_id:
                            continue
                        st = rt.emotion.state(rt.bot_id, 0, "private")
                        rt.emotion.tick(st)
                        if rt.sleep:
                            rt.sleep.check_transition(
                                rt.bot_id, st.emotion.energy, st.emotion.pleasure)
                            rt.cycle.tick() if rt.cycle else None
                        # 每 ~2 分钟跑一次生活事件
                        if time.time() - last_life > 120:
                            rt.account.tick_life_events()
                            rt.account.tick_script_events()
                            # 换头像（低频）
                            hd = rt.account.maybe_update_head(
                                mood_of(st.emotion, __import__("datetime").datetime.now().hour),
                                rt.media)
                            if hd and rt.conn:
                                rt.conn.set_head_image(hd)
                        # 主动消息
                        self._check_proactive(rt)
                        # 主动骚扰：群里刷屏 / 主动私聊 / 主动语音 / 主动外呼
                        # （默认关闭，由 harass.enabled 控制）
                        try:
                            rt.harass.tick()
                        except Exception as exc:
                            log.debug("主动骚扰检查异常: %s", exc)
                        # 主动外呼（默认关，call.proactive_enabled 控制）
                        try:
                            rt.check_proactive_call()
                        except Exception as exc:
                            log.debug("主动呼叫检查异常: %s", exc)
                    if time.time() - last_life > 120:
                        last_life = time.time()
                    # 自动重连守护：检测到非睡眠掉线就拉起来
                    if self.db.get_setting("auto_reconnect") == "1":
                        for rt in self._bots:
                            try:
                                conn = rt.conn
                                if conn is None:
                                    continue
                                asleep = bool(rt.sleep and
                                              rt.sleep.state_of(rt.bot_id) == "ASLEEP")
                                if asleep:
                                    continue  # 主动休眠断开的不算掉线
                                if not conn.connected or not conn.listening:
                                    log.info("检测到 %s 掉线，自动重连…",
                                             conn.nickname or rt.bot_id)
                                    conn.reconnect()
                            except Exception as exc:
                                log.debug("自动重连检查异常: %s", exc)
                    # 表情目录按配置间隔刷新（默认 24 小时）
                    interval = max(600.0, float(
                        getattr(self.settings.sticker, "sync_interval_sec", 86400)))
                    if time.time() - last_sticker_sync > interval:
                        for rt in self._bots:
                            try:
                                if rt.stickers:
                                    rt.stickers.sync()
                            except Exception as exc:
                                log.debug("表情目录刷新失败: %s", exc)
                        last_sticker_sync = time.time()
                except Exception as exc:
                    log.debug("心跳异常: %s", exc)

        self._ticker = threading.Thread(target=_tick, daemon=True,
                                        name="humanbot-ticker")
        self._ticker.start()
        log.info("后台心跳已启动")

    def _check_proactive(self, rt: BotRuntime) -> None:
        """检查所有私聊会话，判断是否该主动找人。"""
        for conv in self.db.conversations_of(rt.bot_id):
            if conv["chat_type"] != "private":
                continue
            try:
                peer = int(conv["peer_id"])
                last_ts = int(conv["last_ts"] or 0)
                # 从没聊过的会话不主动（避免把好友列表挨个骚扰一遍）
                if last_ts <= 0:
                    continue
                hours = (now() - last_ts) / 3600.0
                # 只在对方在线时考虑
                online = {int(f.get("id") or 0) for f in rt.conn.get_online_friends()} \
                    if rt.conn else set()
                if peer not in online:
                    continue
                st = rt.emotion.state(rt.bot_id, peer, "private")
                import datetime as _dt
                ok, line = rt.account.should_proactive(
                    peer, is_online=True, hours_since=hours,
                    relation=st.relation, hour=_dt.datetime.now().hour,
                    ignored=rt.account._ignored_streak.get(peer, 0),
                )
                if ok and line:
                    rt._send_planned(peer, line, "private", st)
            except Exception as exc:
                log.debug("主动消息检查异常: %s", exc)

    # ------------------------------------------------------------------

    def bots(self) -> List[BotRuntime]:
        return self._bots

    def all_status(self) -> List[Dict[str, Any]]:
        out = []
        for b in self._bots:
            if not b.bot_id:
                continue
            d = b.status()
            # 关系阶段的展示名在 persona 里定义，这里补齐
            try:
                from ..core.persona import STAGE_LABELS
                d["stage_label"] = STAGE_LABELS.get(d.get("relation", ""), "")
            except Exception:
                d["stage_label"] = d.get("relation", "")
            out.append(d)
        return out

    def _first(self) -> Optional[BotRuntime]:
        for b in self._bots:
            if b.bot_id:
                return b
        return None

    def _bot(self, bot_id: int = 0) -> Optional[BotRuntime]:
        """按 id 取 BOT；0 或找不到时退回第一个。控制台多实例操作都走这里。"""
        if bot_id:
            for b in self._bots:
                if b.bot_id == bot_id:
                    return b
        return self._first()

    def reload_settings(self) -> None:
        """重新加载配置（热更新）。"""
        from ..settings import Settings as _S
        new = _S.load()
        # 保留运行时账号密码
        if not new.boxim.password:
            new.boxim.password = self.settings.boxim.password
        new.boxim.username = new.boxim.username or self.settings.boxim.username
        self.settings = new
        for b in self._bots:
            # 各实例的专属 overrides 要保留，否则「疯癫」实例会被
            # 热更新成跟其他实例一样的行为
            b.settings = new.derive(b.overrides, boxim=b.boxim)
            b.brain.reload(b.settings)
            b.memory.settings = b.settings
            b.media.cfg = b.settings.media
            b.output.cfg = b.settings.humanize
            if b.scheduler:
                b.scheduler.cfg = b.settings.humanize
                b.scheduler.gcfg = b.settings.group
            if b.sleep:
                b.sleep.cfg = b.settings.sleep
            if b.cycle:
                b.cycle.cfg = b.settings.physio
            if b.account:
                b.account.cfg = b.settings.humanize
            if b.voice:
                b.voice.cfg = b.settings.voice
                b.voice.call_cfg = b.settings.call
        if self.brain:
            self.brain.reload(new)
        log.info("配置已热更新")

    def reload_persona(self) -> None:
        """人设热更新：每个 BOT 从自己的人设文件重载。

        多账号性格不同时，控制台改的是全局 persona_file，
        只有跟全局文件一致的 BOT 才会跟着变，专属人设不受影响。
        """
        global_file = str(Path(self.settings.persona_file).resolve())
        for b in self._bots:
            try:
                p = load_persona(b.persona_file)
            except Exception as exc:
                log.warning("人设重载失败 bot=%s: %s", b.bot_id, exc)
                continue
            same_file = str(Path(b.persona_file).resolve()) == global_file
            b.persona = p
            b.account.persona = p
            if b.cycle:
                b.cycle.active = bool(p.physio_enabled
                                      and self.settings.physio.enabled)
            log.info("人设已重载 bot=%s：%s（%s）",
                     b.bot_id, p.name,
                     "全局" if same_file else "专属")
        BUS.publish("persona", {"event": "reloaded"})

    # ------------------------------------------------------------------
    # 控制台动作
    # ------------------------------------------------------------------

    def mute(self, bot_id: int, chat_id: int, is_group: bool) -> None:
        for b in self._bots:
            if b.bot_id == bot_id and b.scheduler:
                b.scheduler.mute(bot_id, chat_id, is_group)

    def unmute(self, bot_id: int, chat_id: int, is_group: bool) -> None:
        for b in self._bots:
            if b.bot_id == bot_id and b.scheduler:
                b.scheduler.unmute(bot_id, chat_id, is_group)

    def is_muted(self, bot_id: int, chat_id: int, is_group: bool) -> bool:
        for b in self._bots:
            if b.bot_id == bot_id and b.scheduler:
                return b.scheduler.is_muted(bot_id, chat_id, is_group)
        return False

    def manual_send(self, peer_id: int, text: str, chat_type: str = "private",
                    bot_id: int = 0) -> bool:
        """控制台手动发消息（仍走拟人延迟）。bot_id=0 用第一个实例。"""
        b = self._bot(bot_id)
        if b is None:
            return False
        st = b.emotion.state(b.bot_id, peer_id, chat_type)
        n = b._send_planned(peer_id, text, chat_type, st)
        return n > 0

    def manual_send_image(self, peer_id: int, prompt: str,
                          chat_type: str = "private",
                          bot_id: int = 0) -> Optional[str]:
        b = self._bot(bot_id)
        if b is None or not b.conn:
            return None
        path = b.media.generate(prompt)
        if not path:
            return None
        b.conn.send_image(peer_id, path, chat_type == "group")
        return path

    def _persist_instance_overrides(self, bot: Any, section: str,
                                     cfg: Any) -> None:
        """把某个实例的配置段写回它的账号 overrides，并落盘。

        控制台改单实例的行为（比如给「疯癫」打开刷屏）时用这个，
        这样重启后不会被全局配置冲掉。
        """
        username = getattr(bot.boxim, "username", "")
        if not username:
            return
        accounts = self.settings.boxim.accounts
        for acct in accounts:
            if acct.get("username") != username:
                continue
            ov = acct.get("overrides")
            if not isinstance(ov, dict):
                ov = {}
                acct["overrides"] = ov
            ov[section] = dict(cfg.__dict__)
            bot.overrides = ov
            break
        else:
            # 账号不在配置里（控制台临时加的），只改运行时
            bot.overrides = dict(bot.overrides or {})
            bot.overrides[section] = dict(cfg.__dict__)
            return
        try:
            self.settings.save()
            log.info("实例 %s 的 %s 配置已写回 config.yaml",
                     username, section)
        except Exception as exc:
            log.warning("写回配置失败: %s", exc)

    def _group_manage(self, b: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
        """群管理（建群 / 拉人 / 查成员 / 列群）。

        走进程内已有的 BoxIM 会话，不重新登录——重新登录会把
        正在跑的实例顶下线。
        """
        im = getattr(b.conn, "im", None) if b.conn else None
        if im is None:
            return {"ok": False, "error": "实例未连接"}
        op = str(payload.get("op") or "list")
        try:
            if op == "list":
                gs = im.get_groups() or []
                return {"ok": True, "groups": [
                    {"id": g.id, "name": g.name,
                     "member_count": g.member_count} for g in gs]}
            if op == "create":
                name = str(payload.get("name") or "发癫小群")
                uids = payload.get("user_ids") or []
                if isinstance(uids, (str, int)):
                    uids = [uids]
                uids = [int(u) for u in uids]
                # 服务端 /api/group/create 恒返回 500「系统繁忙」，
                # 可用的入口是 /api/group/new（必须带 userIds）。
                from urllib.parse import urljoin
                http = im._http
                resp = http.session.request(
                    "POST", urljoin(http._config.base_url, "/api/group/new"),
                    json={"name": name, "userIds": uids},
                    headers=http._build_headers(None), timeout=20,
                    verify=http._config.ssl_verify)
                data = resp.json()
                if data.get("code") != 200:
                    return {"ok": False,
                            "error": data.get("message") or "建群失败"}
                g = data.get("data") or {}
                return {"ok": True, "group_id": g.get("id"),
                        "name": g.get("name")}
            if op == "invite":
                gid = int(payload.get("group_id") or 0)
                uids = payload.get("user_ids") or []
                if isinstance(uids, (str, int)):
                    uids = [uids]
                uids = [int(u) for u in uids]
                if not gid or not uids:
                    return {"ok": False, "error": "缺少 group_id 或 user_ids"}
                # /api/group/invite 服务端目前恒 500，这里如实报错
                try:
                    im.invite_to_group(gid, uids)
                    return {"ok": True, "group_id": gid, "invited": len(uids)}
                except Exception as exc:
                    return {"ok": False, "error": "拉人失败：%s" % exc}
            if op == "members":
                gid = int(payload.get("group_id") or 0)
                ms = im.get_group_members(gid) or []
                return {"ok": True, "members": [
                    {"id": u.id, "nick_name": u.nick_name,
                     "user_name": u.user_name} for u in ms]}
            if op == "raw":
                # 调试用：直接打服务端接口，看完整 {code,message,data}
                from urllib.parse import urljoin
                http = im._http
                method = str(payload.get("method") or "GET").upper()
                path = str(payload.get("path") or "")
                body = payload.get("body")
                url = urljoin(http._config.base_url, path)
                hdr = http._build_headers(None)
                resp = http.session.request(
                    method, url, json=body, headers=hdr, timeout=20,
                    verify=http._config.ssl_verify)
                return {"ok": True, "status": resp.status_code,
                        "body": resp.text[:1500]}
        except Exception as exc:
            log.warning("群管理失败(%s): %s", op, exc)
            return {"ok": False, "error": str(exc)}
        return {"ok": False, "error": "未知操作：%s" % op}

    def action(self, name: str, payload: Dict[str, Any],
               bot_id: int = 0) -> Dict[str, Any]:
        """执行控制台动作。bot_id=0 用第一个实例。"""
        b = self._bot(bot_id or int(payload.get("bot_id") or 0))
        if b is None:
            return {"ok": False, "error": "BOT 未启动"}
        try:
            if name == "set_signature":
                text = str(payload.get("text", ""))
                ok = b.conn.set_signature(text) if b.conn else False
                if ok:
                    b.db.set_setting(f"sig:{b.bot_id}", text)
                return {"ok": ok}
            if name == "set_head_image":
                path = str(payload.get("path", ""))
                ok = b.conn.set_head_image(path) if b.conn else False
                return {"ok": ok}
            if name == "force_sleep":
                if b.sleep:
                    b.sleep.set_state(b.bot_id, "ASLEEP")
                    b._on_sleep()
                return {"ok": True}
            if name == "force_wake":
                if b.sleep:
                    b.sleep.set_state(b.bot_id, "AWAKE")
                    b._on_wake()
                return {"ok": True}
            if name == "sync_offline":
                n = b.conn.sync_offline() if b.conn else 0
                return {"ok": True, "count": n}
            if name == "restart_bot":
                return self.restart_bot(b.bot_id)
            if name == "force_offline":
                if b.conn:
                    b.conn.stop_listening()
                return {"ok": True}
            if name == "reconnect":
                ok = b.conn.reconnect() if b.conn else False
                return {"ok": bool(ok)}
            if name == "set_auto_reconnect":
                self.db.set_setting("auto_reconnect",
                                    "1" if payload.get("enabled") else "0")
                return {"ok": True,
                        "enabled": self.db.get_setting("auto_reconnect") == "1"}
            # ---------- 主动骚扰开关（实例级）----------
            if name == "set_harass":
                # 只改这一个实例的 harass 段，不动全局配置
                hc = b.settings.harass
                for k in ("enabled", "private_enabled", "group_enabled",
                          "voice_enabled", "call_enabled"):
                    if k in payload:
                        setattr(hc, k, bool(payload.get(k)))
                for k in ("private_prob", "group_prob", "voice_prob",
                          "call_prob"):
                    if k in payload:
                        try:
                            setattr(hc, k, float(payload.get(k)))
                        except (TypeError, ValueError):
                            pass
                for k in ("private_max_per_day", "group_max_per_day",
                          "voice_max_per_day", "call_max_per_day"):
                    if k in payload:
                        try:
                            setattr(hc, k, int(payload.get(k)))
                        except (TypeError, ValueError):
                            pass
                # 写回账号的 overrides 并落盘，重启后依然生效
                self._persist_instance_overrides(b, "harass", hc)
                return {"ok": True, "harass": hc.__dict__}
            if name == "harass_status":
                return {"ok": True, "harass": b.settings.harass.__dict__}
            if name == "harass_trigger":
                # 手动触发一次（测试用）：kind = private/group/voice
                # force=True 跳过概率判定，直接尝试发送
                kind = str(payload.get("kind") or "private")
                fn = {"private": b.harass._tick_private,
                      "group": b.harass._tick_group,
                      "voice": b.harass._tick_voice,
                      "call": b.harass._tick_call}.get(kind)
                if fn is None:
                    return {"ok": False, "error": "未知的骚扰类型"}
                fn(force=True)
                return {"ok": True, "kind": kind}
            if name == "group_manage":
                return self._group_manage(b, payload)
            if name == "set_dnd":
                ok = b.account.set_dnd(b.conn, int(payload.get("peer_id", 0)),
                                       bool(payload.get("enabled", True)),
                                       bool(payload.get("is_group", False)))
                return {"ok": ok}
            if name == "add_friend":
                ok = b.account.add_friend(b.conn, int(payload.get("peer_id", 0)),
                                          str(payload.get("remark", "")))
                return {"ok": ok}
            if name == "blacklist":
                ok = b.account.blacklist(b.conn, int(payload.get("peer_id", 0)),
                                         bool(payload.get("enable", True)))
                return {"ok": ok}
            if name == "trigger_life_event":
                ev = b.account.tick_life_events()
                return {"ok": bool(ev), "event": ev}
            if name == "reset_annoyance":
                st = b.emotion.state(b.bot_id, int(payload.get("peer_id", 0)),
                                     payload.get("chat_type", "private"))
                st.annoyance = 0
                st.pending_reconcile = False
                st.cold_until = 0
                b.emotion.persist(st)
                return {"ok": True}
            if name == "test_provider":
                pid = str(payload.get("provider_id", ""))
                cfg = self.settings.model.get_provider(pid)
                if not cfg:
                    return {"ok": False, "error": "供应商不存在"}
                return self.brain.test_provider(cfg) if self.brain else {"ok": False}
            # ---------- 表情包 ----------
            if name == "sync_stickers":
                n = b.stickers.sync(force=True)
                return {"ok": True, "count": n}
            if name == "send_sticker":
                sid = int(payload.get("sticker_id", 0))
                peer_id = int(payload.get("peer_id", 0))
                chat_type = str(payload.get("chat_type", "private"))
                if not sid:
                    # 没指定就随机挑一张
                    st = b.emotion.state(b.bot_id, peer_id, chat_type)
                    picked = b.stickers.pick(
                        bot_id=b.bot_id, chat_id=peer_id,
                        mood=str(payload.get("mood", "")),
                        annoyance=st.annoyance, brain=b.brain)
                    if picked is None:
                        return {"ok": False, "error": "没有可用的表情"}
                    sid = int(picked["id"])
                ok = b.conn.send_sticker(peer_id, sid,
                                         is_group=(chat_type == "group")) \
                    if b.conn else False
                return {"ok": ok, "sticker_id": sid}
            if name == "random_sticker":
                st = b.emotion.state(b.bot_id, int(payload.get("peer_id", 0)),
                                     payload.get("chat_type", "private"))
                s = b.stickers.pick(
                    bot_id=b.bot_id, chat_id=int(payload.get("peer_id", 0)),
                    mood=str(payload.get("mood", "")), annoyance=st.annoyance,
                    brain=b.brain, context=str(payload.get("context", "")))
                return {"ok": bool(s), "sticker": s}
            # ---------- 群聊参与 ----------
            if name == "group_snapshot":
                gid = int(payload.get("group_id", 0))
                if b.interest is None:
                    return {"ok": False, "error": "兴趣模型未启用"}
                return {"ok": True, "data": b.interest.snapshot(b.bot_id, gid)}
            if name == "reset_group_engagement":
                gid = int(payload.get("group_id", 0))
                b.db.execute(
                    "DELETE FROM group_engagement WHERE group_id=?", (gid,))
                b.db.execute(
                    "UPDATE group_rules SET muted_until=0 WHERE group_id=?", (gid,))
                return {"ok": True}
            if name == "set_group_interest":
                gid = int(payload.get("group_id", 0))
                kws = payload.get("keywords") or []
                import json as _json
                b.db.execute(
                    "INSERT INTO group_rules(group_id,bot_id,interest_keywords) "
                    "VALUES(?,?,?) ON CONFLICT(group_id) DO UPDATE SET "
                    "interest_keywords=excluded.interest_keywords",
                    (gid, b.bot_id, _json.dumps(kws, ensure_ascii=False)))
                return {"ok": True}
        except Exception as exc:
            log.error("动作 %s 失败: %s", name, exc)
            return {"ok": False, "error": str(exc)}
        return {"ok": False, "error": f"未知动作: {name}"}

    # ------------------------------------------------------------------
    # 预览与沙盒
    # ------------------------------------------------------------------

    def preview(self, message: str, apply_emotion: bool = True,
                apply_antiai: bool = True, bot_id: int = 0) -> Dict[str, Any]:
        """人设编辑器的实时预览（带调试信息）。bot_id=0 用第一个实例。"""
        b = self._bot(bot_id)
        if b is None:
            return {"ok": False, "error": "BOT 未启动"}

        st = b.emotion.state(b.bot_id, 0, "private")
        import datetime as _dt
        mood = mood_of(st.emotion, _dt.datetime.now().hour)
        system = b._build_prompt(st, message, [], mood, "private", 0)
        history: List[Dict[str, str]] = []

        t0 = time.time()
        try:
            raw = b.brain.complete(TASK_REPLY, system, message,
                                   temperature=0.92, max_tokens=180)
        except LLMError as exc:
            return {"ok": False, "error": f"生成失败: {exc}"}
        gen_ms = int((time.time() - t0) * 1000)

        det = antiai.detect(raw, user_message=message,
                            max_chars=self.settings.humanize.split_max_chars)
        final = raw
        repaired = False
        if apply_antiai:
            if det.action == "patch":
                final = antiai.repair(final, b.brain, det.hits)
                repaired = True
            elif det.action == "regenerate":
                try:
                    final = b.brain.complete(
                        TASK_REPLY,
                        "把下面这句话改成真人聊天会说的，要短、口语、不完整。只输出结果。",
                        final, temperature=0.95, max_tokens=120)
                    repaired = True
                except Exception:
                    pass
            final = antiai.soften_punctuation(
                antiai.inject_noise(final, strength=1.0))
        det2 = antiai.detect(final, user_message=message,
                             max_chars=self.settings.humanize.split_max_chars)

        plan = b.output.plan(final, energy=st.emotion.energy,
                             drowsiness=b.sleep.drowsiness(b.bot_id) if b.sleep else 0,
                             mood=mood)
        return {
            "ok": True,
            "raw": raw,
            "final": final,
            "repaired": repaired,
            "gen_ms": gen_ms,
            "detect_before": det.to_dict(),
            "detect_after": det2.to_dict(),
            "plan": [{"text": p["text"], "delay": round(p["delay"], 2),
                      "typo": p.get("typo", False),
                      "recall": p.get("recall", False)} for p in plan],
            "prompt": system,
            "prompt_len": len(system),
            "mood": mood,
            "emotion": st.emotion.to_json(),
            "provider": self.settings.model.provider_for(TASK_REPLY).id
            if self.settings.model.provider_for(TASK_REPLY) else "",
        }

    def sandbox(self, message: str, rounds: int = 1,
                bot_id: int = 0) -> Dict[str, Any]:
        """沙盒：不连 IM，纯本地跑人格引擎。"""
        b = self._bot(bot_id)
        if b is None:
            return {"ok": False, "error": "BOT 未启动"}
        out: List[Dict[str, Any]] = []
        for i in range(max(1, min(rounds, 20))):
            res = self.preview(message + (f"（第{i + 1}次）" if rounds > 1 else ""),
                               True, True, bot_id=b.bot_id)
            out.append(res)
        # 统计多样性
        texts = [r.get("final", "") for r in out if r.get("ok")]
        uniq = len(set(texts))
        scores = [r["detect_after"]["score"] for r in out if r.get("ok")]
        return {
            "ok": True,
            "results": out,
            "diversity": round(uniq / max(1, len(texts)), 2),
            "avg_score": round(sum(scores) / max(1, len(scores)), 1),
        }

    # ------------------------------------------------------------------

    def restart_bot(self, bot_id: int) -> Dict[str, Any]:
        """重启单个 BOT 实例（断开 → 重新登录 → 重新监听），不影响其他实例。"""
        old = self._bot(bot_id)
        if old is None:
            return {"ok": False, "error": "BOT 未启动"}
        username = old.boxim.username
        # 找回账号配置（保留专属人设、专属 overrides 等字段）
        acct = next((a for a in self.settings.boxim.account_list()
                     if a["username"] == username), None)
        if acct is None:
            acct = {"username": username, "password": old.boxim.password}
            pf = getattr(old, "persona_file", "")
            if pf and pf != self.settings.persona_file:
                acct["persona"] = pf
            if getattr(old, "overrides", None):
                acct["overrides"] = old.overrides
        cfg = self.settings.boxim.for_account(acct)
        try:
            old.stop()
        except Exception as exc:
            log.debug("旧实例停止异常: %s", exc)
        self._bots = [b for b in self._bots if b is not old]
        rt = BotRuntime(self.settings, self.db, self.pool, boxim=cfg)
        try:
            ok = rt.start(self._loop)
        except Exception as exc:  # noqa: BLE001
            log.exception("账号 %s 重启异常: %s", username, exc)
            ok = False
        if not ok:
            log.error("账号 %s 重启失败", username)
            return {"ok": False, "error": f"账号 {username} 重启失败，请看日志"}
        self._bots.append(rt)
        # 首实例共享组件指向可能已被替换，重挂
        first = self._bots[0]
        self.brain, self.memory = first.brain, first.memory
        self.media, self.stickers = first.media, first.stickers
        self.interest = first.interest
        nick = getattr(rt.conn, "nickname", "") or str(rt.bot_id)
        BUS.publish("conn", {"event": "restarted", "bot_id": rt.bot_id,
                             "nickname": nick})
        log.info("BOT 已重启: %s (id=%s)", nick, rt.bot_id)
        return {"ok": True, "bot_id": rt.bot_id, "nickname": nick}

    def stop(self) -> None:
        self._running = False
        for b in self._bots:
            b.stop()
        self.pool.shutdown(wait=False)
        log.info("管理器已停止")
