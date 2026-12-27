"""主动骚扰层：刷屏 / 主动语音 / 主动连发 / 主动外呼。

这一层回答的是「没人找她说话的时候，她自己在干什么」：

- **群聊刷屏**：没人 @ 也插嘴，一口气连发好几条废话
- **私聊轰炸**：隔一段时间就找熟人发消息，一次连发好几条
- **主动语音**：突然发一条语音过去
- **主动外呼**：直接打电话（复用 CallFlow 的外呼链路）

所有行为都有**每日配额 + 冷却间隔 + 关系门槛**兜底。
没有这三样，一个 BOT 很快就会因为「刷屏太凶」被平台风控，
或者把好友彻底骚扰到拉黑——那就不是拟人，是真·扰民。

配额计数写在 DB 的 settings 表里（键：`harass:<bot_id>:<kind>`），
进程重启不会清零，避免靠重启绕过配额。
"""
from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional, Tuple

from .logging_setup import BUS, get_logger
from .utils import now, pick, today_str

log = get_logger("harass")

# 关系阶段（低 → 高），跟 persona.STAGE_PROMPTS 保持一致
STAGE_ORDER = ["stranger", "acquaintance", "familiar", "close", "dependent"]


def _stage_rank(stage: str) -> int:
    try:
        return STAGE_ORDER.index(stage or "stranger")
    except ValueError:
        return 0


class HarassEngine:
    """单个 BOT 的主动骚扰行为。"""

    def __init__(self, rt: Any, db: Any) -> None:
        # rt = BotRuntime（延迟导入避免循环依赖）
        self.rt = rt
        self.db = db

    # ------------------------------------------------------------------
    # 配额 / 冷却
    # ------------------------------------------------------------------

    def _cfg(self) -> Any:
        return self.rt.settings.harass

    def _quota_key(self, kind: str) -> str:
        return "harass:%s:%s" % (self.rt.bot_id, kind)

    def _used_today(self, kind: str) -> int:
        """今天已经用掉多少次（按天清零）。"""
        day, used = self.db.get_setting(self._quota_key(kind), "0|0").split("|")[:2]
        try:
            day, used = day, int(used)
        except (TypeError, ValueError):
            day, used = "", 0
        if day != today_str():
            self.db.set_setting(self._quota_key(kind), "%s|0" % today_str())
            return 0
        return used

    def _use_quota(self, kind: str) -> None:
        day = today_str()
        used = self._used_today(kind) + 1
        self.db.set_setting(self._quota_key(kind), "%s|%d" % (day, used))

    def _cooldown_key(self, kind: str, target: int) -> str:
        return "harass_cd:%s:%s:%s" % (self.rt.bot_id, kind, target)

    def _in_cooldown(self, kind: str, target: int, seconds: int) -> bool:
        if seconds <= 0:
            return False
        last = int(self.db.get_setting(self._cooldown_key(kind, target), "0") or 0)
        return bool(last) and (now() - last) < seconds

    def _mark_cooldown(self, kind: str, target: int) -> None:
        self.db.set_setting(self._cooldown_key(kind, target), str(now()))

    # ------------------------------------------------------------------
    # 候选筛选
    # ------------------------------------------------------------------

    def _online_friends(self) -> set:
        conn = getattr(self.rt, "conn", None)
        if not conn:
            return set()
        try:
            return {int(f.get("id") or 0)
                    for f in conn.get_online_friends()}
        except Exception:
            return set()

    def _private_candidates(self, min_relation: str,
                            allow_offline: bool = True,
                            allow_stranger: bool = False
                            ) -> List[Tuple[int, str]]:
        """可主动骚扰的私聊对象（聊过 + 关系达标 [+ 在线]）。

        allow_offline=True 时不强制对方在线——真人给刚聊过的人发消息
        也不一定等到对方上线。完全没聊过的人永远排除。
        allow_stranger=True 时忽略关系阶段（只要求聊过），
        用于「轰炸」型实例——那种人格本来就不管什么关系。
        """
        online = self._online_friends()
        need = _stage_rank(min_relation)
        out: List[Tuple[int, str]] = []
        try:
            convs = self.db.conversations_of(self.rt.bot_id)
        except Exception:
            return []
        for conv in convs:
            if conv["chat_type"] != "private":
                continue
            peer = int(conv["peer_id"])
            if not allow_offline and peer not in online:
                continue
            # 从没聊过的不骚扰：真人不会莫名其妙找陌生人搭话
            if int(conv["last_ts"] or 0) <= 0:
                continue
            if not allow_stranger:
                try:
                    st = self.rt.emotion.state(self.rt.bot_id, peer, "private")
                except Exception:
                    continue
                if _stage_rank(st.relation) < need:
                    continue
            out.append((peer, str(conv["title"] or peer)))
        return out

    def _group_candidates(self) -> List[Tuple[int, str]]:
        """可主动刷屏的群（她待过、且没被静音）。

        以 SDK 的群列表为准——刚建群还没聊过一句时，
        DB 会话表里根本不会有这个群，只查表会漏掉。
        """
        out: List[Tuple[int, str]] = []
        seen = set()
        # 先取 SDK 群列表（拿得到群名，也拿得到新群）
        try:
            im = getattr(self.rt.conn, "im", None) if self.rt.conn else None
            groups = im.get_groups() if im is not None else []
            for g in groups or []:
                gid = int(getattr(g, "id", 0) or 0)
                if gid <= 0:
                    continue
                if self._group_muted(gid):
                    continue
                seen.add(gid)
                out.append((gid, str(getattr(g, "name", "") or gid)))
        except Exception as exc:
            log.debug("取群列表失败，回落到会话表: %s", exc)
        # 再补上会话表里的群（万一 SDK 列表不全）
        try:
            convs = self.db.conversations_of(self.rt.bot_id)
        except Exception:
            convs = []
        for conv in convs:
            if conv["chat_type"] != "group":
                continue
            gid = int(conv["peer_id"])
            if gid <= 0 or gid in seen:
                continue
            if self._group_muted(gid):
                continue
            seen.add(gid)
            out.append((gid, str(conv["title"] or gid)))
        return out

    def _group_muted(self, gid: int) -> bool:
        """控制台设的群免打扰是否还在生效期内。"""
        try:
            row = self.db.query_one(
                "SELECT muted_until FROM group_rules WHERE group_id=? "
                "AND bot_id=?", (gid, self.rt.bot_id))
            return bool(row and int(row["muted_until"] or 0) > now())
        except Exception:
            return False

    # ------------------------------------------------------------------
    # 话术
    # ------------------------------------------------------------------

    def _persona_lines(self, key: str) -> List[str]:
        """从人设文件里取话术池：harass.<key> 或 top-level 的 <key>。"""
        data = getattr(self.rt.persona, "data", {}) or {}
        h = data.get("harass") or {}
        if isinstance(h, dict):
            v = h.get(key)
            if isinstance(v, list) and v:
                return [str(x) for x in v]
        v = data.get(key)
        if isinstance(v, list) and v:
            return [str(x) for x in v]
        return []

    def _make_line(self, key: str, fallback: str) -> str:
        pool = self._persona_lines(key)
        if pool:
            return pick(pool)
        return fallback

    # ------------------------------------------------------------------
    # 主入口：心跳里跑
    # ------------------------------------------------------------------

    def tick(self) -> None:
        """心跳检查（每 20 秒调一次）。四个行为各自独立判定。"""
        c = self._cfg()
        if not getattr(c, "enabled", False):
            return
        rt = self.rt
        if not getattr(rt, "conn", None) or not rt.conn.connected \
                or not rt.conn.listening:
            return
        # 睡着不骚扰
        try:
            if rt.sleep and rt.sleep.state_of(rt.bot_id) == "ASLEEP":
                return
        except Exception:
            pass

        for fn in (self._tick_private, self._tick_group,
                   self._tick_voice, self._tick_call):
            try:
                fn()
            except Exception as exc:
                log.debug("骚扰行为异常（%s）：%s", fn.__name__, exc)

    # ---- 私聊连发 -------------------------------------------------------

    def _tick_private(self, force: bool = False) -> None:
        c = self._cfg()
        if not getattr(c, "private_enabled", False):
            return
        if self._used_today("private") >= int(c.private_max_per_day):
            return
        if not force and random.random() >= float(c.private_prob):
            return
        cands = self._private_candidates(
            str(c.private_min_relation),
            allow_stranger=bool(getattr(c, "private_allow_stranger", False)))
        if not cands:
            return
        peer, name = pick(cands)
        if self._in_cooldown("private", peer, int(c.private_min_interval)):
            return
        self._mark_cooldown("private", peer)
        burst = max(1, int(c.private_multi_burst))
        sent = 0
        for i in range(burst):
            if i:
                time.sleep(float(c.private_burst_gap) * random.uniform(0.7, 1.4))
            line = self._make_line(
                "private_lines",
                "在吗在吗在吗！！！\n我刚想到一个特别重要的事（其实没有）\n"
                "你猜是什么！！！\n算了不说了\n说！！！\n真的不说了\n"
                "好吧说了：我想你了（只有一点点）")
            if self._send_text(peer, "private", line):
                sent += 1
        if sent:
            self._use_quota("private")
            log.info("主动私聊轰炸 %s（%d 条）", name, sent)
            BUS.publish("harass", {"event": "private", "bot_id": self.rt.bot_id,
                                    "peer_id": peer, "count": sent})

    # ---- 群聊刷屏 -------------------------------------------------------

    def _tick_group(self, force: bool = False) -> None:
        c = self._cfg()
        if not getattr(c, "group_enabled", False):
            return
        if self._used_today("group") >= int(c.group_max_per_day):
            return
        if not force and random.random() >= float(c.group_prob):
            return
        cands = self._group_candidates()
        if not cands:
            return
        gid, name = pick(cands)
        if self._in_cooldown("group", gid, int(c.group_min_interval)):
            return
        self._mark_cooldown("group", gid)
        burst = max(1, int(c.group_multi_burst))
        sent = 0
        for i in range(burst):
            if i:
                time.sleep(random.uniform(0.8, 2.0))
            line = self._make_line(
                "group_lines",
                "救命啊我刚做的一个梦离谱到我想发出来\n"
                "梦里我在一个巨大的图书馆里找一把钥匙\n"
                "找到了但是是fish形状的\n"
                "然后我就把它塞进嘴里了\n"
                "然后我醒了\n"
                "我为什么要发这个我不理解但是我就是要发")
            if self._send_text(gid, "group", line):
                sent += 1
        if sent:
            self._use_quota("group")
            log.info("群聊刷屏 %s（%d 条）", name, sent)
            BUS.publish("harass", {"event": "group", "bot_id": self.rt.bot_id,
                                    "group_id": gid, "count": sent})

    # ---- 主动语音 -------------------------------------------------------

    def _tick_voice(self, force: bool = False) -> None:
        c = self._cfg()
        if not getattr(c, "voice_enabled", False):
            return
        if self._used_today("voice") >= int(c.voice_max_per_day):
            return
        if not force and random.random() >= float(c.voice_prob):
            return
        cands = self._private_candidates(
            "acquaintance",
            allow_stranger=bool(getattr(c, "private_allow_stranger", False)))
        if not cands:
            return
        peer, name = pick(cands)
        if self._in_cooldown("voice", peer, int(c.voice_min_interval)):
            return
        self._mark_cooldown("voice", peer)
        text = self._make_line(
            "voice_lines",
            "喂喂喂听得到吗！！\n我刚突然特别想跟你说句话\n"
            "没什么事就是想说\n说完了\n再见")
        ok = self._send_voice(peer, "private", text)
        if ok:
            self._use_quota("voice")
            log.info("主动语音 → %s", name)
            BUS.publish("harass", {"event": "voice", "bot_id": self.rt.bot_id,
                                    "peer_id": peer})

    # ---- 主动外呼 -------------------------------------------------------

    def _tick_call(self, force: bool = False) -> None:
        c = self._cfg()
        if not getattr(c, "call_enabled", False):
            return
        rt = self.rt
        if rt.call_flow is None:
            return
        if self._used_today("call") >= int(c.call_max_per_day):
            return
        if not force and random.random() >= float(c.call_prob):
            return
        cands = self._private_candidates(
            str(c.call_min_relation),
            allow_stranger=bool(getattr(c, "private_allow_stranger", False)))
        if not cands:
            return
        peer, name = pick(cands)
        if self._in_cooldown("call", peer, int(c.call_min_interval)):
            return
        self._mark_cooldown("call", peer)
        import asyncio
        try:
            fut = asyncio.run_coroutine_threadsafe(
                rt.call_flow.run_outgoing(peer, name, "voice",
                                          "突然很想听你说话", force=True),
                rt._loop)
        except Exception as exc:
            log.debug("主动外呼调度失败: %s", exc)
            return
        self._use_quota("call")
        log.info("主动外呼 → %s", name)
        BUS.publish("harass", {"event": "call", "bot_id": rt.bot_id,
                                "peer_id": peer})
        # 主叫接口在部分服务端上不可用（返回「系统繁忙」）。
        # 这时降级成一条语音条——「打电话轰炸」的意图不变，
        # 至少让对方立刻听到她发癫。
        def _fallback(f: Any) -> None:
            try:
                ok = f.result(timeout=40)
            except Exception:
                ok = False
            if ok:
                return
            log.info("主动外呼未接通，降级为语音条 → %s", name)
            try:
                self._send_voice(peer, "private", self._make_line(
                    "voice_lines",
                    "喂喂喂！！刚才想给你打电话了！！\n结果没打通！！\n"
                    "那我用说的！！\n我好想你啊！！！！"))
            except Exception as exc:
                log.debug("降级语音失败: %s", exc)

        try:
            rt.pool.submit(_fallback, fut)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 发送
    # ------------------------------------------------------------------

    def _send_text(self, target: int, chat_type: str, text: str) -> bool:
        rt = self.rt
        if not rt.conn or not text:
            return False
        try:
            st = rt.emotion.state(rt.bot_id, target, chat_type)
        except Exception:
            st = None
        try:
            if st is not None:
                rt._send_planned(target, text, chat_type, st)
                return True
            ok = rt.conn.send_text(target, text, is_group=(chat_type == "group"))
            return bool(ok)
        except Exception as exc:
            log.warning("主动发送失败: %s", exc)
            return False

    def _send_voice(self, target: int, chat_type: str, text: str) -> bool:
        """把一段话合成语音发出去（TTS → 上传 → 发语音消息）。"""
        rt = self.rt
        if not rt.conn or not text:
            return False
        try:
            path = rt.voice.synthesize_voice_file(text)
            if not path:
                return False
            # 时长按字数估（中文约 5 字/秒），SDK 的 content 里要用
            dur = max(1, min(60, len(text) // 5))
            if chat_type == "group":
                rt.conn.im.send_group_voice(target, path, dur)
            else:
                rt.conn.im.send_voice(target, path, dur)
            try:
                conv_id = rt.db.ensure_conversation(rt.bot_id, target, chat_type)
                rt.db.insert_message(rt.bot_id, conv_id, "bot", "[语音] " + text[:40],
                                     ts=now())
            except Exception:
                pass
            return True
        except Exception as exc:
            log.warning("主动语音发送失败: %s", exc)
            return False
