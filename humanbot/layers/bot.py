"""BOT 运行时：把所有层串成一条完整的处理链（策划案 §10）。

处理链：
  入站 → 落库 → 调度合并 → 状态检查(睡眠/冲突)
       → 记忆召回 → prompt 装配 → LLM 生成 → 反AI检测/修复
       → 噪声注入 → 输出计划(延迟/分条/错别字/撤回) → 发送
       → 情绪更新 → 记忆抽取 → 账号行为
"""
from __future__ import annotations

import random
import asyncio
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..core import antiai
from ..core.emotion import (EmotionEngine, MenstrualCycle, annoy_level,
                            mood_of, MOOD_RULES)
from ..core.harass import HarassEngine
from ..core.interest import InterestModel
from ..core.llm import Brain, LLMError
from ..core.logging_setup import BUS, get_logger
from ..core.media import MediaService
from ..core.memory import MemoryStore
from ..core.persona import STAGE_PROMPTS, Persona, load_persona
from ..core.sleep import (ASLEEP, AWAKE, DROWSY, SleepScheduler, WAKING)
from ..core.skip import SkipDecider
from ..core.stickers import StickerService
from ..core.storage import Database
from ..core.tools import ToolKit
from ..core.voice import VoiceService
from ..core.utils import (dice, fmt_clock, human_time, minute_of_day, now,
                          pick, today_str, truncate)
from ..settings import Settings, TASK_REPLY, TASK_TOOL
from .account import AccountBehavior
from .call_flow import CallFlow
from .connection import BoxIMConnection, InboundMessage, MSG_TYPE_TEXT
from .output import OutputPlanner
from .scheduler import Scheduler

log = get_logger("bot")


class BotRuntime:
    """单个 BOT 的完整运行时。"""

    def __init__(self, settings: Settings, db: Database, pool: ThreadPoolExecutor,
                 boxim: Optional[Any] = None) -> None:
        # 多账号时，每个 BOT 用自己的 BoxIMConfig；单账号时退回全局配置
        self.boxim = boxim or settings.boxim

        # 每账号可有专属配置覆盖（「疯癫」实例刷屏更凶、外呼更频繁）。
        # 覆盖后的副本只属于这个实例，其他实例不受影响。
        self.overrides: Dict[str, Any] = dict(getattr(self.boxim, "overrides", {}) or {})
        self.settings = settings.derive(self.overrides, boxim=self.boxim)
        self.db = db
        self.pool = pool

        # 每个账号可以带自己的人设文件（多账号不同性格）；没配就用全局的
        # 相对路径按项目根目录解析，避免受 systemd 工作目录影响
        pf = getattr(self.boxim, "persona_file", "") or settings.persona_file
        if pf and not Path(pf).is_absolute():
            pf = str(Path(__file__).resolve().parent.parent.parent / pf)
        self.persona_file = pf
        self.persona: Persona = load_persona(pf)
        self.brain = Brain(self.settings, db)
        self.memory = MemoryStore(db, self.brain, self.settings)
        self.emotion = EmotionEngine(db, self.brain, self.settings)
        self.media = MediaService(db, self.settings.media)
        self.stickers = StickerService(db, self.settings)
        self.tools = ToolKit(self.settings.tools, media=self.media)
        self.interest = InterestModel(db, self.persona, self.settings)
        self.account = AccountBehavior(db, self.persona, self.settings.humanize)
        self.output = OutputPlanner(self.settings.humanize, db)
        # 主动骚扰（刷屏/主动语音/主动外呼），默认关闭
        self.harass = HarassEngine(self, db)

        # 语音通话
        self.voice = VoiceService(self.settings)
        self.voice.bind_persona(self.persona)
        self.call_flow: Optional[CallFlow] = None

        self.conn: Optional[BoxIMConnection] = None
        self.scheduler: Optional[Scheduler] = None
        self.sleep: Optional[SleepScheduler] = None
        self.cycle: Optional[MenstrualCycle] = None

        self.bot_id: int = 0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._started = False
        self._last_sent: float = 0.0
        self._wake_flush_running = False
        self._last_forward_at: Dict[str, float] = {}
        self._tool_quota: Dict[str, Tuple[str, int]] = {}   # bot_id → [日期, 次数]

    # ------------------------------------------------------------------
    # 启动
    # ------------------------------------------------------------------

    def start(self, loop: asyncio.AbstractEventLoop) -> bool:
        self._loop = loop
        cfg = self.boxim
        if not cfg.username or not cfg.password:
            log.error("未配置 BoxIM 账号，请在 config.yaml 或控制台填写")
            return False

        self.conn = BoxIMConnection(cfg, self.settings, self.db,
                                    on_message=self.on_inbound,
                                    on_event=self.on_event,
                                    on_rtc=self._on_rtc)
        if not self.conn.login():
            return False
        self.bot_id = self.conn.bot_id

        # 落库 BOT 信息
        self.db.upsert_bot(
            self.bot_id, cfg.username,
            nickname=self.persona.name,
            gender=self.persona.gender,
            physio_enabled=int(self.persona.physio_enabled
                               and self.settings.physio.enabled),
            persona_yaml=json.dumps(self.persona.data, ensure_ascii=False),
        )
        self.account.bind(self.bot_id)

        # 通话流程：要在开始监听之前就位，否则第一批来电会漏掉
        self.call_flow = CallFlow(self, self.voice, self.db, self.settings,
                                  self.conn)
        # 预生成"接起语/填充词"音频。通话时现场合成要 2 秒，根本等不起。
        if self.settings.voice.enabled and self.settings.call.enabled:
            try:
                self._loop.create_task(self.voice.prewarm(self.persona))
                log.info("语音预热已排入队列（并发 %d）",
                         self.settings.voice.tts_concurrency)
            except Exception as exc:
                log.debug("语音预热调度失败: %s", exc)

        # 可选：把 IM 昵称改成和人设一致（默认关，避免动用户账号）
        if cfg.sync_nickname and self.persona.name:
            if (self.conn.nickname or "") != self.persona.name:
                if self.conn.update_profile(nickName=self.persona.name):
                    log.info("IM 昵称已同步为「%s」（原：%s）",
                             self.persona.name, self.conn.nickname)
                    self.conn.nickname = self.persona.name
                else:
                    log.warning("IM 昵称同步失败，继续用原昵称")
        else:
            log.info("别名列表：%s", " / ".join(self._aliases()))

        # 生理周期（gender 门控）
        self.cycle = MenstrualCycle(self.db, self.bot_id, self.settings.physio,
                                    self.persona.physio_enabled)

        # 睡眠
        self.sleep = SleepScheduler(self.db, self.settings.sleep)
        self.sleep.bind(self.bot_id, self._on_sleep, self._on_wake)
        self.sleep.set_state(self.bot_id, AWAKE)

        # 调度（带兴趣模型与群聊参数）
        self.scheduler = Scheduler(self.db, self.settings.humanize,
                                   self._handle_merged,
                                   interest=self.interest,
                                   group_cfg=self.settings.group)

        # 已读不回：她自己决定这条要不要接话
        self.skip = SkipDecider(self.settings.humanize)
        self._skip_streak = {}      # 每个会话连续没回几条
        self._last_reply_at = {}    # 上次回复时间（判断"刚回过"）
        self._last_user_text = {}   # 上一条用户消息（判断重复）

        # 表情包服务：绑定连接并同步目录
        self.stickers.bind(self.conn)
        if self.settings.sticker.enabled and self.settings.sticker.auto_sync:
            self.pool.submit(self._safe_sync_stickers)

        # 事件注册
        self.conn.register_handlers()
        self.conn.start_listening(loop)

        # 恢复工作记忆
        for conv in self.db.conversations_of(self.bot_id):
            chat_type = conv["chat_type"]
            self.memory.load_working_from_db(
                self.bot_id, int(conv["peer_id"]), chat_type, int(conv["id"]))

        # 补拉离线消息（进程重启场景）
        self.pool.submit(self._safe_sync_offline)

        self._started = True
        log.info("BOT 运行时已启动：%s (%s)", self.persona.name, self.bot_id)
        BUS.publish("bot", {"event": "started", "bot_id": self.bot_id,
                            "name": self.persona.name})
        return True

    def _safe_sync_offline(self) -> None:
        try:
            if self.conn:
                self.conn.sync_offline()
        except Exception as exc:
            log.error("离线消息同步异常: %s", exc)

    def _safe_sync_stickers(self) -> None:
        """后台同步表情目录。失败不影响主流程。"""
        try:
            n = self.stickers.sync(force=True)
            if n:
                log.info("表情库就绪：%d 张可用", n)
        except Exception as exc:
            log.warning("表情目录同步异常: %s", exc)

    # ------------------------------------------------------------------
    # 通话信令
    # ------------------------------------------------------------------

    # 关系阶段顺序（低 → 高），主动呼叫门槛判断用
    _STAGE_ORDER = ["stranger", "acquaintance", "familiar", "close", "dependent"]

    def check_proactive_call(self) -> None:
        """心跳（每 20s）里跑：判断要不要主动给谁打一个电话。

        所有条件全过 + 概率命中才真正呼出；任何一步不满足直接返回。
        默认关闭（call.proactive_enabled: false），控制台/配置开启后生效。
        """
        cfg = self.settings.call
        if not (cfg.enabled and getattr(cfg, "proactive_enabled", False)):
            return
        if not self.conn or not self.conn.connected or not self.conn.listening:
            return
        if self.call_flow is None or self.call_flow.talking:
            return
        # 睡着不打；不满/低能量不打
        if self.sleep and self.sleep.state_of(self.bot_id) == "ASLEEP":
            return
        st0 = self.emotion.state(self.bot_id, 0, "private")
        if st0.emotion.energy < 0.25:
            return
        # 时段
        import datetime as _dt
        hour = _dt.datetime.now().hour
        if not (cfg.proactive_start_hour <= hour < cfg.proactive_end_hour):
            return
        # 每日配额
        if self.db.outgoing_calls_today(self.bot_id) >= max(
                0, int(cfg.proactive_max_per_day)):
            return
        # 概率
        if not dice(float(cfg.proactive_chance)):
            return

        cand = self._pick_call_candidate(cfg)
        if cand is None:
            return
        peer_id, peer_name, reason = cand
        log.info("决定主动呼叫 %s：%s", peer_name or peer_id, reason)
        try:
            asyncio.run_coroutine_threadsafe(
                self.call_flow.run_outgoing(peer_id, peer_name,
                                            "voice", reason),
                self._loop)
        except Exception as exc:
            log.debug("调度主动呼叫失败: %s", exc)

    def _pick_call_candidate(
            self, cfg: Any) -> Optional[Tuple[int, str, str]]:
        """挑一个可以主动打电话的人。找不到返回 None。"""
        stage_idx = self._STAGE_ORDER.index(
            str(getattr(cfg, "proactive_min_relation", "close")))
        now_ts = now()
        online = set()
        try:
            online = {int(f.get("id") or 0)
                      for f in self.conn.get_online_friends()}
        except Exception:
            return None   # 连在线状态都拿不到，别瞎打
        import random as _random
        pool: List[Tuple[int, str]] = []
        for conv in self.db.conversations_of(self.bot_id):
            if conv["chat_type"] != "private":
                continue
            peer = int(conv["peer_id"])
            if peer not in online:
                continue
            # 最近聊过才打（别打"三个月没说话的人"）
            last_ts = int(conv["last_ts"] or 0)
            if last_ts <= 0 or (now_ts - last_ts) / 3600.0 > \
                    float(cfg.proactive_chat_within_hours):
                continue
            st = self.emotion.state(self.bot_id, peer, "private")
            # 关系门槛（未知阶段一律跳过）+ 不在气头上
            ridx = (self._STAGE_ORDER.index(st.relation)
                    if st.relation in self._STAGE_ORDER else -1)
            if ridx < stage_idx:
                continue
            if int(st.annoyance or 0) >= 30:
                continue
            # 同一人冷却：距最近一次通话（任意方向）要够久
            last_call = self.db.last_call_with(self.bot_id, peer)
            if last_call and (now_ts - int(last_call["started_at"] or 0)) \
                    < float(cfg.proactive_peer_cooldown_hours) * 3600.0:
                continue
            name = str(conv.get("peer_name") or peer)
            pool.append((peer, name))
        if not pool:
            return None
        peer_id, name = _random.choice(pool)
        reason = pick([
            "好久没通电话了，想听听 TA 的声音",
            "刚看到一件好玩的事，忍不住想讲给 TA 听",
            "闲下来突然想起 TA，打个电话",
        ])
        return (peer_id, name, reason)

    def _on_rtc(self, msg_type: int, raw: Dict[str, Any]) -> None:
        """通话信令入口（由连接层在 WS 线程中调用）。

        只拦"来电"（100 语音 / 101 视频）；offer / answer / candidate 这些
        在通话建立后由 RTCBridge 自行接管，不必在这里管。
        """
        # 诊断：打印所有 RTC 信令，确认 offer(107)/answer(108)/candidate(109)
        # 是否到达连接层，以及相对 accept 的时序。
        if 100 <= msg_type < 120 or 200 <= msg_type < 230:
            log.info("收到 RTC 信令 type=%s", msg_type)
        # 协议取证：来电(100/101)、offer(107)、answer(108) 的 content 里到底
        # 装了什么（开源版把 offer 直接塞在来电消息的 content 里）。
        if msg_type in (100, 101, 107, 108):
            try:
                from ..core.utils import parse_message as _pm2
                _c = str(_pm2(raw).get("text") or "")
                log.info("RTC type=%s 的 content：%d 字节 | %s",
                         msg_type, len(_c), repr(_c[:140]))
            except Exception:
                pass
        if msg_type not in (100, 101):
            return
        if not self.settings.call.enabled or self.call_flow is None:
            return
        try:
            from ..core.utils import parse_message as _pm
            p = _pm(raw)
        except Exception as exc:
            log.debug("解析来电消息失败: %s", exc)
            return
        peer = int(p.get("sender_id") or 0)
        if not peer or peer == self.bot_id:
            return

        mode = "voice" if msg_type == 100 else "video"
        name = p.get("send_nick_name") or str(peer)
        log.info("收到%s来电：%s", "视频" if mode == "video" else "语音", name)
        BUS.publish("call", {"event": "incoming", "peer_id": peer,
                             "peer_name": name, "mode": mode})

        coro_kw = {}
        # 协议兼容：来电消息的 content 里通常直接就是 offer（客户端拿它
        # createAnswer，再把 answer 随 accept 一起回给主叫）。
        try:
            import json as _json
            txt = p.get("text")
            if not txt and isinstance(raw, dict):
                txt = raw.get("content")
            txt = str(txt or "")
            if txt.lstrip().startswith("{"):
                obj = _json.loads(txt)
                if isinstance(obj, dict) and obj.get("sdp"):
                    coro_kw = {"extra": {"offer": obj}}
                    log.info("来电消息里带 offer（%d 字节），将随 accept 回 answer",
                             len(str(obj.get("sdp") or "")))
        except Exception as exc:
            log.debug("解析来电 content 失败: %s", exc)

        coro = self.call_flow.run_incoming(peer, name, mode, **coro_kw)
        try:
            asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            # 不在事件循环线程里：丢回 BOT 的主循环执行
            if self._loop is not None:
                asyncio.run_coroutine_threadsafe(coro, self._loop)
            else:
                log.warning("没有可用事件循环，无法处理来电")

    # ------------------------------------------------------------------
    # 入站消息
    # ------------------------------------------------------------------

    def on_inbound(self, msg: InboundMessage) -> None:
        """收到消息（在 WS 线程中调用）。"""
        # 落库
        conv_id = self.db.ensure_conversation(msg.bot_id, msg.chat_id,
                                              msg.chat_type)
        inserted = self.db.insert_message(
            msg.bot_id, conv_id, "user", msg.text, msg_id=msg.msg_id,
            local_id=msg.local_id, seq_no=msg.seq_no, msg_type=msg.msg_type,
            ts=msg.ts, at_user_ids=msg.at_user_ids, quote_id=msg.quote_id,
        )
        # 游标要推进到「消息 ID」（服务端 id），不是 seq_no——否则断线补拉
        # 的 minId 永远停在 0，重启后会把全部历史重拉一遍。
        self.db.save_cursor(conv_id, msg.msg_id, int(msg.seq_no or 0))

        # 重复消息（重启补拉 / 推送重叠）：只更新游标，不重复回复
        if inserted is None:
            log.debug("跳过重复消息 msg_id=%s", msg.msg_id)
            return

        st = self.emotion.state(self.bot_id, msg.chat_id, msg.chat_type)
        st.last_interaction = now()
        self.account.note_replied(msg.chat_id)

        # 睡眠判断
        state = self.sleep.state_of(self.bot_id) if self.sleep else AWAKE
        if state == ASLEEP:
            log.info("睡眠中，消息已入库待醒来处理（来自 %s）", msg.sender_id)
            BUS.publish("inbound", {"bot_id": self.bot_id, "sleeping": True,
                                    "text": truncate(msg.text, 40)})
            return

        # 群聊：只有被 @ / 提到名字 / 权重够高才响应
        self.scheduler.submit(msg, aliases=self._aliases())
        # 兴趣关键词由 InterestModel 从人设自动生成，这里不再硬编码

    def _aliases(self) -> List[str]:
        """群聊里"叫到她"的所有可能名字。

        必须同时包含：
          - IM 账号实际显示的昵称（群里别人 @ 的就是这个）
          - 人设名 / 自称
        两者不一致时（比如账号昵称和人设名不同），
        只认其中一个会导致她"被叫了却没反应"。
        """
        out: List[str] = []
        for n in (self.persona.name, self.persona.nickname_self,
                  (self.conn.nickname if self.conn else ""),
                  self.settings.boxim.username):
            n = (n or "").strip()
            if n and n not in out:
                out.append(n)
        return out

    def on_event(self, event: str, payload: Any) -> None:
        if event == "online_status":
            uid = payload.get("user_id") if isinstance(payload, dict) else None
            if uid:
                self._maybe_proactive(int(uid))
        elif event == "force_offline":
            BUS.publish("alert", {"level": "error",
                                  "message": "BOT 被强制下线，请检查账号"})

    # ------------------------------------------------------------------
    # 合并后的处理
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 已读不回
    # ------------------------------------------------------------------

    def _should_skip(self, peer_id: int, chat_type: str, text: str,
                     msg: InboundMessage, st: Any,
                     proactive_group: bool) -> bool:
        """她看完先不接话——真人本来就不是有问必答。

        调用前已经 mark_read 过，所以这里的"不回"就是已读不回。
        """
        key = "%s:%s:%s" % (self.bot_id, chat_type, peer_id)
        streak = int(self._skip_streak.get(key, 0))
        last_at = float(self._last_reply_at.get(key, 0.0))
        since = (time.time() - last_at) if last_at else 999.0

        d = self.skip.decide(
            text=text,
            is_text=(msg.msg_type == MSG_TYPE_TEXT),
            at_me=bool(getattr(msg, "at_me", False)),
            stage=getattr(st, "relation", "stranger"),
            annoyance=int(getattr(st, "annoyance", 0) or 0),
            energy=float(getattr(st.emotion, "energy", 0.6) or 0.6),
            hour=time.localtime().tm_hour,
            is_group=msg.is_group,
            proactive=proactive_group,
            streak=streak,
            since_last_reply=since,
            last_user_text=self._last_user_text.get(key, ""),
        )

        self._last_user_text[key] = text
        if not d.skip:
            self._skip_streak[key] = 0
            return False

        self._skip_streak[key] = streak + 1
        log.info("已读不回（%s，概率 %.0f%%）：%s",
                 d.reason, d.prob * 100, (text or "")[:30])
        BUS.publish("skip", {"bot_id": self.bot_id, "peer_id": peer_id,
                             "chat_type": chat_type, "reason": d.reason,
                             "prob": round(d.prob, 2),
                             "text": (text or "")[:60]})
        return True

    def _handle_merged(self, msgs: List[InboundMessage], merged_text: str,
                       bucket: Any = None) -> None:
        """防抖窗口结束后，在后台线程处理。"""
        self.pool.submit(self._process, msgs, merged_text, bucket)

    def _process(self, msgs: List[InboundMessage], merged_text: str,
                 bucket: Any = None) -> None:
        msg = msgs[-1]
        chat_type = msg.chat_type
        peer_id = msg.chat_id
        # 这批消息是不是"她自己想插嘴"（群聊、没人叫她）
        proactive_group = bool(
            bucket is not None and msg.is_group and getattr(bucket, "proactive", False))
        trigger_weight = float(getattr(bucket, "weight", 1.0) or 1.0)

        try:
            st = self.emotion.state(self.bot_id, peer_id, chat_type)
            self.cycle.tick() if self.cycle else None
            self.emotion.tick(st)

            # 生理周期影响情绪
            if self.cycle and self.cycle.active:
                eff = self.cycle.effect()
                if eff:
                    st.emotion.apply({k: v * 0.3 for k, v in eff.items()})

            # 剧本事件影响
            impact = self.account.active_impact()
            if impact:
                st.emotion.apply({k: v * 0.2 for k, v in impact.items()})

            # --- 冷处理检查（冲突系统）---
            if self.emotion.is_cold(st):
                self.conn.mark_read(peer_id, msg.is_group)
                rec = self.emotion.try_reconcile(st, merged_text)
                if rec is None:
                    log.info("冷处理中，已读不回（L%d）", annoy_level(st.annoyance))
                    BUS.publish("conflict", {"event": "ignored", "peer_id": peer_id,
                                             "annoyance": st.annoyance})
                    # 冷战里偶尔甩一个表情过去——比装死不回更真实
                    self.send_sticker_only(peer_id, chat_type, mood="冷漠",
                                           annoyance=st.annoyance,
                                           user_text=merged_text)
                    return
                self._send_planned(peer_id, rec, chat_type, st,
                                   user_text=merged_text)
                return

            # --- 和解尝试 ---
            rec = self.emotion.try_reconcile(st, merged_text)
            if rec:
                self._send_planned(peer_id, rec, chat_type, st,
                                   user_text=merged_text)
                return

            # --- 身份质疑（四次递进）---
            if antiai.is_ai_question(merged_text):
                st.times_asked_ai += 1
                line = antiai.ai_deny_line(st.times_asked_ai)
                st.annoyance = min(100, st.annoyance
                                   + antiai.ai_deny_annoyance_delta(st.times_asked_ai))
                self.emotion.persist(st)
                if st.times_asked_ai >= 4:
                    self._enter_conflict(st, "反复质疑身份")
                self._send_planned(peer_id, line, chat_type, st,
                                   user_text=merged_text)
                return

            # --- 已读 ---
            self.conn.mark_read(peer_id, msg.is_group)

            # --- 已读不回：不必每条都接话 ---
            if self._should_skip(peer_id, chat_type, merged_text, msg,
                                 st, proactive_group):
                return

            # --- 阅读延迟 ---
            time.sleep(self.output.read_delay())

            # --- 纯情绪消息：有时只回一个表情就够 ---
            if self.settings.sticker.enabled and not proactive_group:
                form = self.stickers.should_send(
                    annoyance=st.annoyance, user_text=merged_text,
                    will_reply_text=False)
                if form == "solo" and dice(0.7):
                    mood0 = mood_of(st.emotion,
                                    __import__("datetime").datetime.now().hour)
                    if self.send_sticker_only(peer_id, chat_type, mood=mood0,
                                              user_text=merged_text):
                        log.info("只回了一个表情：%s", merged_text[:30])
                        self.memory.push_working(self.bot_id, peer_id,
                                                 chat_type, "user", merged_text)
                        return

            # --- Agent 工具：需要查资料时先查，结果喂进回复 ---
            tool_note = self._maybe_tool(merged_text, peer_id, msg.is_group)

            # --- 生成 ---
            mood = mood_of(st.emotion, __import__("datetime").datetime.now().hour)
            reply = self._generate(st, merged_text, msgs, mood, chat_type,
                                   peer_id, tool_note=tool_note)
            if not reply:
                return

            # --- 转发指令：要在反AI流水线之前摘出来，别被改写弄坏 ---
            reply, fwd_friend = self._extract_forward(reply)

            # --- 反 AI 检测与修复 ---
            reply = self._antiai_pipeline(reply, merged_text, st)

            # --- 发送 ---
            self._send_planned(peer_id, reply, chat_type, st, mood=mood,
                               user_text=merged_text)

            # --- 转发：像真人一样，先说完话再"顺手"转出去 ---
            if fwd_friend is not None:
                self._do_forward(fwd_friend, msgs)

            # --- 后处理 ---
            self._post_turn(st, merged_text, reply, mood, peer_id, chat_type,
                            proactive_group=proactive_group,
                            trigger_weight=trigger_weight)

        except Exception as exc:
            log.exception("处理消息异常: %s", exc)
            BUS.publish("alert", {"level": "error", "message": f"处理异常: {exc}"})

    # ------------------------------------------------------------------
    # 生成
    # ------------------------------------------------------------------

    def _build_prompt(self, st: Any, user_text: str, msgs: List[InboundMessage],
                      mood: str, chat_type: str, peer_id: int,
                      tool_note: str = "") -> str:
        """装配完整 system prompt（策划案 §3.6）。"""
        segs: List[str] = []
        segs.append(self.persona.base_prompt())
        segs.append("")
        segs.append(self.persona.lifespan_prompt())
        segs.append("")
        segs.append(STAGE_PROMPTS.get(st.relation, STAGE_PROMPTS["stranger"]))

        # 情绪
        m = mood_of(st.emotion, __import__("datetime").datetime.now().hour)
        segs.append("")
        segs.append("【你现在的状态】")
        segs.append(f"心情：{m}（{MOOD_RULES.get(m, '')}）")
        segs.append(f"能量：{st.emotion.energy:.2f}（越低越懒得说话、回得越短）")
        segs.append(f"压力：{st.emotion.stress:.2f}")
        if st.annoyance >= 16:
            segs.append(f"你对这个人有点不满（程度 {st.annoyance}/100），"
                        f"语气可以冷一点、短一点")

        # 生理周期
        if self.cycle and self.cycle.active:
            segs.append("")
            segs.append(f"【身体状态】{self.cycle.describe()}")
            ph = self.cycle.phase
            if ph == "MENSTRUAL":
                segs.append("这几天身体不舒服，容易累、容易烦，说话比平时少。"
                            "但不主动诉苦，被问到了可以承认。")
            elif ph == "LUTEAL" and self.cycle.day >= 24:
                segs.append("最近情绪不太好，说不出具体原因，可能突然烦躁。")
            elif ph == "FOLLICULAR":
                segs.append("这几天状态不错，愿意多聊。")

        # 睡眠/困意
        if self.sleep:
            drow = self.sleep.drowsiness(self.bot_id)
            if drow > 0.3:
                segs.append("")
                segs.append(f"【困意】{drow:.1f}（越高越迷糊），"
                            f"回复要更短、更慢、可以语无伦次")

        # 记忆
        profile, episodic = self.memory.retrieve(self.bot_id, peer_id,
                                                 chat_type, user_text)
        if profile or episodic:
            segs.append("")
            segs.append("【你记得的事】")
            for p in profile[:20]:
                segs.append(f"- {p}")
            if episodic:
                segs.append("【相关的往事】")
                for e in episodic:
                    segs.append(f"- {e}")

        # 场景
        segs.append("")
        segs.append("【此刻】")
        segs.append(f"时间：{human_time()}（{fmt_clock(minute_of_day())}）")
        if chat_type == "group":
            try:
                members = self.conn.im.get_group_members(peer_id) or []
                names = [m.get("nickName") or m.get("userName") or ""
                         for m in members[:12]]
                segs.append(f"这是群聊，群里有：{'、'.join(n for n in names if n)}")
                segs.append("群里说话要更随意，被@了必须回；不相关的话题可以只看着不说话")
            except Exception:
                segs.append("这是群聊，说话随意一点")
        else:
            segs.append("这是私聊")

        segs.append("")
        segs.append(self.persona.anti_ai_prompt())

        # 转发能力：只在内容真的值得分享时用，写法要在回复最前面单独一行
        if self.settings.humanize.forward_enabled:
            segs.append("")
            segs.append("【转发】如果你觉得她刚发的东西很有意思、想分享给别的朋友，"
                        "可以在回复的最前面单独加一行 [转发:好友昵称]，"
                        "比如：[转发:林小雨]。系统会把对方刚才发的消息原样转给那位好友，"
                        "你写的其余文字会照常回给对方（可以说一句\"我转给我朋友看看\"）。"
                        "好友昵称必须写准确，记不清就别转；也别频繁转，"
                        "一晚上转一次都嫌多，真的觉得好笑或值得一说才转。")

        segs.append("")
        segs.append("【任务】")
        if tool_note:
            segs.append(f"【刚查到的资料】{tool_note}")
            segs.append("上面的资料是你刚查的。回复时自然地把它用上，"
                        "像你自己本来就知道一样；查到的东西跟聊天对不上就别硬扯。")
        segs.append(f'对方刚说："{user_text}"')
        segs.append("以你的身份回一条消息。只输出消息本身，不要引号，不要任何说明。"
                    "不要复述对方的话，不要总结对话。")
        return "\n".join(segs)

    def _generate(self, st: Any, user_text: str, msgs: List[InboundMessage],
                  mood: str, chat_type: str, peer_id: int,
                  tool_note: str = "") -> str:
        system = self._build_prompt(st, user_text, msgs, mood, chat_type,
                                    peer_id, tool_note=tool_note)
        history = self.memory.working(self.bot_id, peer_id, chat_type)
        temperature = 0.92
        if mood in ("烦", "很烦，别惹我"):
            temperature = 0.85

        # 长回复先发 LOADING 状态
        if len(user_text) > 60 and self.conn:
            try:
                self.output.send_loading(self.conn, peer_id, chat_type == "group")
            except Exception:
                pass

        try:
            out = self.brain.complete(TASK_REPLY, system, user_text,
                                      temperature=temperature, max_tokens=180,
                                      history=history)
        except LLMError as exc:
            log.error("生成失败: %s", exc)
            BUS.publish("alert", {"level": "error", "message": f"生成失败: {exc}"})
            return ""
        return (out or "").strip().strip('"').strip("'").strip()

    # ------------------------------------------------------------------
    # 转发
    # ------------------------------------------------------------------

    _FORWARD_RE = re.compile(
        r"^[ \t]*[【\[]\s*转发(?:给)?[:：]\s*(.+?)[】\]][ \t]*$", re.M)

    def _extract_forward(self, reply: str) -> Tuple[str, Optional[Any]]:
        """从回复里摘出转发指令。

        指令格式：回复最前面单独一行 [转发:好友昵称]（【】/：均兼容）。
        返回 (去掉指令的回复, 目标好友对象)；任何一步解析不出来就
        当作普通文本放行，绝不能因为指令写错吞掉整条回复。
        """
        if not self.settings.humanize.forward_enabled:
            return reply, None
        m = self._FORWARD_RE.search(reply or "")
        if not m:
            return reply, None
        name = m.group(1).strip().strip('"').strip()
        rest = (reply[:m.start()] + reply[m.end():]).strip()
        if not name or not rest:
            return reply, None    # 指令占了整条回复 → 别当指令处理

        friend = self._resolve_friend(name)
        if friend is None:
            log.info("转发指令的目标好友不存在：%s（忽略指令）", name)
            return rest, None

        # 频率限制：转太勤不像人，直接把指令丢了
        last = self._last_forward_at.get(str(self.bot_id), 0)
        if time.time() - last < self.settings.humanize.forward_min_interval:
            log.info("距上次转发太近，忽略转发指令")
            return rest, None
        return rest, friend

    def _resolve_friend(self, name: str) -> Optional[Any]:
        """按昵称/备注找好友。精确 → 前缀 → 包含，三级兜底。"""
        if not self.conn or not name:
            return None
        try:
            friends = self.conn.im.get_friends() or []
        except Exception as exc:
            log.warning("取好友列表失败: %s", exc)
            return None
        low = name.lower()

        def names_of(f: Any) -> List[str]:
            return [x for x in (getattr(f, "nick_name", ""),
                                getattr(f, "show_nick_name", ""),
                                getattr(f, "remark_nick_name", "")) if x]

        for f in friends:
            if any(n.lower() == low for n in names_of(f)):
                return f
        for f in friends:
            if any(n.lower().startswith(low) for n in names_of(f)):
                return f
        for f in friends:
            if any(low in n.lower() for n in names_of(f)):
                return f
        return None

    def _do_forward(self, friend: Any, msgs: List[InboundMessage]) -> None:
        """把收到的消息原样转给目标好友（延迟一下，像随手转的）。"""
        if not self.conn or friend is None:
            return
        batch = [m for m in msgs if m.text][-self.settings.humanize.forward_max_msgs:]
        if not batch:
            return
        time.sleep(random.uniform(1.0, 2.5))

        ok = 0
        for m in batch:
            try:
                if self.conn.forward_message(m, friend.id):
                    ok += 1
                    if len(batch) > 1:
                        time.sleep(random.uniform(0.6, 1.4))
            except Exception as exc:
                log.warning("转发第 %s 条失败: %s", m.msg_id or "?", exc)

        if not ok:
            return
        self._last_forward_at[str(self.bot_id)] = time.time()

        # 给两个会话都留个痕迹，之后聊天才接得上"我刚才转给你看的那张图"
        desc = " / ".join(truncate(m.text, 40) for m in batch)
        try:
            conv_id = self.db.ensure_conversation(self.bot_id, friend.id, "private")
            self.db.insert_message(self.bot_id, conv_id, "bot",
                                   f"[转发] {desc}", ts=now())
            self.db.execute(
                "UPDATE conversations SET last_ts=? WHERE id=?", (now(), conv_id))
        except Exception:
            conv_id = 0
        self.memory.push_working(self.bot_id, friend.id, "private", "bot",
                                 f"[转发] {desc}")
        BUS.publish("forward", {
            "bot_id": self.bot_id, "target_id": friend.id,
            "target_name": getattr(friend, "nick_name", ""),
            "count": ok, "preview": truncate(desc, 80),
        })
        log.info("已把 %d 条消息转给 %s", ok, getattr(friend, "nick_name", friend.id))

    # ------------------------------------------------------------------
    # Agent 工具
    # ------------------------------------------------------------------

    def _tool_quota_ok(self) -> bool:
        """每日调用配额，防刷。"""
        tc = self.settings.tools
        today = today_str()
        used_day, used = self._tool_quota.get(str(self.bot_id), ("", 0))
        if used_day != today:
            used_day, used = today, 0
        return used < int(tc.daily_limit)

    def _tool_quota_used(self) -> None:
        today = today_str()
        used_day, used = self._tool_quota.get(str(self.bot_id), ("", 0))
        if used_day != today:
            used_day, used = today, 0
        self._tool_quota[str(self.bot_id)] = (used_day, used + 1)

    def _maybe_tool(self, user_text: str, peer_id: int, is_group: bool) -> str:
        """让轻量决策 LLM 判断是否需要调用工具。返回注入 prompt 的资料文本。"""
        tc = self.settings.tools
        if not tc.enabled or not self.tools or not self.brain:
            return ""
        if not self._tool_quota_ok():
            return ""

        system = (
            "你是工具调度器。判断要回复用户这条消息，是否必须先调用外部工具查资料。\n"
            "可用工具：\n" + self.tools.specs_text() + "\n"
            "另有 draw 工具：按描述画一张图，参数 {\"prompt\":\"画面描述\"}。\n\n"
            "判断规则：\n"
            "- 只有查了才能答对的才调用：实时天气、最新消息/新闻、热搜、汇率、"
            "币价、翻译、词条解释、节假日、画图请求\n"
            "- 闲聊、情绪、观点、日常问答、已经知道的事——一律不调用\n"
            "- 一次最多调用一个工具；不确定就不调用\n"
            "- 用户没让画图就不要用 draw\n\n"
            "输出严格 JSON，不要多余文字：\n"
            '{"tool":"工具名","args":{参数}} 或 {"tool":null,"args":{}}'
        )
        try:
            res = self.brain.complete_json(
                TASK_TOOL, system, truncate(user_text, 300),
                temperature=0.1, max_tokens=tc.decision_max_tokens)
        except Exception as exc:
            log.debug("工具决策失败: %s", exc)
            return ""
        if not isinstance(res, dict):
            return ""
        name = str(res.get("tool") or "").strip()
        if not name:
            return ""
        args = res.get("args") if isinstance(res.get("args"), dict) else {}

        # 画图很慢，异步生成后直接把图发到会话里
        if name == "draw":
            prompt = str(args.get("prompt") or "").strip()
            if not prompt:
                return ""
            self._tool_quota_used()
            self.pool.submit(self._send_generated_image, peer_id, is_group, prompt)
            log.info("画图任务已排入队列：%s", prompt[:60])
            return "（你正在按需求画图，画好会直接发图片过去。回复时可以说稍等、正在画）"

        if not self.tools.has(name):
            return ""
        self._tool_quota_used()
        return self.tools.run(name, args)

    def _send_generated_image(self, peer_id: int, is_group: bool,
                              prompt: str) -> None:
        """后台画图并发到会话。"""
        if not self.conn or not self.media:
            return
        try:
            path = self.media.generate(prompt)
            if not path:
                return
            self.conn.send_image(peer_id, path, is_group=is_group)
            conv_id = self.db.ensure_conversation(self.bot_id, peer_id,
                                                  "group" if is_group else "private")
            self.db.insert_message(self.bot_id, conv_id, "bot",
                                   "[图片] " + truncate(prompt, 60), ts=now())
            self.memory.push_working(self.bot_id, peer_id,
                                     "group" if is_group else "private", "bot",
                                     "[图片] " + truncate(prompt, 60))
            log.info("画好的图已发送：%s", prompt[:60])
        except Exception as exc:
            log.warning("画图/发送失败: %s", exc)

    # ------------------------------------------------------------------
    # 反 AI 流水线
    # ------------------------------------------------------------------

    def _antiai_pipeline(self, reply: str, user_text: str, st: Any) -> str:
        """检测 → 修复 → 噪声注入 → 软化标点。"""
        limit = self.settings.humanize.split_max_chars
        res = antiai.detect(reply, user_message=user_text, max_chars=limit)
        BUS.publish("antiai", {
            "text": truncate(reply, 60), **res.to_dict(),
        })

        if res.action == "regenerate":
            log.info("AI 感过高(%d)，重生成", res.score)
            for _ in range(2):
                try:
                    alt = self.brain.complete(
                        TASK_REPLY,
                        "把下面这句话改成真人聊天时会说的话。要短、口语、不完整。"
                        "只输出改写结果。",
                        reply, temperature=0.95, max_tokens=120,
                    )
                except Exception:
                    break
                alt = (alt or "").strip().strip('"')
                r2 = antiai.detect(alt, user_message=user_text, max_chars=limit)
                if r2.score < res.score:
                    reply, res = alt, r2
                if r2.action == "pass":
                    break
        elif res.action == "patch":
            log.info("AI 感中等(%d)，局部改写", res.score)
            reply = antiai.repair(reply, self.brain, res.hits)

        # 噪声注入：睡意越强注入越多
        drow = self.sleep.drowsiness(self.bot_id) if self.sleep else 0.0
        strength = 1.0 + drow
        if st.annoyance >= 50:
            strength *= 0.4      # 生气时不加填充词
        reply = antiai.inject_noise(reply, strength=strength)
        reply = antiai.soften_punctuation(reply)

        # 记录统计
        try:
            fin = antiai.detect(reply, user_message=user_text, max_chars=limit)
            self.db.execute(
                "INSERT INTO antiai_stats(ts, score, hits, text, passed) "
                "VALUES(?,?,?,?,?)",
                (now(), fin.score, json.dumps(fin.hits, ensure_ascii=False),
                 truncate(reply, 200), int(fin.passed)),
            )
        except Exception:
            pass
        return reply

    # ------------------------------------------------------------------
    # 发送
    # ------------------------------------------------------------------

    def _send_planned(self, peer_id: int, text: str, chat_type: str, st: Any,
                      mood: str = "", at_users: Optional[List[int]] = None,
                      quote_id: int = 0, user_text: str = "") -> int:
        """按拟人计划发送。

        user_text 用于判断要不要在文字后面补一个表情——对方说了什么，
        决定了配哪个表情才不突兀。
        """
        if not self.conn:
            return 0
        # 记下"刚回过"：刚回完不该马上又接话，这条供已读不回判断
        self._last_reply_at["%s:%s:%s" % (self.bot_id, chat_type, peer_id)] = time.time()
        if not self.scheduler.daily_limit_ok(self.bot_id):
            return 0

        is_group = chat_type == "group"
        drow = self.sleep.drowsiness(self.bot_id) if self.sleep else 0.0
        conv_id = self.db.ensure_conversation(self.bot_id, peer_id, chat_type)

        # 要不要配表情：先掷骰子决定形态，再选图。选不到就不发。
        sticker = None
        if self.settings.sticker.enabled and text:
            form = self.stickers.should_send(annoyance=st.annoyance,
                                            user_text=user_text)
            if form == "append":
                sticker = self.stickers.pick(
                    bot_id=self.bot_id, chat_id=peer_id, mood=mood,
                    annoyance=st.annoyance, user_text=user_text,
                    energy=st.emotion.energy, drowsy=drow,
                    brain=self.brain, context=f"{user_text} / {text}")

        sent = 0
        if text:
            plan = self.output.plan(text, energy=st.emotion.energy,
                                    drowsiness=drow, mood=mood)
            if plan:
                # 发送在同步上下文中；这里已经处于线程池线程，可以安全 sleep
                sent += self.output.execute(
                    self.conn, peer_id, plan, is_group=is_group,
                    at_users=at_users, quote_id=quote_id,
                    bot_id=self.bot_id, db=self.db, conv_id=conv_id,
                )
                self.memory.push_working(self.bot_id, peer_id, chat_type,
                                         "bot", text)

        # 文字之后补一个表情（间隔 0.4~1.2 秒，像随手点了一下）
        if sticker is not None:
            time.sleep(random.uniform(0.4, 1.2))
            sent += self._send_sticker(peer_id, sticker, chat_type, conv_id)

        self._last_sent = time.time()
        return sent

    # ------------------------------------------------------------------
    # 表情包
    # ------------------------------------------------------------------

    def _send_sticker(self, peer_id: int, sticker: Dict[str, Any],
                      chat_type: str, conv_id: int = 0) -> int:
        """发一张表情。返回发送条数（0 或 1）。"""
        if not self.conn or not sticker:
            return 0
        if not int(sticker.get("id") or 0):
            return 0
        # 整个表情对象传下去：客户端渲染靠 content.imageUrl，
        # 只传 id 会被拼成 {"stickerId":N}，对方看到"undefined"
        try:
            mid = self.conn.send_sticker(peer_id, sticker,
                                         is_group=(chat_type == "group"))
        except Exception as exc:
            log.warning("发表情失败: %s", exc)
            return 0
        if not mid:
            return 0

        self.stickers.note_sent(self.bot_id, peer_id, sticker)
        self.memory.push_working(self.bot_id, peer_id, chat_type, "bot",
                                 "[表情] " + (sticker.get("name") or ""))
        if conv_id:
            try:
                self.db.insert_message(self.bot_id, conv_id, "bot",
                                       "[表情] " + (sticker.get("name") or ""),
                                       ts=now())
                self.db.execute(
                    "UPDATE conversations SET last_ts=? WHERE id=?",
                    (now(), conv_id))
            except Exception:
                pass
        BUS.publish("sticker", {
            "event": "sent", "bot_id": self.bot_id, "chat_id": peer_id,
            "name": sticker.get("name"), "group": chat_type == "group",
        })
        log.info("发出表情：%s", sticker.get("name"))
        self._last_sent = time.time()
        return 1

    def send_sticker_only(self, peer_id: int, chat_type: str,
                          mood: str = "", annoyance: int = 0,
                          user_text: str = "") -> int:
        """只发一张表情，不回文字（纯情绪回应 / 冷战敷衍）。"""
        if not self.settings.sticker.enabled or not self.conn:
            return 0
        if not self.scheduler.daily_limit_ok(self.bot_id):
            return 0
        st = self.emotion.state(self.bot_id, peer_id, chat_type)
        drow = self.sleep.drowsiness(self.bot_id) if self.sleep else 0.0
        sticker = self.stickers.pick(
            bot_id=self.bot_id, chat_id=peer_id, mood=mood,
            annoyance=annoyance or st.annoyance, user_text=user_text,
            energy=st.emotion.energy, drowsy=drow,
            brain=self.brain, context=user_text)
        if sticker is None:
            return 0
        conv_id = self.db.ensure_conversation(self.bot_id, peer_id, chat_type)
        time.sleep(random.uniform(0.5, 1.5))
        return self._send_sticker(peer_id, sticker, chat_type, conv_id)

    # ------------------------------------------------------------------
    # 回合后处理
    # ------------------------------------------------------------------

    def _post_turn(self, st: Any, user_text: str, reply: str, mood: str,
                   peer_id: int, chat_type: str,
                   proactive_group: bool = False,
                   trigger_weight: float = 1.0) -> None:
        self.memory.push_working(self.bot_id, peer_id, chat_type, "user", user_text)

        # 群聊参与状态：记下"刚说过话"（供下一轮的惯性加成）
        if chat_type == "group" and self.interest is not None:
            try:
                self.interest.note_spoke(peer_id, self.bot_id)
                if proactive_group:
                    self.interest.note_proactive(peer_id, self.bot_id)
            except Exception as exc:
                log.debug("记录群参与状态失败: %s", exc)

        # 情绪更新
        self.emotion.update_from_turn(st, user_text, reply)
        self.emotion.raise_intimacy(st, 0.02)
        self.emotion.maybe_advance_stage(st, user_text)

        new_mood = mood_of(st.emotion, __import__("datetime").datetime.now().hour)
        phase = self.cycle.phase if (self.cycle and self.cycle.active) else ""
        self.emotion.log_emotion(st, new_mood, phase)

        # 记忆抽取
        try:
            self.memory.extract_and_store(self.bot_id, peer_id, chat_type,
                                          user_text, reply)
        except Exception as exc:
            log.debug("记忆抽取异常: %s", exc)

        # 个签：情绪跃迁时换
        prev_sig = self.account.current_signature()
        if new_mood != mood:
            new_sig = self.account.maybe_update_signature(new_mood, mood)
            if new_sig and self.conn:
                self.conn.set_signature(new_sig)

        # 生活事件
        self.account.tick_life_events()
        self.account.tick_script_events()

        # 状态推进
        if self.sleep:
            self.sleep.check_transition(self.bot_id, st.emotion.energy,
                                        st.emotion.pleasure)

    def _enter_conflict(self, st: Any, reason: str) -> None:
        self.emotion.raise_annoyance(st, 30, reason)
        log.warning("进入冲突状态：%s", reason)
        BUS.publish("conflict", {"event": "enter", "peer_id": st.peer_id,
                                 "reason": reason, "annoyance": st.annoyance})

    # ------------------------------------------------------------------
    # 睡眠回调
    # ------------------------------------------------------------------

    def _on_sleep(self) -> None:
        """睡着：记录游标 → 真正断开 WS。"""
        log.info("进入睡眠，准备断开连接")
        try:
            for conv in self.db.conversations_of(self.bot_id):
                self.db.save_cursor(int(conv["id"]), int(conv["last_msg_id"] or 0),
                                    int(conv["last_seq_no"] or 0))
            if self.conn:
                self.conn.stop_listening()
        except Exception as exc:
            log.error("入睡处理异常: %s", exc)

    def _on_wake(self) -> None:
        """醒来：重连 → 补拉离线消息 → 按节奏投递。"""
        if self._wake_flush_running:
            return
        self._wake_flush_running = True
        log.info("醒来，准备重连")
        try:
            if self.conn:
                self.conn.reconnect()
            time.sleep(self.settings.sleep.waking_lead_min * 60)
            if self.conn:
                self.conn.sync_offline()
        except Exception as exc:
            log.error("醒来处理异常: %s", exc)
        finally:
            self._wake_flush_running = False

    # ------------------------------------------------------------------
    # 主动消息
    # ------------------------------------------------------------------

    def _maybe_proactive(self, peer_id: int) -> None:
        try:
            conv = self.db.get_conversation(self.bot_id, peer_id, "private")
            if conv is None:
                return
            last_ts = int(conv["last_ts"] or 0)
            # 从没聊过（last_ts=0）就不主动——否则会把新加的好友挨个骚扰一遍
            if last_ts <= 0:
                return
            st = self.emotion.state(self.bot_id, peer_id, "private")
            hours = (now() - last_ts) / 3600.0
            import datetime as _dt
            hour = _dt.datetime.now().hour
            ok, line = self.account.should_proactive(
                peer_id, is_online=True, hours_since=hours,
                relation=st.relation, hour=hour,
            )
            if ok and line:
                self._send_planned(peer_id, line, "private", st)
        except Exception as exc:
            log.debug("主动消息检查异常: %s", exc)

    # ------------------------------------------------------------------
    # 对外
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        st = self.emotion.state(self.bot_id, 0, "private") if self.bot_id else None
        sig = self.account.current_signature()

        # 睡眠面板需要的字段（控制台直接读）
        sleep_d = self.sleep.describe(self.bot_id) if self.sleep else {}
        plan = sleep_d.get("plan") or {}

        # 表情库概况
        sticker_n = 0
        try:
            sticker_n = self.stickers.count()
        except Exception:
            pass

        d = {
            "bot_id": self.bot_id,
            "name": self.persona.name,
            "nickname": self.conn.nickname if self.conn else "",
            "gender": self.persona.gender,
            "connected": bool(self.conn and self.conn.connected),
            "listening": bool(self.conn and self.conn.listening),
            "state": self.sleep.state_of(self.bot_id) if self.sleep else AWAKE,
            "sleep_state": sleep_d.get("state", AWAKE),
            "sleep_plan": ("%s → %s" % (plan.get("sleep", "--"), plan.get("wake", "--"))
                           if plan else "--"),
            "sleep_text": (self.sleep.last_sleep_text(self.bot_id)
                           if self.sleep else ""),
            "signature": sig,
            "relation": st.relation if st else "stranger",
            "stage_label": None,   # 由控制台补（避免这里依赖 persona 常量）
            "mood": mood_of(st.emotion, __import__("datetime").datetime.now().hour) if st else "",
            "annoyance": st.annoyance if st else 0,
            "emotion": st.emotion.to_json() if st else {},
            "physio_enabled": bool(self.cycle and self.cycle.active),
            "physio": self.cycle.describe() if (self.cycle and self.cycle.active) else "",
            "cycle_phase": (self.cycle.phase_label
                            if (self.cycle and self.cycle.active) else ""),
            "cycle_day": (self.cycle.day if (self.cycle and self.cycle.active) else None),
            "cycle_mult": (self.cycle.annoyance_multiplier()
                           if (self.cycle and self.cycle.active) else None),
            "cycle_effect": (", ".join("%s%+.2f" % (k, v)
                                       for k, v in (self.cycle.effect() or {}).items())
                             if (self.cycle and self.cycle.active) else ""),
            "sleep": sleep_d,
            "stickers": sticker_n,
            "interests": (self.interest.interest_topics(self.bot_id)
                          if self.interest else []),
            "cost_today": self.brain.cost_today(),
            # 主动骚扰开关状态（控制台展示用）
            "harass": {
                "enabled": bool(getattr(self.settings.harass, "enabled", False)),
                "private": bool(getattr(self.settings.harass, "private_enabled", False)),
                "group": bool(getattr(self.settings.harass, "group_enabled", False)),
                "voice": bool(getattr(self.settings.harass, "voice_enabled", False)),
                "call": bool(getattr(self.settings.harass, "call_enabled", False)),
            },
        }
        return d

    def stop(self) -> None:
        try:
            if self.conn:
                self.conn.stop_listening()
        except Exception:
            pass
        log.info("BOT 已停止")
