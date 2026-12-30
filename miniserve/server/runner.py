"""把 continuous batching 引擎包成一个后台线程，供异步 HTTP 层调用。

为什么需要独立线程：

- `LLMEngine.step()` 是同步阻塞的（一次 CUDA 前向 + 调度），跑在 asyncio 事件循环里
  会把所有连接卡住；
- 但引擎本身**不能并发调用**（调度器 / 块分配器 / KV 池都是单线程状态）。
  多个 HTTP 请求并发进来时，正确做法不是加锁，而是让它们全部进同一个队列，
  由引擎线程每个 step 重新组批 —— 这正是 continuous batching 的语义。

数据流：

    HTTP handler ──submit()──▶ pending deque ──▶ 引擎线程 add_request()
                                                    │
                                             engine.step()
                                                    │
        asyncio.Queue ◀── call_soon_threadsafe ─────┘  每产生新 token 推一个 StreamEvent
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

from ..engine import LLMEngine
from ..sampling import SamplingParams


@dataclass
class StreamEvent:
    """推给 HTTP 层的事件：一个 token，或一次结束（finish / error）。"""

    kind: str                 # "token" | "finish" | "error"
    token_id: int = 0
    finish_reason: str = ""
    num_output_tokens: int = 0
    error: str = ""
    logprob: Optional[Dict] = None   # O7：{"logprob": float, "top": [(id, lp)]}


class RequestHandle:
    """一条在途请求的句柄：异步队列 + 已推给客户端的 token 计数。"""

    def __init__(self, loop: asyncio.AbstractEventLoop, prompt_ids: List[int],
                 max_new_tokens: int, sampling: SamplingParams,
                 return_logprobs: bool = False, top_logprobs: int = 0):
        self.loop = loop
        self.prompt_ids = prompt_ids
        self.max_new_tokens = max_new_tokens
        self.sampling = sampling
        self.return_logprobs = return_logprobs
        self.top_logprobs = top_logprobs
        self.queue: "asyncio.Queue[StreamEvent]" = asyncio.Queue()
        self.seq = None                 # 引擎线程填上的 Sequence
        self.num_sent = 0
        self.cancelled = False
        self.created_at = time.perf_counter()

    def _push(self, event: StreamEvent) -> None:
        try:
            self.loop.call_soon_threadsafe(self.queue.put_nowait, event)
        except RuntimeError:  # 事件循环已关闭（服务正在退出）
            pass


class QueueFull(Exception):
    """pending 队列超过上限（背压）：HTTP 层应回 429。"""


class EngineRunner:
    """独占一个 `LLMEngine` 的后台线程。"""

    def __init__(self, engine: LLMEngine, eos_token_id: Optional[int] = None,
                 max_pending: int = 256):
        self.engine = engine
        self.eos_token_id = eos_token_id
        self.max_pending = int(max_pending)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: Deque[RequestHandle] = deque()
        self._live: Dict[int, RequestHandle] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.steps = 0

    @property
    def num_pending(self) -> int:
        with self._lock:
            return len(self._pending)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="miniserve-engine", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    # ------------------------------------------------------------------
    # 提交（可在任意线程调用）
    # ------------------------------------------------------------------
    def submit(self, prompt_ids: List[int], max_new_tokens: int,
               sampling: SamplingParams, *, return_logprobs: bool = False,
               top_logprobs: int = 0) -> RequestHandle:
        loop = asyncio.get_running_loop()
        handle = RequestHandle(loop, list(prompt_ids), max_new_tokens, sampling,
                               return_logprobs=return_logprobs, top_logprobs=top_logprobs)
        with self._cond:
            if len(self._pending) >= self.max_pending:
                raise QueueFull(
                    f"pending 队列已满（{self.max_pending}），请稍后重试"
                )
            self._pending.append(handle)
            self._cond.notify()
        return handle

    # ------------------------------------------------------------------
    # 引擎线程主循环
    # ------------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                while self._pending:
                    self._admit(self._pending.popleft())
                has_work = self.engine.scheduler.has_unfinished()
                if not has_work:
                    self._cond.wait(timeout=0.05)
                    # 被唤醒后再检查一次 pending
                    if not self._pending:
                        continue
                    while self._pending:
                        self._admit(self._pending.popleft())

            self._apply_cancellations()
            if not self.engine.scheduler.has_unfinished():
                continue
            try:
                self.engine.step()
                self.steps += 1
            except Exception as exc:  # pragma: no cover - 防御：把错误推给所有在途请求
                self._fail_all(f"engine step failed: {exc!r}")
                continue
            self._publish()

    def _admit(self, handle: RequestHandle) -> None:
        try:
            seq = self.engine.add_request(
                handle.prompt_ids,
                max_new_tokens=handle.max_new_tokens,
                sampling=handle.sampling,
                eos_token_id=self.eos_token_id,
                return_logprobs=handle.return_logprobs,
                top_logprobs=handle.top_logprobs,
            )
        except Exception as exc:
            handle._push(StreamEvent(kind="error", error=f"add_request failed: {exc!r}"))
            return
        handle.seq = seq
        self._live[seq.seq_id] = handle

    def _apply_cancellations(self) -> None:
        """客户端断开后把对应 sequence 从引擎里摘掉并归还块。"""
        if not self._live:
            return
        sched = self.engine.scheduler
        for seq_id, handle in list(self._live.items()):
            if not handle.cancelled:
                continue
            seq = handle.seq
            if seq is None:
                self._live.pop(seq_id, None)
                continue
            if not seq.is_finished:
                seq.mark_finished("abort")
                if seq.kv is not None:
                    seq.kv.free()
                    seq.kv = None
                if seq in sched.waiting:
                    try:
                        sched.waiting.remove(seq)
                    except ValueError:
                        pass
                    sched.finished.append(seq)
                elif seq in sched.running:
                    sched.finish(seq)
            self._publish()

    def _publish(self) -> None:
        """把每个在途 sequence 新增的 output token 与结束事件推给调用方。"""
        for seq_id, handle in list(self._live.items()):
            seq = handle.seq
            out = seq.output_ids
            while handle.num_sent < len(out):
                tok = out[handle.num_sent]
                idx = handle.num_sent
                handle.num_sent += 1
                lp = (seq.output_logprobs[idx]
                      if handle.return_logprobs and idx < len(seq.output_logprobs) else None)
                handle._push(StreamEvent(kind="token", token_id=tok, logprob=lp))
            if seq.is_finished:
                handle._push(
                    StreamEvent(
                        kind="finish",
                        finish_reason=seq.finish_reason or "stop",
                        num_output_tokens=len(out),
                    )
                )
                self._live.pop(seq_id, None)

    def _fail_all(self, message: str) -> None:
        for seq_id, handle in list(self._live.items()):
            handle._push(StreamEvent(kind="error", error=message))
            self._live.pop(seq_id, None)
