# -*- coding: utf-8 -*-
"""状态与运行上下文。

两个不同的东西，别混：

* ``AgenticState`` —— 进 checkpointer 的状态，跨轮持久化，只放「语义」。
  不要把检索原文塞进来：那会让检查点膨胀，也会让上下文预算失控。
* ``RunContext``   —— 单次请求的内存上下文，进程内有效，只放「观测」。
  工具调了什么、返回多少字、第几次失败，都记在这里，供 trace 与评估用。
"""
from __future__ import annotations

import contextvars
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain.agents import AgentState
from typing_extensions import NotRequired, TypedDict

# ---------------------------------------------------------------- 图状态（进 checkpointer）


class AgenticState(AgentState):
    """在 AgentState(messages) 之上加少量语义字段。

    全部 NotRequired：首次调用只传 messages 也能跑，checkpointer 会保留上一轮的值。
    """

    plan: NotRequired[Dict[str, Any]]          # 最近一次 check_constraints 的输入
    violations: NotRequired[List[Dict]]        # 最近一次约束校验结果
    preferences: NotRequired[Dict[str, str]]   # 本轮生效的用户偏好快照
    refused: NotRequired[bool]                 # 本轮是否走了「明确拒答」分支
    degraded: NotRequired[bool]                # 工具连续失败，已降级


@dataclass
class AgentContext:
    """注入给工具的运行期身份。thread_id 必须带 user_id，见 ADR「多租户串号」。"""

    user_id: str = "anon"
    session_id: str = "default"
    thread_id: str = ""


# ---------------------------------------------------------------- 运行上下文（不进状态）


@dataclass
class ToolEvent:
    """一次工具调用的观测记录。失败也要记，否则定位不了「第几步挂的」。"""

    name: str
    args: Dict[str, Any]
    ok: bool = True
    code: str = ""
    message: str = ""
    chars: int = 0
    elapsed: float = 0.0
    seq: int = 0

    def brief(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "tool": self.name,
            "args": self.args,
            "ok": self.ok,
            "code": self.code,
            "message": self.message[:200],
            "chars": self.chars,
            "elapsed": round(self.elapsed, 2),
        }


@dataclass
class RunContext:
    """一次 ask 的观测容器。工具与中间件都往这里写，最后一次性交给 capture。"""

    evidence: List[Dict[str, Any]] = field(default_factory=list)
    tools: List[ToolEvent] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    trims: int = 0
    graph_calls: int = 0
    started: float = field(default_factory=time.time)

    # --- 证据：模型这一轮真正看到的文本，L1 接地校验的输入
    def add_evidence(self, tool: str, text: str, **extra: Any) -> None:
        text = (text or "").strip()
        if not text:
            return
        rec = {"tool": tool, "text": text}
        rec.update({k: v for k, v in extra.items() if v not in (None, "")})
        self.evidence.append(rec)

    # --- 工具调用：失败保真，错误原文不吞
    def add_tool(self, name: str, args: Dict[str, Any], ok: bool, code: str = "",
                 message: str = "", chars: int = 0, elapsed: float = 0.0) -> None:
        self.tools.append(
            ToolEvent(
                name=name, args=args or {}, ok=ok, code=code, message=message or "",
                chars=chars, elapsed=elapsed, seq=len(self.tools) + 1,
            )
        )

    @property
    def failures(self) -> int:
        return sum(1 for t in self.tools if not t.ok)

    def tool_names(self) -> List[str]:
        return [t.name for t in self.tools]


_RUN_CTX: contextvars.ContextVar[Optional[RunContext]] = contextvars.ContextVar(
    "agentic_run_ctx", default=None
)


def new_run() -> RunContext:
    ctx = RunContext()
    _RUN_CTX.set(ctx)
    return ctx


def current() -> RunContext:
    """工具里取运行上下文。离线单测直接调工具时没有上下文，给个临时对象兜底。"""
    ctx = _RUN_CTX.get()
    if ctx is None:
        ctx = RunContext()
        _RUN_CTX.set(ctx)
    return ctx


def clear_run() -> None:
    _RUN_CTX.set(None)
