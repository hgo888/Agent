# -*- coding: utf-8 -*-
"""兼容层：CLI 与 Web 后端仍从这里拿入口，但实现已经全部搬到 ``agentic/``。

为什么要保留这层：``server.py``、``System_Agent.py``、``evalkit`` 都按
``ask_stream(history, emit, capture)`` 这个签名调用，重构执行结构不该逼着
三个入口同时改。这里只做名称映射，不再有任何编排逻辑。

改造前：路由 LLM → 三个各自写死「检索→评分→改写→生成」的图。
改造后：一个 create_agent，模型自己决定调哪个工具；路由是工具调用的副产物。
"""
from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.messages import AnyMessage, ToolMessage

from agentic.agent import (  # noqa: F401
    ROUTE_META,
    ask,
    ask_stream,
    compiled_agent,
    reset_thread,
    resume,
    shutdown,
)

# 旧名字保留：scripts/draw_graphs.py 与若干文档按这个名字引用
compiled_workflow = compiled_agent


def extract_contexts(messages: List[AnyMessage], history: List[AnyMessage]) -> List[Dict[str, str]]:
    """兼容旧接口：从消息流里取本轮 ToolMessage。

    新链路已经由中间件在工具执行时记录证据（``capture["contexts"]``），
    这个函数只留给还没改过来的调用方。
    """
    seen = {id(m) for m in history}
    out: List[Dict[str, str]] = []
    seen_text = set()
    for msg in messages:
        if not isinstance(msg, ToolMessage) or id(msg) in seen:
            continue
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        if not text or text in seen_text:
            continue
        seen_text.add(text)
        out.append({"tool": getattr(msg, "name", "") or "retriever", "text": text})
    return out
