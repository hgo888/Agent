# -*- coding: utf-8 -*-
"""Agentic 执行层：把「检索管线」重构成「模型决定调什么工具」。

对外只暴露三样东西，其余都是内部实现：
    build_agent()     编译好的单智能体（create_agent + 工具 + 中间件 + checkpointer）
    ask_stream(...)   跑一轮，逐事件回调（供 CLI / Web / 评估复用）
    reset_thread(...) 删除某个 thread 的检查点（清空会话 / 评估用例隔离）
"""
from agentic.agent import (  # noqa: F401
    ROUTE_META,
    ask,
    ask_stream,
    build_agent,
    compiled_agent,
    get_agent,
    reset_thread,
    resume,
    shutdown,
)

__all__ = [
    "ROUTE_META",
    "ask",
    "ask_stream",
    "build_agent",
    "compiled_agent",
    "get_agent",
    "reset_thread",
    "resume",
    "shutdown",
]
