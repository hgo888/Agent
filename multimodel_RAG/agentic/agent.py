# -*- coding: utf-8 -*-
"""单智能体装配：模型 + 工具 + 中间件 + checkpointer。

和改造前的关键差别只有一条：
    没有「先检索、再评分、再改写」的固定边，下一步做什么由模型的 tool_calls 决定。
路由（rag / graphrag / multimodal）不再是前置分类器的输出，而是「实际调了哪个工具」的副产物。
"""
from __future__ import annotations

import asyncio
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agentic.middleware import ContextBudget, FailureBudget, ToolGuard
from agentic.state import AgentContext, AgenticState, clear_run, new_run
from agentic.tools import RETRIEVAL_TOOLS, TOOL_ROUTE, TOOLS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "logs", "agent_state.db")

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(BASE_DIR, ".env"))

# 与前端/评估共用的展示信息。路由名保持不变，避免界面和既有报告全废。
ROUTE_META: Dict[str, Dict[str, str]] = {
    "rag_agent": {
        "name": "基础咨询智能体",
        "engine": "Faiss 向量检索",
        "desc": "中国内陆旅游的事实类问题：交通、住宿、门票、线路、攻略",
        "tone": "jade",
    },
    "graphrag_agent": {
        "name": "深度分析智能体",
        "engine": "GraphRAG 知识图谱",
        "desc": "跨地区比较、主题归纳、多景点关联等需要全局视野的问题",
        "tone": "indigo",
    },
    "multi_model_agent": {
        "name": "港澳台多模态智能体",
        "engine": "多模态检索",
        "desc": "中国香港、中国澳门、中国台湾地区的旅游咨询",
        "tone": "amber",
    },
}

SYSTEM_PROMPT = """你是中国旅游咨询助手，覆盖中国大陆（非港澳台）与中国香港、中国澳门、中国台湾。

## 你能查什么（必须先查再答）
- 中国大陆的交通、住宿、景点、美食、注意事项、旅行感悟 → `search_places`
- 需要某一条的完整原文（票价、时长、路线细节） → `get_place_detail`
- 跨城市比较、主题归纳、多景点关联（例如「从上海出发能去哪」「江南古镇有什么共同点」） → `graph_search`
- 中国香港、中国澳门、中国台湾，或问题涉及图片内容 → `search_multimodal`
- 用户要你排行程、或给出「几天 + 预算 + 目的地」 → 先 `check_constraints`，再输出方案
- 做个性化推荐前 → `get_user_preference`；用户说出长期偏好（带娃、忌口、预算档位）→ `remember_preference`

## 检索纪律
1. 没有调用检索工具，就不许出现任何具体事实、数字、票价、时长。闲聊和范围说明可以直接答。
2. 数字只能来自工具返回的文本。每个关键数字后面标注来源 id，例如「约 1.5 小时（p:209）」。
3. 工具返回 `code=NO_HIT` 或 `GRAPH_BUDGET` 时，**不要换关键词硬凑**，也不要用邻近城市的内容顶替。
   明确说「这一点知识库没有覆盖」，可补充一句「可以换个问法/换个目的地」。
4. 同一轮里同一种检索最多两次；图谱检索最多一次。查不到就停，不要空转。
5. 工具报错时读 `message` 原文再决定是否重试，不要重复完全相同的调用。

## 拒答（这是正确行为，不是失败）
- 与旅游无关（写代码、法律、投资、翻译、医疗等）：直接说明「我只回答旅游相关问题」，不展开。
- 境外目的地（冰岛、日本等）且知识库没有：明确说查不到，不要用国内经验类推。
- 港澳台表述统一用「中国香港」「中国澳门」「中国台湾」。

## 行程规划
1. 先看缺什么：天数、预算、同行人、出发地。缺关键信息就先问一句，不要替用户假设。
2. 目的地要落在检索结果里；知识库没有的地方，只能给通用建议并说明「没有本地资料」。
3. `check_constraints` 返回 ok=false 时，先处理 violations（压缩城市数、提高预算、提醒证件），
   再给方案。港澳台行程必须提醒通行证/签注。
4. 方案用 Markdown：按天分段，每天给 2~4 个点，附交通方式与预算区间。

## 输出
- 中文，简洁，先给结论再给依据。
- 不写「根据参考文档」这种空话；直接说事实，并在括号里标来源。
- 查不到就承认，不要编。编一个数字比说「不知道」严重得多。
"""


# ---------------------------------------------------------------- checkpointer


def hitl_enabled() -> bool:
    return os.getenv("AGENTIC_HITL", "0").strip() in {"1", "true", "yes"}


def _model():
    return init_chat_model(
        model="deepseek-chat",
        model_provider="deepseek",
        temperature=0,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    )


def build_agent(checkpointer=None, model=None):
    middleware = [ToolGuard(), ContextBudget(), FailureBudget()]
    if hitl_enabled():
        # 只对「写记忆」这种有副作用的动作要人工确认。
        # 检索是只读的，每次都打断会把 Agent 变成点确认的机器。
        middleware.append(
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "remember_preference": {
                        "allowed_decisions": ["approve", "edit", "reject"],
                    }
                },
                description_prefix="是否保存这条长期偏好",
            )
        )
    return create_agent(
        model=model or _model(),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        state_schema=AgenticState,
        context_schema=AgentContext,
        checkpointer=checkpointer,
        name="travel_agent",
    )


# 预览用图：只用于打印结构 / 画流程图，不参与真实运行。
# 真实运行必须走 get_agent() 的 AsyncSqliteSaver，否则「杀掉进程再恢复」无从验证。
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

compiled_agent = build_agent(InMemorySaver())

_AGENTS: Dict[int, Any] = {}
_SAVERS: Dict[int, Any] = {}
_CONNS: Dict[int, Any] = {}


async def get_agent():
    """按事件循环缓存 agent + AsyncSqliteSaver。

    SqliteSaver（同步版）在 async 图里会直接抛 NotImplementedError，
    所以异步路径必须用 AsyncSqliteSaver；连接按 loop 缓存，避免跨 loop 复用。
    """
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    loop_key = id(asyncio.get_running_loop())
    if loop_key not in _AGENTS:
        conn = await aiosqlite.connect(DB_PATH)
        saver = AsyncSqliteSaver(conn)
        _CONNS[loop_key] = conn
        _SAVERS[loop_key] = saver
        _AGENTS[loop_key] = build_agent(saver)
    return _AGENTS[loop_key]


async def shutdown() -> None:
    """关闭 SQLite 连接。

    aiosqlite 的工作线程不是 daemon，连接不关，解释器退出时会一直等它
    （表现为「报告都打印完了，进程却不结束」）。批处理/CLI 结束前必须调这个。
    """
    loop_key = id(asyncio.get_running_loop())
    conn = _CONNS.pop(loop_key, None)
    _AGENTS.pop(loop_key, None)
    _SAVERS.pop(loop_key, None)
    if conn is not None:
        try:
            await conn.close()
        except Exception:  # noqa: BLE001
            pass


async def reset_thread(thread_id: str) -> None:
    """清空一个 thread 的检查点。会话重置 / 评估用例隔离都靠它。"""
    if not thread_id:
        return
    await get_agent()  # 确保 saver 已建
    saver = _SAVERS.get(id(asyncio.get_running_loop()))
    if saver is None:
        return
    try:
        await saver.adelete_thread(thread_id)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- 执行


def _text_of(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


def _last_answer(messages: List[Any]) -> Optional[AIMessage]:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and _text_of(msg).strip() and not msg.tool_calls:
            return msg
    return None


# 同一轮可能先查文本再查图谱。展示「主要通道」要按能力深度取最高，而不是取第一个：
# 先 search_places 补细节、再 graph_search 做归纳，这条链路的主通道是图谱。
_ROUTE_PRIORITY = {"search_places": 1, "search_multimodal": 2, "graph_search": 3}


def _derive_route(tool_names: List[str]) -> Tuple[str, str]:
    """路由 = 本轮用到的最高优先级检索工具。没检索就归到基础通道并标注原因。"""
    used = [n for n in tool_names if n in RETRIEVAL_TOOLS]
    if not used:
        return "rag_agent", "no_retrieval_tool"
    best = max(used, key=lambda n: _ROUTE_PRIORITY.get(n, 0))
    return TOOL_ROUTE.get(best, "rag_agent"), f"tool:{best}"


REFUSAL_MARKERS = ("我不知道", "无法回答", "查不到", "没有覆盖", "不相关", "只回答旅游")


def _is_refusal(answer: str) -> bool:
    return any(m in (answer or "") for m in REFUSAL_MARKERS)


async def ask_stream(
    history: List[Any],
    emit,
    capture: Optional[Dict[str, Any]] = None,
    *,
    thread_id: Optional[str] = None,
    user_id: str = "anon",
    session_id: str = "default",
) -> Tuple[Optional[Any], str]:
    """跑一轮。两种模式：

    * 给了 thread_id：增量模式，只送本轮最后一条用户消息，历史由 checkpointer 负责。
      （否则同一批消息会被 add_messages 再追加一次，越聊越长。）
    * 没给 thread_id：无状态模式，送完整 history 到一个一次性 thread，兼容旧调用方与评估。
    """
    ctx = new_run()
    started = time.time()

    if thread_id:
        tid = thread_id
        last_human = next((m for m in reversed(history) if isinstance(m, HumanMessage)), None)
        payload = [last_human] if last_human is not None else []
    else:
        tid = f"oneshot:{uuid.uuid4().hex[:12]}"
        payload = list(history)

    if not payload:
        raise ValueError("history 里没有用户消息")

    config = {
        "configurable": {"thread_id": tid},
        "recursion_limit": 60,
    }
    run_context = AgentContext(user_id=user_id, session_id=session_id, thread_id=tid)

    agent = await get_agent()
    await emit({"type": "stage", "stage": "routing", "text": "正在判断这轮需要查什么…"})

    route = ""
    route_reason = ""
    tokens = {"input": 0, "output": 0, "total": 0}
    rounds = 0
    interrupted = False
    interrupt_value: Any = None

    try:
        async for chunk in agent.astream(
            {"messages": payload},
            config=config,
            context=run_context,
            stream_mode="updates",
        ):
            if not isinstance(chunk, dict):
                continue
            if "__interrupt__" in chunk:
                interrupted = True
                raw = chunk["__interrupt__"]
                first = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
                interrupt_value = getattr(first, "value", None) or first
                await emit({
                    "type": "interrupt",
                    "value": interrupt_value,
                    "thread_id": tid,
                })
                continue

            for node, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                msgs = update.get("messages") or []
                if not isinstance(msgs, list):
                    continue
                for msg in msgs:
                    if isinstance(msg, AIMessage):
                        usage = getattr(msg, "usage_metadata", None) or {}
                        tokens["input"] += int(usage.get("input_tokens") or 0)
                        tokens["output"] += int(usage.get("output_tokens") or 0)
                        tokens["total"] += int(usage.get("total_tokens") or 0)
                        calls = getattr(msg, "tool_calls", None) or []
                        if calls:
                            rounds += 1
                            names = [c.get("name", "") for c in calls]
                            await emit({
                                "type": "stage", "stage": "working",
                                "text": "调用工具：" + "、".join(n for n in names if n),
                            })
                            best_here = [n for n in names if n in RETRIEVAL_TOOLS]
                            if best_here:
                                cand = max(best_here, key=lambda n: _ROUTE_PRIORITY.get(n, 0))
                                cand_route = TOOL_ROUTE.get(cand, "rag_agent")
                                prev = route_reason.replace("tool:", "")
                                if not route or _ROUTE_PRIORITY.get(cand, 0) > _ROUTE_PRIORITY.get(prev, 0):
                                    route = cand_route
                                    route_reason = f"tool:{cand}"
                                    meta = ROUTE_META[route]
                                    await emit({"type": "routed", "route": route, "meta": meta})
                                    await emit({
                                        "type": "stage", "stage": "working",
                                        "route": route,
                                        "text": f"{meta['name']} 正在调用 {meta['engine']}…",
                                    })
    finally:
        pass

    state = await agent.aget_state(config)
    messages = list((state.values or {}).get("messages") or [])
    final = _last_answer(messages)

    if not route:
        route, route_reason = _derive_route(ctx.tool_names())
        meta = ROUTE_META.get(route, {})
        await emit({"type": "routed", "route": route, "meta": meta})

    answer = _text_of(final) if final else ""
    elapsed = round(time.time() - started, 1)

    print(
        f"[agent] thread={tid} route={route}({route_reason}) rounds={rounds} "
        f"tools={ctx.tool_names()} elapsed={elapsed:.1f}s tokens={tokens['total']}",
        flush=True,
    )

    if capture is not None:
        capture.update({
            "route": route,
            "route_reason": route_reason,
            "contexts": ctx.evidence,
            "elapsed": elapsed,
            "answer": answer,
            "tools": [t.brief() for t in ctx.tools],
            "rounds": rounds,
            "tokens": tokens,
            "trims": ctx.trims,
            "failures": ctx.failures,
            "degraded": bool((state.values or {}).get("degraded")),
            "refused": _is_refusal(answer),
            "thread_id": tid,
            "interrupted": interrupted,
            "interrupt": interrupt_value if interrupted else None,
            "notes": ctx.notes,
        })

    clear_run()
    return (final if not interrupted else None), route


async def ask(
    history: List[Any],
    capture: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Tuple[Optional[Any], str]:
    async def _noop(_evt):
        return None

    return await ask_stream(history, _noop, capture, **kwargs)


async def resume(
    thread_id: str,
    decisions: List[Dict[str, Any]],
    emit=None,
    capture: Optional[Dict[str, Any]] = None,
    *,
    user_id: str = "anon",
    session_id: str = "default",
) -> Tuple[Optional[Any], str]:
    """从 HITL 断点继续。decisions 形如 [{"type": "approve"} | {"type": "edit", "args": {...}} | {"type": "reject", "message": "..."}]。"""
    ctx = new_run()
    agent = await get_agent()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    run_context = AgentContext(user_id=user_id, session_id=session_id, thread_id=thread_id)
    route = ""
    route_reason = ""
    interrupted = False
    interrupt_value = None

    async def _emit(evt):
        if emit:
            await emit(evt)

    # HumanInTheLoopMiddleware 的 batched 模式要求 {"decisions": [...]}，
    # 直接传 list 会在 interrupt 恢复处抛 "list indices must be integers"
    async for chunk in agent.astream(
        Command(resume={"decisions": decisions}), config=config,
        context=run_context, stream_mode="updates",
    ):
        if not isinstance(chunk, dict):
            continue
        if "__interrupt__" in chunk:
            interrupted = True
            raw = chunk["__interrupt__"]
            first = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
            interrupt_value = getattr(first, "value", None) or first
            await _emit({"type": "interrupt", "value": interrupt_value, "thread_id": thread_id})
            continue
        for _node, update in chunk.items():
            if isinstance(update, dict):
                for msg in update.get("messages") or []:
                    if isinstance(msg, AIMessage) and not route:
                        for call in getattr(msg, "tool_calls", None) or []:
                            if call.get("name") in RETRIEVAL_TOOLS:
                                route = TOOL_ROUTE.get(call["name"], "rag_agent")
                                route_reason = f"tool:{call['name']}"
                                await _emit({"type": "routed", "route": route,
                                             "meta": ROUTE_META[route]})
                                break

    state = await agent.aget_state(config)
    messages = list((state.values or {}).get("messages") or [])
    final = _last_answer(messages)
    if not route:
        route, route_reason = _derive_route(ctx.tool_names())
    answer = _text_of(final) if final else ""
    if capture is not None:
        capture.update({
            "route": route, "route_reason": route_reason, "contexts": ctx.evidence,
            "answer": answer, "tools": [t.brief() for t in ctx.tools],
            "refused": _is_refusal(answer), "thread_id": thread_id,
            "interrupted": interrupted, "interrupt": interrupt_value if interrupted else None,
        })
    clear_run()
    return (final if not interrupted else None), route
