# -*- coding: utf-8 -*-
"""系统核心：中心化路由 + 三个智能体的 LangGraph 编排。

CLI 入口（System_Agent.py）与 Web 后端（server.py）共用本模块，
避免两份路由逻辑各自漂移。

对外接口：
    compiled_workflow          编译好的 LangGraph 工作流
    ask_stream(history, emit)  流式执行一轮问答，逐节点回调事件
    ask(history)               非流式执行，返回 (最终回复, 路由名)
    ROUTE_META                 路由元信息（中文名、检索引擎）
"""
import os
import sys
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

# 必须在导入任何 agent 之前设置：三个 agent 模块在 import 阶段都会绘图，
# 默认 TkAgg 后端会弹出窗口并一直阻塞，表现为启动卡死
import matplotlib

matplotlib.use("Agg")

from typing import Any, Dict, Literal

from typing_extensions import Annotated, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph, add_messages
from pydantic import BaseModel, Field

# 三个智能体（import 顺序靠后，避免上面 matplotlib 设置晚于它们）
from Naive_RAG.rag_agent import rag_agent
from GraphRAG.graphrag_agent import graphrag_agent
from vlm.multi_model_agent import multi_model_agent


# 路由的展示信息，前后端共用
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
        "desc": "香港、澳门、台湾地区的旅游咨询",
        "tone": "amber",
    },
}


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    next_node: Literal["rag_agent", "graphrag_agent", "multi_model_agent", "__end__"]
    generate_times: int
    route: str


model = init_chat_model(model="deepseek-chat", model_provider="deepseek", temperature=0)

# 分诊智能体 prompt（与课程原始实现保持一致）
ywfl_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个智能路由助手，负责判断用户问题应该由哪个咨询专家处理，并返回专家名称。如果当前用户的问题与各专家智能体的工作领域不想关，请自己回答
可供选择的智能体：
1. rag_agent：中国内陆(非港澳台地区)旅游基础问题咨询专家
2. graphrag_agent：中国内陆(非港澳台地区)旅游高级问题咨询专家
3. multi_model_agent：港澳台旅游问题咨询专家

说明：
- 当用户希望了解中国内陆(非港澳台地区)各省市景点做有关旅行规划、景点介绍、出发准备、交通线路、相关攻略与书籍、天气情况、宗教文化、住宿、购物、餐饮、当地方言等基础性内容咨询时，请返回:rag_agent
- 当用户希望对中国内陆(非港澳台地区)各省市景点旅游做比较分析、总结概括、关联多个景点、做主题分析、处理概念关联等内容的咨询时，请返回:graphrag_agent
- 当用户希望对香港、澳门、台湾做旅游咨询时，请返回: multi_model_agent
注意:你只需要返回专家名称(rag_agent,graphrag_agent,multi_model_agent),请勿做额外解释说明。

举例1:
输入:历史问题:香港有什么好玩的?\n本轮问题:北京有哪些好玩的景点？
输出:rag_agent
举例2:
输入:历史问题:南昌和浙江比\n本轮问题:饮食文化有什么不同？
输出:graphrag_agent
举例3:历史问题:\n本轮问题:北京出发有哪些景点可以去?
输出:graphrag_agent
举例3:
输入:历史问题:山东什么好玩的?\n本轮问题:香港地区有什么美食推荐
输出:multi_model_agent
举例4:广西的特产有哪些?\n本轮问题:台北有什么好玩的地方?
输出:multi_model_agent

------------------
当前任务:
"""),
    ("human", "输入:{question}"),
])


class rag_method_selection(BaseModel):
    rag_method: str = Field(
        description="rag method:'rag_agent','graphrag_agent','multi_model_agent'"
    )


async def check_rag_method(state: State) -> Dict[str, Any]:
    """路由节点：根据历史与本轮问题决定走哪个专家。"""
    question_list = []
    for message in state["messages"]:
        if isinstance(message, HumanMessage):
            question_list.append(message.content)

    if not question_list:
        return {
            "next_node": "rag_agent",
            "generate_times": state.get("generate_times", 0),
            "route": "rag_agent",
        }

    current_query = question_list[-1]
    history_question_str = "".join(str(q) for q in question_list[-2:-1])
    prompt = ywfl_prompt.format(
        question=f"{history_question_str}+\n本轮问题:{current_query}"
    )
    res = await model.with_structured_output(rag_method_selection).ainvoke(
        [{"role": "user", "content": prompt}]
    )

    raw = (res.rag_method or "").strip() if res else ""
    # 严格按名字匹配，避免 "graphrag_agent" 被 "rag_agent" 抢先命中
    if "graphrag_agent" in raw:
        route = "graphrag_agent"
    elif "multi_model_agent" in raw:
        route = "multi_model_agent"
    elif "rag_agent" in raw:
        route = "rag_agent"
    else:
        route = "rag_agent"

    print(f"[router] {current_query!r} -> {route} (raw={raw!r})", flush=True)
    return {
        "next_node": route,
        "generate_times": state.get("generate_times", 0),
        "route": route,
    }


def create_workflow():
    workflow = StateGraph(State)
    workflow.add_node("rag_agent", rag_agent)
    workflow.add_node("graphrag_agent", graphrag_agent)
    workflow.add_node("multi_model_agent", multi_model_agent)
    workflow.add_node("rag_router", check_rag_method)
    workflow.set_entry_point("rag_router")
    workflow.add_conditional_edges(
        "rag_router",
        lambda x: x["next_node"],
        {
            "rag_agent": "rag_agent",
            "graphrag_agent": "graphrag_agent",
            "multi_model_agent": "multi_model_agent",
        },
    )
    workflow.add_edge("rag_agent", END)
    workflow.add_edge("graphrag_agent", END)
    workflow.add_edge("multi_model_agent", END)
    return workflow.compile()


compiled_workflow = create_workflow()


def _merge_messages(left: list[AnyMessage], right: Any) -> list[AnyMessage]:
    """按 add_messages 语义合并增量，异常时退化为直接追加。"""
    if not right:
        return left
    try:
        return add_messages(left, right)
    except Exception:  # noqa: BLE001
        return left + list(right if isinstance(right, list) else [right])


def _last_ai_message(messages: list[AnyMessage]) -> AnyMessage | None:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and (msg.content or msg.tool_calls is None):
            return msg
    return None


def _msg_text(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def extract_contexts(messages: list[AnyMessage], history: list[AnyMessage]) -> list[dict]:
    """取出本轮真正被喂给模型的检索结果（ToolMessage）。

    历史消息里不会留 ToolMessage，所以按对象身份过滤即可只拿到本轮的检索。
    这是 L1 接地校验的输入——「模型看到的原文」而不是「我们以为它看到的」。
    """
    seen_ids = {id(m) for m in history}
    out: list[dict] = []
    seen_text: set[str] = set()
    for msg in messages:
        if not isinstance(msg, ToolMessage) or id(msg) in seen_ids:
            continue
        text = _msg_text(msg)
        if not text or text in seen_text:
            continue
        seen_text.add(text)
        out.append({"tool": getattr(msg, "name", "") or "retriever", "text": text})
    return out
    return None


async def ask_stream(
    history: list[AnyMessage], emit, capture: dict | None = None
) -> tuple[AnyMessage | None, str]:
    """流式执行一轮问答，逐节点回调事件。

    emit 是 async 回调，收到的事件类型：
        {"type": "stage",  "stage": "routing", "text": "..."}
        {"type": "routed", "route": "...", "meta": {...}}
        {"type": "stage",  "stage": "working", "route": "...", "text": "..."}

    capture 若传入，会被填上本轮的路由、检索上下文、耗时与答案，
    供 trace 落盘与 L1 接地校验使用。

    返回 (最终 AIMessage, 路由名)
    """
    await emit({"type": "stage", "stage": "routing", "text": "正在判断该由哪位专家接手…"})

    initial: Dict[str, Any] = {
        "messages": list(history),
        "next_node": "",
        "generate_times": 0,
        "route": "",
    }

    merged: list[AnyMessage] = list(history)
    route = ""
    started = time.time()

    async for update in compiled_workflow.astream(initial, stream_mode="updates"):
        if not isinstance(update, dict):
            continue
        for node, out in update.items():
            if not isinstance(out, dict):
                continue
            if out.get("route"):
                route = out["route"]
                meta = ROUTE_META.get(route, {})
                await emit({"type": "routed", "route": route, "meta": meta})
                await emit({
                    "type": "stage",
                    "stage": "working",
                    "route": route,
                    "text": f"{meta.get('name', route)} 正在调用 {meta.get('engine', '')}…",
                })
            if out.get("messages"):
                merged = _merge_messages(merged, out["messages"])

    final = _last_ai_message(merged)
    elapsed = round(time.time() - started, 1)
    print(
        f"[ask] route={route or '-'} elapsed={elapsed:.1f}s "
        f"answer_len={len(str(final.content)) if final else 0}",
        flush=True,
    )
    if capture is not None:
        capture.update(
            {
                "route": route,
                "contexts": extract_contexts(merged, history),
                "elapsed": elapsed,
                "answer": _msg_text(final) if final else "",
            }
        )
    return final, route


async def ask(history: list[AnyMessage], capture: dict | None = None) -> tuple[AnyMessage | None, str]:
    """非流式执行，内部复用同一套编排。"""

    async def _noop(_evt):
        return None

    return await ask_stream(history, _noop, capture)
