# -*- coding: utf-8 -*-
"""Agentic 改造的自检：不需要 API Key、不花钱、秒级。

跑法：
    .venv312\\Scripts\\python.exe scripts/agentic_selfcheck.py

覆盖的是「改完最容易悄悄坏掉」的那些点：
工具契约、参数守卫、上下文折叠、失败降级、checkpointer 隔离、HITL 断点。
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

RESULTS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))


def test_tools_and_catalog() -> None:
    from agentic import catalog
    from agentic.tools import TOOLS

    names = {t.name for t in TOOLS}
    check("工具数量为 7", len(TOOLS) == 7, ",".join(sorted(names)))
    check("工具名齐全", names == {
        "search_places", "get_place_detail", "graph_search",
        "search_multimodal", "check_constraints", "get_user_preference",
        "remember_preference",
    }, ",".join(sorted(names)))

    rec = catalog.record(209) or {}
    check("item_id 反解正确", rec.get("destination") == "云南大理双廊镇" and rec.get("field") == "交通安排",
          f"{rec.get('destination')}/{rec.get('field')}")
    check("item_id 越界返回空", catalog.record(999999) is None)
    check("目的地识别（双廊）", "双廊" in catalog.detect_destination("从大理坐大巴到双廊需要多久？"))
    check("无关问题不误识别", catalog.detect_destination("冰岛看极光几月份最合适？") == "")


def test_constraints() -> None:
    import json

    from agentic.tools import check_constraints

    def run(plan):
        return json.loads(check_constraints.invoke({"plan": plan}))

    r = run({"destinations": ["云南大理双廊", "云南丽江古城", "广西桂林阳朔县"], "days": 2})
    check("3 个目的地 2 天 → 违规", any(v["code"] == "TOO_MANY_CITIES" and v["level"] == "violation"
                                    for v in r["violations"]) and r["ok"] is False)

    r = run({"destinations": ["中国香港"], "days": 3, "budget_cny": 9000, "travelers": 2})
    codes = {v["code"] for v in r["violations"]}
    check("港澳台 → 证件提醒", "DOC_REQUIRED" in codes, ",".join(sorted(codes)))
    check("港澳台不当成内陆缺口", "HMT_SOURCE" in codes and "COVERAGE_GAP" not in codes, ",".join(sorted(codes)))

    r = run({"destinations": ["云南大理双廊"], "days": 0})
    check("缺天数 → 只提示不判失败", r["ok"] and any(v["code"] == "DAYS_MISSING" for v in r["violations"]))

    r = run({"destinations": ["冰岛"], "days": 3, "budget_cny": 3000})
    check("境外目的地 → COVERAGE_GAP", any(v["code"] == "COVERAGE_GAP" for v in r["violations"]))


def test_guard() -> None:
    from agentic.state import new_run
    from agentic.middleware import ToolGuard

    g = ToolGuard()
    _, err = g._normalize("get_place_detail", {"place_id": "123"})
    check("非法 place_id 被挡", err is not None and err["code"] == "BAD_ID", str(err))

    args, err = g._normalize("search_places", {"query": "大理", "top_k": 99})
    check("top_k 被夹到 8", err is None and args["top_k"] == 8, str(args))

    args, err = g._normalize("search_places", {"query": "  "})
    check("空 query 被挡", err is not None and err["code"] == "EMPTY_QUERY")

    ctx = new_run()
    ctx.graph_calls = 1
    _, err = g._normalize("graph_search", {"query": "上海出发"})
    check("图谱检索限一次", err is not None and err["code"] == "GRAPH_BUDGET", str(err))


def test_context_budget() -> None:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from agentic.middleware import CONTEXT_CHAR_BUDGET, ContextBudget

    msgs = [HumanMessage(content="问题" * 10, id="h1")]
    for i in range(8):
        msgs.append(AIMessage(
            content="",
            tool_calls=[{"name": "search_places", "args": {}, "id": f"c{i}"}],
            id=f"a{i}",
        ))
        msgs.append(ToolMessage(content="资料" * 1500, tool_call_id=f"c{i}",
                                name="search_places", id=f"t{i}"))
    total = sum(len(m.content or "") for m in msgs)
    out = ContextBudget()._fold({"messages": msgs})
    replacements = (out or {}).get("messages") or []
    ids_before = {m.id for m in msgs}
    check("超预算触发折叠", total > CONTEXT_CHAR_BUDGET and len(replacements) > 0,
          f"{total} 字 → 折叠 {len(replacements)} 条")
    check("折叠只覆盖不新增", all(r.id in ids_before for r in replacements))
    check("最近工具结果保持原样",
          all(len(str(r.content)) > 200 for r in replacements if r.id in {"t7", "t6"}) if replacements else True)

    small = [HumanMessage(content="短问题", id="s1"), AIMessage(content="短回答", id="s2")]
    check("未超预算不动手", ContextBudget()._fold({"messages": small}) is None)


def test_failure_budget() -> None:
    from agentic.middleware import FailureBudget
    from agentic.state import new_run

    fb = FailureBudget()
    ctx = new_run()
    ctx.add_tool("search_places", {}, ok=False, code="TOOL_EXEC_ERROR")
    ctx.add_tool("search_places", {}, ok=False, code="TOOL_EXEC_ERROR")
    check("失败 2 次不降级", fb._degrade({}) is None)

    ctx.add_tool("search_places", {}, ok=False, code="TOOL_EXEC_ERROR")
    out = fb._degrade({}) or {}
    check("失败 3 次降级", out.get("degraded") is True and out.get("messages"))

    out2 = fb._degrade({"degraded": True})
    check("不重复降级", out2 is None)


def test_route_mapping() -> None:
    from agentic.agent import _derive_route

    check("图谱工具 → 深度分析通道",
          _derive_route(["graph_search"])[0] == "graphrag_agent")
    check("多模态工具 → 港澳台通道",
          _derive_route(["search_multimodal"])[0] == "multi_model_agent")
    check("未检索 → 基础通道并标注原因",
          _derive_route([]) == ("rag_agent", "no_retrieval_tool"))


def _fake_model(messages):
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    class FakeToolModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    return FakeToolModel(messages=iter(messages))


async def test_checkpointer() -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from agentic.agent import build_agent
    from agentic.state import clear_run

    clear_run()  # 防止上一个用例留下的 RunContext（比如 3 次失败）影响这里
    agent = build_agent(InMemorySaver(), model=_fake_model([AIMessage(content=f"答{i}") for i in range(6)]))
    cfg_a = {"configurable": {"thread_id": "self:A"}}
    cfg_b = {"configurable": {"thread_id": "self:B"}}

    await agent.ainvoke({"messages": [HumanMessage(content="A 的问题")]}, config=cfg_a)
    await agent.ainvoke({"messages": [HumanMessage(content="B 的问题")]}, config=cfg_b)
    a1 = await agent.aget_state(cfg_a)
    b1 = await agent.aget_state(cfg_b)
    check("两个 thread 各自独立",
          len(a1.values["messages"]) == 2 and len(b1.values["messages"]) == 2,
          f"A={len(a1.values['messages'])} B={len(b1.values['messages'])}")

    await agent.ainvoke({"messages": [HumanMessage(content="A 的追问")]}, config=cfg_a)
    a2 = await agent.aget_state(cfg_a)
    b2 = await agent.aget_state(cfg_b)
    check("同 thread 增量续聊", len(a2.values["messages"]) == 4,
          f"A={len(a2.values['messages'])}")
    check("B 没有被 A 污染", len(b2.values["messages"]) == 2,
          f"B={len(b2.values['messages'])}")


async def test_hitl() -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from agentic.agent import build_agent
    from agentic.state import clear_run

    clear_run()
    os.environ["AGENTIC_HITL"] = "1"
    try:
        call = AIMessage(
            content="",
            tool_calls=[{
                "name": "remember_preference",
                "args": {"key": "dietary", "value": "不吃辣"},
                "id": "c1",
            }],
        )
        agent = build_agent(InMemorySaver(), model=_fake_model([call, AIMessage(content="已记下")]))
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content="我不吃辣，记一下")]},
            config={"configurable": {"thread_id": "self:hitl"}},
        )
        interrupted = "__interrupt__" in result
        check("写记忆触发 HITL 断点", interrupted,
              str(result.get("__interrupt__"))[:120] if interrupted else "未触发")
    finally:
        os.environ.pop("AGENTIC_HITL", None)


async def test_reset_thread() -> None:
    from agentic.agent import get_agent, reset_thread

    await get_agent()
    try:
        await reset_thread("selfcheck:does-not-exist")
        check("reset_thread 可调用", True)
    except Exception as exc:  # noqa: BLE001
        check("reset_thread 可调用", False, f"{type(exc).__name__}: {exc}")

    db = BASE_DIR / "logs" / "agent_state.db"
    check("检查点数据库已创建", db.exists(), str(db))


def test_prompt_rules() -> None:
    from agentic.agent import SYSTEM_PROMPT

    check("提示词含工具纪律", "没有调用检索工具" in SYSTEM_PROMPT)
    check("提示词含拒答政策", "查不到" in SYSTEM_PROMPT and "不要编" in SYSTEM_PROMPT)
    check("提示词含来源标注", "p:" in SYSTEM_PROMPT)
    check("提示词含港澳台表述", "中国香港" in SYSTEM_PROMPT and "中国台湾" in SYSTEM_PROMPT)


def main() -> int:
    test_tools_and_catalog()
    test_constraints()
    test_guard()
    test_context_budget()
    test_failure_budget()
    test_route_mapping()
    test_prompt_rules()
    asyncio.run(test_checkpointer())
    asyncio.run(test_hitl())
    asyncio.run(test_reset_thread())

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    for name, ok, detail in RESULTS:
        print(f"{'[PASS]' if ok else '[FAIL]'} {name}" + (f"  ({detail})" if detail else ""))
    print(f"\n{passed}/{len(RESULTS)} 通过")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
