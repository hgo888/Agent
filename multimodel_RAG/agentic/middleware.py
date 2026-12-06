# -*- coding: utf-8 -*-
"""中间件：横切能力，主循环不动。

三个钩子各管一件事，边界要清楚：

* ``ToolGuard``      ``wrap_tool_call`` —— 守卫「这一次调用的参数」。策略不是工具的能力，
  所以校验放在这里；错误原文原样回灌，模型才有自我修正的原料。
* ``ContextBudget``  ``before_model``  —— 压上下文。只压缩、不删除，避免拆散
  tool_call 与 tool_result 的配对（拆散了 API 直接报错）。
* ``FailureBudget``  ``before_model``  —— 连续失败 3 次就降级，别再让模型空转烧钱。
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from agentic.state import current
from agentic.tools import MIN_SCORE

MAX_TOOL_CHARS = 4000          # 单条工具结果上限，超过就截断（graph_search 给的是长文）
FOLD_TOOL_CHARS = 200          # 折叠旧工具结果后的长度
FOLD_AI_CHARS = 800            # 折叠旧回答后的长度
KEEP_RECENT_TOOLS = 3          # 最近 3 条工具结果保持原样
CONTEXT_CHAR_BUDGET = 16000    # 约 10~12k token，超过就折叠
MAX_FAILURES = 3
# 这些 code 才算「失败」。NO_HIT 是正常的检索结果（知识库没覆盖），
# 把它算失败会让「问了三个查不到的地方」直接降级，反而答得更差。
HARD_ERRORS = {
    "GRAPH_ERROR", "RETRIEVAL_ERROR", "TIMEOUT", "TOOL_EXEC_ERROR",
    "EMPTY_QUERY", "BAD_ID", "BAD_KEY", "BAD_VALUE", "GRAPH_BUDGET",
}


def _text_of(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return str(content or "")


def _json_error(code: str, message: str, hint: str) -> str:
    """错误必须是结构化的：{code, message, hint}。

    换成一句「查询失败」是最常见的错误——模型拿不到原文就没法改写法，
    Agent 的自我修正能力直接归零。
    """
    return json.dumps({"code": code, "message": message, "hint": hint}, ensure_ascii=False)


class ToolGuard(AgentMiddleware):
    """参数校验 + 结果截断 + 错误规范化。"""

    # ------------------------------------------------------------ 参数策略
    def _normalize(self, name: str, args: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, str] | None]:
        a = dict(args or {})

        if name in {"search_places", "search_multimodal"}:
            q = str(a.get("query") or "").strip()
            if not q:
                return a, {"code": "EMPTY_QUERY", "message": "", "hint": "query 不能为空，先想清楚要查什么"}
            if len(q) > 120:
                q = q[:120]
            a["query"] = q
            if "top_k" in a:
                try:
                    k = int(a["top_k"])
                except (TypeError, ValueError):
                    k = 5
                a["top_k"] = max(1, min(8, k))
            if name == "search_places":
                a["city"] = str(a.get("city") or "").strip()[:20]

        elif name == "get_place_detail":
            pid = str(a.get("place_id") or "").strip()
            if not (pid.startswith("p:") or pid.startswith("m:")):
                return a, {
                    "code": "BAD_ID",
                    "message": pid,
                    "hint": "place_id 形如 p:1234 或 m:<uuid>，必须来自检索结果",
                }
            a["place_id"] = pid

        elif name == "graph_search":
            q = str(a.get("query") or "").strip()
            if not q:
                return a, {"code": "EMPTY_QUERY", "message": "", "hint": "query 不能为空"}
            if len(q) > 200:
                q = q[:200]
            a["query"] = q
            ctx = current()
            if ctx.graph_calls >= 1:
                return a, {
                    "code": "GRAPH_BUDGET",
                    "message": "本轮已经调用过图谱检索",
                    "hint": "基于已有结果回答；不够就改用 search_places，不要重复调图谱",
                }

        elif name == "remember_preference":
            if not str(a.get("key") or "").strip():
                return a, {"code": "BAD_KEY", "message": "", "hint": "key 必填"}

        return a, None

    # ------------------------------------------------------------ 执行
    async def awrap_tool_call(self, request, handler):
        return await self._run(request, handler, is_async=True)

    def wrap_tool_call(self, request, handler):
        import asyncio

        return asyncio.run(self._run(request, handler, is_async=False))

    async def _run(self, request, handler, is_async: bool):
        call = request.tool_call or {}
        name = call.get("name", "")
        args, err = self._normalize(name, call.get("args") or {})
        ctx = current()

        if err:
            ctx.add_tool(name, args, ok=False, code=err["code"], message=err["message"])
            return self._tool_message(call, err["code"], err["message"], err["hint"])

        new_call = dict(call)
        new_call["args"] = args
        # 用 override 而不是直接改 dict：记录下来的调用与实际执行保持一致
        req = request.override(tool_call=new_call)

        t0 = time.time()
        try:
            msg = handler(req) if not is_async else await handler(req)
        except Exception as exc:  # noqa: BLE001
            text = f"{type(exc).__name__}: {exc}"
            ctx.add_tool(name, args, ok=False, code="TOOL_EXEC_ERROR", message=text,
                         elapsed=time.time() - t0)
            # 保真：把异常原文交给模型，它才有机会改参数重试
            return self._tool_message(call, "TOOL_EXEC_ERROR", text[:400],
                                      "读 message 修正参数后重试；同样的错误别再犯")

        if name == "graph_search":
            ctx.graph_calls += 1

        text = _text_of(msg)
        if len(text) > MAX_TOOL_CHARS:
            text = text[:MAX_TOOL_CHARS] + "\n…（结果过长已截断）"

        code = ""
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                code = str(parsed.get("code") or "")
        except (json.JSONDecodeError, TypeError):
            pass

        ok = getattr(msg, "status", "success") != "error" and code not in HARD_ERRORS
        if ok:
            ctx.add_evidence(name, text, place_id=_first_place_id(text))
        ctx.add_tool(name, args, ok=ok, code=code, message=text[:200],
                     chars=len(text), elapsed=time.time() - t0)
        return self._replace_text(msg, text)

    @staticmethod
    def _tool_message(call: Dict[str, Any], code: str, message: str, hint: str) -> ToolMessage:
        return ToolMessage(
            content=_json_error(code, message, hint),
            name=call.get("name", ""),
            tool_call_id=call.get("id", ""),
            status="error",
        )

    @staticmethod
    def _replace_text(msg: Any, text: str) -> Any:
        if _text_of(msg) == text:
            return msg
        try:
            return msg.model_copy(update={"content": text})
        except Exception:  # noqa: BLE001
            return msg


def _first_place_id(text: str) -> str:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return ""
    for key in ("place_id",):
        if isinstance(data, dict) and data.get(key):
            return str(data[key])
    for hit in (data.get("hits") if isinstance(data, dict) else None) or []:
        if isinstance(hit, dict) and hit.get("place_id"):
            return str(hit["place_id"])
    return ""


class ContextBudget(AgentMiddleware):
    """上下文预算：先折叠旧的工具原文，再折叠旧回答。

    刻意不做「删消息」：一旦删掉 ToolMessage 而留下对应的 tool_call，
    OpenAI 兼容接口会直接 400。折叠（同 id 覆盖）是安全的。
    """

    def before_model(self, state, runtime):
        return self._fold(state)

    async def abefore_model(self, state, runtime):
        return self._fold(state)

    def _fold(self, state: Dict[str, Any]):
        msgs: List[Any] = list(state.get("messages") or [])
        if not msgs:
            return None
        total = sum(len(_text_of(m)) for m in msgs)
        if total <= CONTEXT_CHAR_BUDGET:
            return None

        replacements: List[Any] = []
        tool_seen = 0
        ai_seen = 0
        folded = 0
        for msg in reversed(msgs):
            text = _text_of(msg)
            if isinstance(msg, ToolMessage):
                tool_seen += 1
                if tool_seen > KEEP_RECENT_TOOLS and len(text) > FOLD_TOOL_CHARS:
                    replacements.append(msg.model_copy(
                        update={"content": text[:FOLD_TOOL_CHARS] + "…（已折叠）"}))
                    folded += 1
            elif isinstance(msg, AIMessage):
                ai_seen += 1
                if ai_seen > 2 and not getattr(msg, "tool_calls", None) and len(text) > FOLD_AI_CHARS:
                    replacements.append(msg.model_copy(
                        update={"content": text[:FOLD_AI_CHARS] + "…（已折叠）"}))
                    folded += 1

        if not replacements:
            return None
        current().trims += folded
        current().notes.append(f"context_budget: 折叠 {folded} 条（{total} 字）")
        # add_messages 按 id 覆盖，不会新增消息，也不会破坏 tool_call 配对
        return {"messages": replacements}


class FailureBudget(AgentMiddleware):
    """连续失败 3 次 → 降级。

    不做「抛异常中断」：用户要的是「查不到」这个答案，不是 500。
    也不静默重试：同样的错误重试三次只是多烧三倍钱。
    """

    def before_model(self, state, runtime):
        return self._degrade(state)

    async def abefore_model(self, state, runtime):
        return self._degrade(state)

    def _degrade(self, state: Dict[str, Any]):
        if state.get("degraded"):
            return None
        ctx = current()
        if ctx.failures < MAX_FAILURES:
            return None
        ctx.notes.append(f"degraded: 工具失败 {ctx.failures} 次")
        return {
            "degraded": True,
            "messages": [SystemMessage(content=(
                f"工具已经连续失败 {ctx.failures} 次（原因见最近的工具返回）。"
                "不要再调用任何工具。直接告诉用户：这次检索没有成功，"
                "说明失败的是哪一步、缺什么信息，并给出可操作的建议（换个问法、稍后重试、"
                "或这个问题知识库可能没有覆盖）。禁止编造事实。"
            ))],
        }
