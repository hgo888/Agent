# -*- coding: utf-8 -*-
"""六个工具。切分标准只有一条：

    一个工具 = 一次「模型可能需要独立决定」的动作。

所以没有「重试」「格式化」「连接管理」这类基础设施工具——那是中间件的事。
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from langchain.tools import ToolRuntime, tool
from pydantic import BaseModel, Field

from agentic import catalog
from agentic.state import AgentContext

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREF_PATH = os.path.join(BASE_DIR, "logs", "preferences.json")

# 相关性下限。实测：相关命中 0.58~0.76，无关命中 0.35~0.48，代码类 0.12。
# 原来管线里的 0.3 太低——「香港有什么好玩」会在主库里命中深圳（0.477），
# 让模型拿着一堆邻近城市的内容硬答。0.5 是「宁可拒答也不拿错料」的取舍。
MIN_SCORE = 0.50
SNIPPET_CHARS = 280
GRAPH_RESULT_CHARS = 4000


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _user_id(runtime: Optional[ToolRuntime]) -> str:
    ctx = getattr(runtime, "context", None) if runtime is not None else None
    return getattr(ctx, "user_id", None) or "anon"


# ---------------------------------------------------------------- 检索类


@tool
def search_places(query: str, city: str = "", top_k: int = 5) -> str:
    """按语义检索中国大陆（非港澳台）旅游知识库，返回摘要列表。

    什么时候用：问交通、住宿、景点、美食、注意事项等**事实型**问题，先用它。
    只返回 280 字以内的节选和 place_id；需要完整原文时再对某一条调用 get_place_detail。
    港澳台问题请改用 search_multimodal；跨城市比较/主题归纳请用 graph_search。
    """
    from agentic import stores

    q = (query or "").strip()
    if not q:
        return _dump({"hits": [], "code": "EMPTY_QUERY", "hint": "query 不能为空"})

    # 多取一些候选：同名目的地有多行，按目的地+字段去重后往往只剩一半
    k = max(top_k * 4, 12)
    try:
        pairs = stores.main_store().similarity_search_with_relevance_scores(
            q, k=k, score_threshold=MIN_SCORE
        )
    except Exception as exc:  # noqa: BLE001
        return _dump({
            "hits": [], "code": "RETRIEVAL_ERROR",
            "message": f"{type(exc).__name__}: {exc}"[:300],
            "hint": "检索服务异常，不要编造；告诉用户稍后再试",
        })

    hits: List[Dict[str, Any]] = []
    seen = set()
    city_key = (city or "").strip()
    for doc, score in pairs:
        item_id = int(doc.metadata.get("item_id", -1))
        rec = catalog.record(item_id) if item_id >= 0 else None
        if not rec:
            continue
        if city_key and city_key not in rec["destination"]:
            continue
        key = (rec["destination"], rec["field"])
        if key in seen:
            continue
        seen.add(key)
        text = rec["text"]
        hits.append({
            "place_id": f"p:{item_id}",
            "destination": rec["destination"],
            "field": rec["field"],
            "score": round(float(score), 3),
            "chars": len(text),
            "snippet": text[:SNIPPET_CHARS] + ("…" if len(text) > SNIPPET_CHARS else ""),
        })
        if len(hits) >= top_k:
            break

    if not hits:
        return _dump({
            "hits": [],
            "code": "NO_HIT",
            "threshold": MIN_SCORE,
            "hint": (
                "知识库没有达到相关性门槛的内容。不要编造，也不要拿相邻城市顶替；"
                "直接说明「这一点知识库没有覆盖」，并建议换个问法或换个目的地。"
            ),
        })
    return _dump({
        "hits": hits,
        "count": len(hits),
        "threshold": MIN_SCORE,
        "note": "snippet 是节选，完整原文用 get_place_detail(place_id)",
    })


@tool
def get_place_detail(place_id: str) -> str:
    """按 place_id 取一条知识库原文（完整字段），以及同目的地的其他字段目录。

    什么时候用：已用 search_places 找到候选，但摘要不足以回答（比如要具体票价、
    时长、路线细节）。一次只取一条，不要把所有命中都展开——那是浪费上下文。
    """
    from agentic import stores

    pid = (place_id or "").strip()
    if pid.startswith("p:"):
        raw = pid[2:]
        if not raw.isdigit():
            return _dump({"code": "BAD_ID", "message": pid, "hint": "文本文档 id 形如 p:1234"})
        item_id = int(raw)
        rec = catalog.record(item_id)
        if not rec:
            return _dump({"code": "NOT_FOUND", "message": pid, "hint": "id 越界，重新检索"})
        siblings = catalog.facts(rec["destination"])
        return _dump({
            "place_id": pid,
            "destination": rec["destination"],
            "field": rec["field"],
            "text": rec["text"],
            "siblings": {k: (v[:40] + "…" if len(v) > 40 else v) for k, v in siblings.items()},
        })

    if pid.startswith("m:"):
        doc_id = pid[2:]
        try:
            doc = stores.docstore_snapshot().get(doc_id)
        except Exception as exc:  # noqa: BLE001
            return _dump({"code": "RETRIEVAL_ERROR", "message": str(exc)[:200]})
        if not doc:
            return _dump({"code": "NOT_FOUND", "message": pid, "hint": "多模态文档不存在"})
        headers = " > ".join(str(v) for v in (doc.metadata or {}).values() if v)
        return _dump({"place_id": pid, "title": headers, "text": doc.page_content})

    return _dump({
        "code": "BAD_ID",
        "message": pid,
        "hint": "place_id 必须是 p:<数字>（文本）或 m:<uuid>（多模态）",
    })


@tool
def search_multimodal(query: str, top_k: int = 5) -> str:
    """检索中国香港、中国澳门、中国台湾的旅游知识库（图文转写后的 markdown）。

    什么时候用：问题涉及港澳台，或需要图片/图册里的信息。
    内陆问题不要用它，反过来也一样。
    """
    from agentic import stores

    q = (query or "").strip()
    if not q:
        return _dump({"hits": [], "code": "EMPTY_QUERY", "hint": "query 不能为空"})
    try:
        pairs = stores.multimodal_store().similarity_search_with_relevance_scores(
            q, k=max(top_k * 3, 9), score_threshold=MIN_SCORE
        )
    except Exception as exc:  # noqa: BLE001
        return _dump({
            "hits": [], "code": "RETRIEVAL_ERROR",
            "message": f"{type(exc).__name__}: {exc}"[:300],
            "hint": "检索异常，不要编造",
        })

    hits: List[Dict[str, Any]] = []
    for doc, score in pairs:
        text = (doc.page_content or "").strip()
        if not text:  # 纯图片块转写为空，留着只会浪费 token
            continue
        meta = doc.metadata or {}
        title = " > ".join(str(v) for v in meta.values() if v)
        hits.append({
            "place_id": f"m:{doc.id or ''}",
            "title": title[:60],
            "score": round(float(score), 3),
            "chars": len(text),
            "snippet": text[:SNIPPET_CHARS] + ("…" if len(text) > SNIPPET_CHARS else ""),
        })
        if len(hits) >= top_k:
            break

    if not hits:
        return _dump({
            "hits": [], "code": "NO_HIT", "threshold": MIN_SCORE,
            "hint": "港澳台知识库也没有覆盖到；明确说查不到，不要用内陆资料替代",
        })
    return _dump({"hits": hits, "count": len(hits), "note": "完整内容用 get_place_detail"})


@tool
async def graph_search(query: str) -> str:
    """用知识图谱做全局检索，回答「比较 / 归纳 / 跨城市关联 / 主题分析」类问题。

    什么时候用：问题不是查某个点的细节，而是要在多个地区、多个景点之间找关系
    或做总结（例如「从上海出发有哪些景点可以去」「江南古镇有什么共同特点」）。
    它比向量检索慢得多、贵得多，一次会话最多调用一次；已有结果就基于结果回答。
    """
    from agentic import stores

    q = (query or "").strip()
    if not q:
        return _dump({"code": "EMPTY_QUERY", "hint": "query 不能为空"})

    def _run() -> str:
        import graphrag.api as api

        cfg, tables = stores.graph_assets()
        resp, _ = asyncio.run(api.global_search(
            config=cfg,
            entities=tables["entities"],
            communities=tables["communities"],
            community_reports=tables["community_reports"],
            community_level=1,
            dynamic_community_selection=False,
            response_type="Multiple Paragraphs",
            query=q,
        ))
        return str(resp)

    try:
        text = await asyncio.wait_for(asyncio.to_thread(_run), timeout=180)
    except asyncio.TimeoutError:
        return _dump({"code": "TIMEOUT", "message": "图谱检索超过 180 秒", "hint": "改用 search_places 或直接说明查不到"})
    except Exception as exc:  # noqa: BLE001
        return _dump({
            "code": "GRAPH_ERROR",
            "message": f"{type(exc).__name__}: {exc}"[:300],
            "hint": "图谱检索失败，改用 search_places，不要编造",
        })

    text = text.strip()
    if not text:
        return _dump({"code": "NO_HIT", "hint": "图谱里没有可用社区报告，改用 search_places"})
    if len(text) > GRAPH_RESULT_CHARS:
        text = text[:GRAPH_RESULT_CHARS] + "\n…（社区报告已截断）"
    return "[GraphRAG 社区报告摘要，数字经模型二次转述，引用前请用 search_places 核对]\n" + text


# ---------------------------------------------------------------- 校验类


class PlanInput(BaseModel):
    """行程草案。字段都可缺省——缺什么就报什么，不替用户假设。"""

    destinations: List[str] = Field(default_factory=list, description="计划去的城市/景区，可多个")
    days: int = Field(default=0, description="总天数，未知填 0")
    budget_cny: float = Field(default=0, description="总预算（人民币），未知填 0")
    travelers: int = Field(default=1, description="出行人数")
    items: List[str] = Field(default_factory=list, description="计划内的具体景点/活动，可多个")
    region: str = Field(default="", description="内陆 / 香港 / 澳门 / 台湾，未知留空")


@tool
def check_constraints(plan: PlanInput) -> str:
    """对行程草案做硬校验：天数与目的地数量、预算下限、证件要求、语料覆盖。

    什么时候用：用户让你排行程、或给出了「几天 + 预算 + 去哪」的组合，
    在给出最终方案**之前**调用它。它不猜、不补全，只报违规项。
    返回 ok=false 时，先解决 violations，再输出行程；信息缺失就先问用户。
    """
    p = plan
    v: List[Dict[str, str]] = []

    dests = [d.strip() for d in (p.destinations or []) if d and d.strip()]
    days = int(p.days or 0)
    budget = float(p.budget_cny or 0)
    travelers = max(int(p.travelers or 1), 1)
    region = (p.region or "").strip()

    if days <= 0:
        v.append({"code": "DAYS_MISSING", "level": "info",
                  "message": "没有给出天数", "hint": "先问用户玩几天，再排行程"})
    elif days > 30:
        v.append({"code": "DAYS_TOO_LONG", "level": "violation",
                  "message": f"{days} 天超过单次行程上限 30 天", "hint": "拆成多次行程"})

    if not dests:
        v.append({"code": "DEST_MISSING", "level": "info",
                  "message": "没有给出目的地", "hint": "先确认目的地"})
    else:
        unknown = [d for d in dests if not catalog.in_catalog(d.replace("中国", ""))]
        hmt_unknown = [d for d in unknown if catalog.is_hmt(d)]
        inland_unknown = [d for d in unknown if d not in hmt_unknown]
        if hmt_unknown:
            v.append({"code": "HMT_SOURCE", "level": "info",
                      "message": "港澳台内容不在内陆主库，需用 search_multimodal 检索：" + "、".join(hmt_unknown),
                      "hint": "先用 search_multimodal 检索；查不到再明确说没有覆盖"})
        if inland_unknown:
            v.append({"code": "COVERAGE_GAP", "level": "warning",
                      "message": "知识库没有这些目的地：" + "、".join(inland_unknown),
                      "hint": "这部分只能给通用建议，并明确告知用户没有本地资料"})
        if days > 0 and len(dests) > days:
            v.append({"code": "TOO_MANY_CITIES", "level": "violation",
                      "message": f"{days} 天跑 {len(dests)} 个目的地，平均每天换一个地方",
                      "hint": "至少按「一个目的地一天」压缩，或延长天数"})

    if budget > 0 and days > 0:
        per_day = budget / travelers / days
        if per_day < 300:
            v.append({"code": "BUDGET_TIGHT", "level": "warning",
                      "message": f"人均每天约 ¥{per_day:.0f}，低于 ¥300 的下限",
                      "hint": "提示用户住宿与跨城交通会吃紧，建议提高预算或缩短行程"})
    elif budget <= 0 and days > 0:
        v.append({"code": "BUDGET_MISSING", "level": "info",
                  "message": "没有给出预算", "hint": "预算档位会影响住宿与交通建议，可以问一句"})

    hmt = region in {"香港", "澳门", "台湾"} or catalog.is_hmt(" ".join(dests))
    if hmt:
        v.append({"code": "DOC_REQUIRED", "level": "info",
                  "message": "前往中国香港/中国澳门需港澳通行证及签注，前往中国台湾需台湾通行证及入台证",
                  "hint": "行程里必须提醒证件与签注办理时间"})

    n_items = len([i for i in (p.items or []) if str(i).strip()])
    if days > 0 and n_items > days * 6:
        v.append({"code": "PACE_TOO_DENSE", "level": "warning",
                  "message": f"{days} 天安排 {n_items} 个活动，日均超过 6 个",
                  "hint": "压缩到每天 4~6 个，留出交通时间"})

    ok = not any(x["level"] == "violation" for x in v)
    return _dump({
        "ok": ok,
        "violations": v,
        "summary": f"{len(v)} 项，其中违规 {sum(1 for x in v if x['level'] == 'violation')} 项",
        "note": "violations 为空也要在答案里保留证件/预算的提醒，别默默省略",
    })


# ---------------------------------------------------------------- 记忆类


def _read_prefs() -> Dict[str, Dict[str, str]]:
    try:
        with open(PREF_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


@tool
def get_user_preference(runtime: ToolRuntime[AgentContext]) -> str:
    """读取当前用户已保存的旅行偏好（预算档位、同行人、忌口、节奏、出发城市）。

    什么时候用：做行程规划、推荐住宿或餐饮之前先读一次；没有记录就按通用建议来，
    不要凭空假设用户「带娃」「预算充足」。
    """
    uid = _user_id(runtime)
    prefs = _read_prefs().get(uid, {})
    if not prefs:
        return _dump({"user_id": uid, "preferences": {}, "note": "没有保存过偏好，按通用建议回答，不要假设"})
    return _dump({"user_id": uid, "preferences": prefs})


PREF_KEYS = {"budget_level", "companions", "dietary", "pace", "interests", "origin_city"}


@tool
def remember_preference(key: str, value: str, runtime: ToolRuntime[AgentContext]) -> str:
    """保存一条用户偏好，供以后会话使用。

    什么时候用：用户明确说出会长期有效的偏好时（「我带孩子」「我不吃辣」「我预算 3000 左右」）。
    一次性信息不要存（比如「这次去三天」）。写入前会请用户确认。
    """
    k = (key or "").strip()
    v = (value or "").strip()
    if k not in PREF_KEYS:
        return _dump({"ok": False, "code": "BAD_KEY", "message": k,
                      "hint": "key 只能是 " + "/".join(sorted(PREF_KEYS))})
    if not v or len(v) > 60:
        return _dump({"ok": False, "code": "BAD_VALUE", "message": v[:60],
                      "hint": "value 需为 1~60 字"})

    uid = _user_id(runtime)
    data = _read_prefs()
    data.setdefault(uid, {})[k] = v
    os.makedirs(os.path.dirname(PREF_PATH), exist_ok=True)
    tmp = PREF_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, PREF_PATH)  # 原子替换，避免并发写坏文件
    return _dump({"ok": True, "user_id": uid, "saved": {k: v}})


TOOLS = [
    search_places,
    get_place_detail,
    graph_search,
    search_multimodal,
    check_constraints,
    get_user_preference,
    remember_preference,
]

# 工具 -> 展示用通道。路由不再是「前置于流程的分类器」，而是「模型实际调了什么的副产物」。
TOOL_ROUTE: Dict[str, str] = {
    "search_places": "rag_agent",
    "get_place_detail": "rag_agent",
    "check_constraints": "rag_agent",
    "get_user_preference": "rag_agent",
    "remember_preference": "rag_agent",
    "graph_search": "graphrag_agent",
    "search_multimodal": "multi_model_agent",
}

RETRIEVAL_TOOLS = {"search_places", "graph_search", "search_multimodal"}
