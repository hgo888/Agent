# -*- coding: utf-8 -*-
"""trace 落盘与行为信号。

对应《Agent 闭环实战笔记》2.3 / 5.5：
- 没有 trace，出问题只能让人「再问一次」——那是 L0。
- 线上真正的燃料是**用户的下一个动作**（同意图追问、点踩），不是 LLM judge。

存储刻意用 jsonl 而不是 Langfuse/OTel：当前量级下 jsonl 完全够，
而 gen_ai 语义约定还在 Development、字段名随版本变，早接就是给自己挖坑。

文件：
    logs/traces.jsonl     每次问答一行
    logs/feedback.jsonl   每次 👍/👎 一行
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = BASE_DIR / "logs"
TRACE_PATH = LOG_DIR / "traces.jsonl"
FEEDBACK_PATH = LOG_DIR / "feedback.jsonl"

_LOCK = threading.Lock()
MAX_CONTEXT_CHARS = 6000
MAX_ANSWER_CHARS = 8000

REFUSAL_MARKERS = ("无法回答", "我不知道", "没有相关", "无相关信息", "不在我的", "抱歉，我")


# ---------------------------------------------------------------- 基础
def new_request_id() -> str:
    return "req-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def _append(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def _read_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[-limit:] if limit else rows


def kb_version(root: Path = BASE_DIR) -> str:
    """知识库指纹：索引文件的尺寸 + 修改时间。语料或索引一变，指纹就变。"""
    out = root / "GraphRAG" / "tourist_graphrag" / "output"
    h = hashlib.sha1()
    seen = 0
    for name in ("entities", "relationships", "community_reports", "text_units"):
        p = out / f"{name}.parquet"
        if p.exists():
            st = p.stat()
            h.update(f"{name}:{st.st_size}:{int(st.st_mtime)}".encode())
            seen += 1
    return "kb-" + h.hexdigest()[:8] if seen else "kb-unknown"


# ---------------------------------------------------------------- 写
def write_trace(
    *,
    request_id: str,
    session_id: str,
    question: str,
    answer: str,
    route: str,
    elapsed: float,
    contexts: Optional[List[Dict[str, Any]]] = None,
    grounding: Optional[Dict[str, Any]] = None,
    source: str = "web",
    tokens: Optional[Dict[str, Any]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    route_reason: str = "",
) -> Dict[str, Any]:
    """落一行 trace。上下文与答案做长度截断，避免日志无限膨胀。"""
    record = {
        "request_id": request_id,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "session_id": session_id,
        "source": source,
        "question": question,
        "route": route,
        "route_reason": route_reason,
        "elapsed": round(float(elapsed), 2),
        "tokens": tokens or {},
        "tools": [
            {
                "seq": t.get("seq"),
                "tool": t.get("tool", ""),
                "ok": bool(t.get("ok", True)),
                "code": t.get("code", ""),
                "chars": t.get("chars", 0),
                "elapsed": t.get("elapsed", 0),
            }
            for t in (tools or [])
        ],
        "answer": (answer or "")[:MAX_ANSWER_CHARS],
        "answer_chars": len(answer or ""),
        "contexts": [
            {
                "tool": c.get("tool", ""),
                "chars": len(c.get("text") or ""),
                "text": (c.get("text") or "")[:MAX_CONTEXT_CHARS],
            }
            for c in (contexts or [])
        ],
        "grounding": grounding or {},
        "kb_version": kb_version(),
    }
    _append(TRACE_PATH, record)
    return record


def write_feedback(
    *,
    request_id: str,
    session_id: str,
    value: int,
    reason: str = "",
    question: str = "",
) -> Dict[str, Any]:
    record = {
        "request_id": request_id,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "session_id": session_id,
        "value": 1 if value > 0 else -1,
        "reason": reason[:200],
        "question": question[:300],
    }
    _append(FEEDBACK_PATH, record)
    return record


# ---------------------------------------------------------------- 读
def load_traces(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    return _read_jsonl(TRACE_PATH, limit)


def load_feedback(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    return _read_jsonl(FEEDBACK_PATH, limit)


# ---------------------------------------------------------------- 行为信号
def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a or "", b or "").ratio()


def behavior_report(
    traces: Optional[List[Dict[str, Any]]] = None,
    feedback: Optional[List[Dict[str, Any]]] = None,
    repeat_threshold: float = 0.6,
) -> Dict[str, Any]:
    """从 trace 与反馈里算四个零成本、客观的行为信号。

    1. 同意图追问率：同一 session 相邻两问高度相似 → 上一次没答到点上
    2. 点踩率：👎 / 全部反馈
    3. 拒答率：「我不知道」类回答占比（拒答本身不是问题，只是要盯着）
    4. 接地失败率：trace 里 grounding.ok = false 的比例
    """
    traces = traces if traces is not None else load_traces()
    feedback = feedback if feedback is not None else load_feedback()

    by_route: Dict[str, int] = {}
    for t in traces:
        r = t.get("route") or "-"
        by_route[r] = by_route.get(r, 0) + 1

    refusals = sum(
        1 for t in traces if any(m in (t.get("answer") or "") for m in REFUSAL_MARKERS)
    )
    ground_total = ground_bad = 0
    for t in traces:
        g = t.get("grounding") or {}
        if g.get("total"):
            ground_total += 1
            if not g.get("ok", True):
                ground_bad += 1

    sessions: Dict[str, List[Dict[str, Any]]] = {}
    for t in traces:
        sessions.setdefault(t.get("session_id") or "default", []).append(t)

    pairs = repeats = 0
    repeat_samples: List[Dict[str, str]] = []
    for rows in sessions.values():
        rows.sort(key=lambda r: r.get("ts") or "")
        for prev, cur in zip(rows, rows[1:]):
            pairs += 1
            if _similar(prev.get("question", ""), cur.get("question", "")) >= repeat_threshold:
                repeats += 1
                if len(repeat_samples) < 10:
                    repeat_samples.append(
                        {"prev": prev.get("question", ""), "cur": cur.get("question", "")}
                    )

    up = sum(1 for f in feedback if f.get("value", 0) > 0)
    down = sum(1 for f in feedback if f.get("value", 0) < 0)
    reasons: Dict[str, int] = {}
    for f in feedback:
        if f.get("value", 0) < 0 and f.get("reason"):
            reasons[f["reason"]] = reasons.get(f["reason"], 0) + 1

    def rate(a: int, b: int) -> float:
        return round(a / b, 3) if b else 0.0

    return {
        "traces": len(traces),
        "by_route": by_route,
        "repeat_pairs": pairs,
        "repeat_count": repeats,
        "repeat_rate": rate(repeats, pairs),
        "refusal_count": refusals,
        "refusal_rate": rate(refusals, len(traces)),
        "grounding_checked": ground_total,
        "grounding_failed": ground_bad,
        "grounding_fail_rate": rate(ground_bad, ground_total),
        "thumbs_up": up,
        "thumbs_down": down,
        "down_rate": rate(down, up + down),
        "down_reasons": reasons,
        "repeat_samples": repeat_samples,
    }


def format_behavior(rep: Dict[str, Any]) -> str:
    lines = [
        f"trace 条数        {rep['traces']}",
        f"路由分布          {json.dumps(rep['by_route'], ensure_ascii=False)}",
        f"同意图追问率      {rep['repeat_count']}/{rep['repeat_pairs']} = {rep['repeat_rate']:.0%}",
        f"拒答率            {rep['refusal_count']}/{rep['traces']} = {rep['refusal_rate']:.0%}",
        f"接地失败率        {rep['grounding_failed']}/{rep['grounding_checked']} = {rep['grounding_fail_rate']:.0%}",
        f"点踩              {rep['thumbs_down']} 差评 / {rep['thumbs_up'] + rep['thumbs_down']} 反馈",
    ]
    if rep["down_reasons"]:
        lines.append(f"差评理由          {json.dumps(rep['down_reasons'], ensure_ascii=False)}")
    if rep["repeat_samples"]:
        lines.append("追问样本：")
        for s in rep["repeat_samples"]:
            lines.append(f"  - {s['prev']}  →  {s['cur']}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    print(format_behavior(behavior_report()))
