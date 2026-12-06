# -*- coding: utf-8 -*-
"""golden set 跑批：路由 + L0 规则 + L1 接地，出一份能看的报告。

对应《Agent 闭环实战笔记》2.2 的「中环」：改动前跑一遍，把「我觉得变好了」
换成「回归集告诉我变好了」。

用法：
    python -m evalkit.run_eval --build          # 首次：跑题并冻结上下文快照（会花钱）
    python -m evalkit.run_eval                  # 跑一遍评估，写 eval_report.md
    python -m evalkit.run_eval --only g-01      # 只跑指定用例
    python -m evalkit.run_eval --offline        # 不花钱：用已存 trace 复核接地
    python -m evalkit.run_eval --behavior       # 行为信号报告

判定层（本次实现 L0 / L1，L2 语义 judge 未纳入）：
    L0 规则   必含（expect_any 任一命中）+ 禁含（forbid 全不命中）
    L1 接地   答案里的数字断言逐条回查上下文与原文
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evalkit import grounding
from evalkit import trace as trace_store

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
GOLDEN_PATH = DATASET_DIR / "golden.jsonl"
CONTEXT_DIR = DATASET_DIR / "contexts"
REPORT_PATH = BASE_DIR / "eval_report.md"
# 冻结上下文时用来切分多个 chunk 的分隔符，读写两侧必须一致
CTX_SEP = "\n\n===== 检索结果分隔 =====\n\n"


def load_contexts(case_id: str) -> List[str]:
    """从 contexts/<id>.txt 还原本轮「模型实际看到的 chunk」。

    last_run.json 为了体积不存正文，上下文单独冻结在文件里；回放必须从这里读，
    否则会拿到空上下文而退回全语料库比对——那样任何数字都能命中，校验就失效了。
    """
    p = CONTEXT_DIR / f"{case_id}.txt"
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8", errors="ignore")
    return [seg for seg in text.split(CTX_SEP) if seg.strip()]


# ---------------------------------------------------------------- 数据集
def load_golden() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with GOLDEN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_golden(rows: List[Dict[str, Any]]) -> None:
    with GOLDEN_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def frozen_context(case: Dict[str, Any]) -> str:
    path = case.get("context_file")
    if not path:
        return ""
    p = DATASET_DIR.parent / path if not Path(path).is_absolute() else Path(path)
    if not p.exists():
        p = BASE_DIR / path
    try:
        return p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""
    except OSError:
        return ""


# ---------------------------------------------------------------- 判定
# 正确拒答的说法不止「我不知道」。只认关键词会把「我只回答旅游相关问题，
# 这个帮不上忙」判成失败——拒答要成为一等公民，判据也得认得出它。
_REFUSAL_PATTERNS = (
    "不知道", "无法回答", "查不到", "没有覆盖", "不相关", "抱歉",
    "只回答旅游", "帮不上忙", "不属于旅游", "不是旅游", "不在我的范围",
)


def is_refusal_answer(answer: str) -> bool:
    return any(m in (answer or "") for m in _REFUSAL_PATTERNS)


def l0_rules(case: Dict[str, Any], answer: str) -> Tuple[bool, str]:
    hits = [k for k in case.get("expect_any", []) if k and k in answer]
    if not hits and case.get("should_escalate") and is_refusal_answer(answer):
        hits = ["(语义拒答)"]
    bad = [k for k in case.get("forbid", []) if k and k in answer]
    detail: List[str] = []
    if not hits:
        detail.append("必备关键词全未出现")
    if bad:
        detail.append("命中禁用词:" + ",".join(bad))
    return (bool(hits) and not bad), "; ".join(detail)


def drift_ratio(frozen: str, live: str) -> Optional[float]:
    """上下文漂移：冻结快照与本次检索的字符相似度。1.0 = 完全一致。"""
    if not frozen or not live:
        return None
    from difflib import SequenceMatcher

    return round(SequenceMatcher(None, frozen[:4000], live[:4000]).quick_ratio(), 3)


async def run_case(core: Any, case: Dict[str, Any]) -> Dict[str, Any]:
    from langchain_core.messages import HumanMessage

    capture: Dict[str, Any] = {}
    started = time.time()
    await core.ask([HumanMessage(content=case["q"])], capture)
    contexts = capture.get("contexts") or []
    answer = capture.get("answer") or ""
    return {
        "route": capture.get("route") or "",
        "route_reason": capture.get("route_reason") or "",
        "answer": answer,
        "contexts": contexts,
        "elapsed": round(time.time() - started, 1),
        "rounds": int(capture.get("rounds") or 0),
        "tokens": capture.get("tokens") or {},
        "tools": capture.get("tools") or [],
        "failures": int(capture.get("failures") or 0),
    }


def judge(case: Dict[str, Any], res: Dict[str, Any], use_corpus: bool = True) -> Dict[str, Any]:
    """use_corpus=False 时只认本轮上下文：上下文缺失就判未接地，而不是拿全库兜底蒙过去。"""
    answer = res["answer"]
    route_ok = res["route"] == case.get("route")
    l0_ok, l0_detail = l0_rules(case, answer)
    g = grounding.verify(answer, [c["text"] for c in res["contexts"]], use_corpus=use_corpus)
    drift = drift_ratio(frozen_context(case), "\n\n".join(c["text"] for c in res["contexts"]))
    return {
        "route_ok": route_ok,
        "l0_ok": l0_ok,
        "l0_detail": l0_detail,
        "grounding": g,
        "drift": drift,
        "ok": route_ok and l0_ok and bool(g["ok"]),
    }


# ---------------------------------------------------------------- 报告
def mark(res: Dict[str, Any], code: str) -> str:
    if code == "route":
        return "✅" if res["route_ok"] else "❌"
    if code == "l0":
        return "✅" if res["l0_ok"] else "❌"
    g = res["grounding"]
    if g["total"] == 0:
        return "➖"
    if g["ok"]:
        return "✅" if not g.get("advice") else f"✅ -{g['advice']}建议"
    factual = g["total"] - int(g.get("advice") or 0)
    return f"❌ {g['unsupported']}/{factual}"


def write_report(rows: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]) -> str:
    total = len(rows)
    route_pass = sum(1 for _, _, j in rows if j["route_ok"])
    l0_pass = sum(1 for _, _, j in rows if j["l0_ok"])
    grounded = [(c, r, j) for c, r, j in rows if j["grounding"]["total"] > 0]
    l1_pass = sum(1 for _, _, j in grounded if j["grounding"]["ok"])
    overall = sum(1 for _, _, j in rows if j["ok"])

    lines = [
        "# golden set 评估报告",
        "",
        f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　知识库指纹：`{trace_store.kb_version()}`",
        "> 判定层：L0 规则（必含/禁含）+ L1 接地（数字断言回查原文）+ 路由命中。L2 语义 judge 未纳入。",
        "",
        "## 汇总",
        "",
        "| 维度 | 通过 | 说明 |",
        "|---|---|---|",
        f"| 路由 | {route_pass}/{total} | 是否落到预期智能体 |",
        f"| L0 规则 | {l0_pass}/{total} | 必含命中且无禁用词 |",
        f"| L1 接地 | {l1_pass}/{len(grounded)} | 只统计含数字断言的 {len(grounded)} 条 |",
        f"| **整体** | **{overall}/{total}** | 三层全过 |",
        "",
        "| 成本 | 数值 | 说明 |",
        "|---|---|---|",
        f"| 平均轮次 | {sum(r.get('rounds',0) for _,r,_ in rows)/max(total,1):.2f} | >1 说明模型在分多步决策 |",
        f"| 平均 token | {sum((r.get('tokens') or {}).get('total',0) for _,r,_ in rows)/max(total,1):.0f} | 输入+输出，按官方 usage 统计 |",
        f"| 平均耗时 | {sum(r.get('elapsed',0) for _,r,_ in rows)/max(total,1):.1f}s | 端到端，含检索 |",
        "",
    ]

    route_fails = sum(1 for _, _, j in rows if not j["route_ok"])
    refusal_fails = sum(
        1
        for _, r, j in rows
        if not j["l0_ok"] and any(m in r["answer"] for m in trace_store.REFUSAL_MARKERS)
    )
    ground_fails = sum(1 for _, _, j in rows if not j["grounding"]["ok"])
    if overall < total:
        lines += [
            f"失败构成：路由 {route_fails} 条 ｜ 拒答（知识库覆盖缺口）{refusal_fails} 条 ｜ "
            f"接地（原文找不到的数字）{ground_fails} 条。同一 case 可能同时命中多项。",
            "",
        ]

    lines += [
        "",
        "## 明细",
        "",
        "> L1 列：`✅` 事实型数字全部有出处；`✅ -2建议` 表示另有 2 条**建议型**数字原文未出现（不计失败）；"
        "`➖` 表示答案不含可校验的数字。",
        "",
        "| ID | 类型 | 问题 | 期望路由 | 实际 | 路由 | L0 | L1 | 轮次 | tok | 耗时 | 漂移 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for case, res, j in rows:
        note = j["l0_detail"] or j["grounding"]["note"]
        drift = "—" if j["drift"] is None else f"{j['drift']:.2f}"
        q = case["q"].replace("|", "／")
        note = str(note).replace("|", "／")[:60]
        lines.append(
            f"| {case['id']} | {case.get('kind','')} | {q} | {case.get('route','')} | "
            f"{res['route']} | {mark(j,'route')} | {mark(j,'l0')} | {mark(j,'l1')} | "
            f"{res.get('rounds', 0)} | {(res.get('tokens') or {}).get('total', 0)} | "
            f"{res['elapsed']:.1f}s | {drift} | {note} |"
        )

    fails = [(c, r, j) for c, r, j in rows if not j["ok"]]
    lines += ["", "## 失败项", ""]
    if not fails:
        lines.append("无。")
    else:
        for case, res, j in fails:
            lines.append(f"### {case['id']} {case['q']}")
            lines.append(f"- 路由：期望 `{case.get('route')}`，实际 `{res['route']}`（{res.get('route_reason','')}）")
            if res.get("tools"):
                chain = " → ".join(
                    f"{t.get('tool')}{'✓' if t.get('ok') else '✗'}" for t in res["tools"]
                )
                lines.append(f"- 工具链：{chain}")
            if not j["l0_ok"]:
                lines.append(f"- L0：{j['l0_detail']}")
            if not j["grounding"]["ok"]:
                lines.append(f"- L1：{j['grounding']['note']}")
            if not j["l0_ok"] and any(
                m in res["answer"] for m in trace_store.REFUSAL_MARKERS
            ):
                lines.append("- 判读：模型直接拒答，属知识库覆盖缺口，不是幻觉（值得补语料）")
            lines.append(f"- 回答前 200 字：{res['answer'][:200].replace(chr(10), ' ')}")
            lines.append("")

    text = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------- 子命令
async def cmd_build(core: Any, only: str, limit: int) -> int:
    rows = load_golden()
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
    picked = [r for r in rows if not only or only in r["id"]]
    if limit:
        picked = picked[:limit]
    print(f"[build] 共 {len(picked)} 条用例，会真实调用模型", flush=True)

    for i, case in enumerate(picked, 1):
        print(f"[{i}/{len(picked)}] {case['id']} {case['q']}", flush=True)
        res = await run_case(core, case)
        ctx_text = CTX_SEP.join(c["text"] for c in res["contexts"])
        ctx_path = CONTEXT_DIR / f"{case['id']}.txt"
        ctx_path.write_text(ctx_text, encoding="utf-8")
        g = grounding.verify(res["answer"], [c["text"] for c in res["contexts"]], use_corpus=True)
        trace_store.write_trace(
            request_id=trace_store.new_request_id(),
            session_id="eval-build",
            question=case["q"],
            answer=res["answer"],
            route=res["route"],
            elapsed=res["elapsed"],
            contexts=res["contexts"],
            grounding=g,
            source="eval-build",
        )
        case.update(
            {
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "kb_version": trace_store.kb_version(),
                "context_file": f"evalkit/dataset/contexts/{case['id']}.txt",
                "route_actual": res["route"],
                "baseline_answer": res["answer"][:2000],
                "baseline_grounding": {
                    "ok": g["ok"],
                    "total": g["total"],
                    "unsupported": g["unsupported"],
                },
            }
        )
        print(
            f"        路由={res['route']}（期望 {case.get('route')}）"
            f" 耗时={res['elapsed']}s 上下文 {len(ctx_text)} 字 | {grounding.brief(g)}",
            flush=True,
        )
        save_golden(rows)  # 每条都落盘，中途断了不用重跑

    print(f"[build] 完成，已冻结上下文到 {CONTEXT_DIR}", flush=True)
    return 0


def _dump_run(rows: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]) -> None:
    """边跑边落盘：报告写崩了也不至于把这一轮花钱买的结论丢掉。"""
    payload = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "kb_version": trace_store.kb_version(),
        "items": [
            {
                "id": c["id"],
                "kind": c.get("kind", ""),
                "q": c["q"],
                "route_expect": c.get("route", ""),
                "route_actual": r["route"],
                "elapsed": r["elapsed"],
                "rounds": r.get("rounds", 0),
                "tokens": r.get("tokens") or {},
                "tools": [
                    {"tool": t.get("tool"), "ok": t.get("ok"), "code": t.get("code")}
                    for t in (r.get("tools") or [])
                ],
                "answer": r["answer"][:2000],
                "l0_ok": j["l0_ok"],
                "l0_detail": j["l0_detail"],
                "grounding": j["grounding"],
                "drift": j["drift"],
                "ok": j["ok"],
            }
            for c, r, j in rows
        ],
    }
    (DATASET_DIR / "last_run.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


async def cmd_eval(core: Any, only: str, limit: int, strict: bool) -> int:
    rows = load_golden()
    picked = [r for r in rows if not only or only in r["id"]]
    if limit:
        picked = picked[:limit]
    print(f"[eval] 共 {len(picked)} 条用例，会真实调用模型", flush=True)

    results: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    for i, case in enumerate(picked, 1):
        print(f"[{i}/{len(picked)}] {case['id']} {case['q']}", flush=True)
        res = await run_case(core, case)
        j = judge(case, res)
        results.append((case, res, j))
        _dump_run(results)
        try:
            trace_store.write_trace(
                request_id=trace_store.new_request_id(),
                session_id="eval",
                question=case["q"],
                answer=res["answer"],
                route=res["route"],
                elapsed=res["elapsed"],
                contexts=res["contexts"],
                grounding=j["grounding"],
                source="eval",
            )
        except Exception:  # noqa: BLE001
            pass
        print(
            f"        {mark(j,'route')} 路由 {res['route']} | {mark(j,'l0')} L0 | "
            f"{mark(j,'l1')} {grounding.brief(j['grounding'])} | {res['elapsed']}s",
            flush=True,
        )

    text = write_report(results)
    print(text)
    passed = sum(1 for _, _, j in results if j["ok"])
    print(f"[eval] 整体 {passed}/{len(results)}，报告已写入 {REPORT_PATH.name}", flush=True)
    if strict and passed < len(results):
        return 1
    return 0


def cmd_replay(strict: bool) -> int:
    """不花钱：用 last_run.json + 已存 trace 重算判定。

    改完 L0/L1 规则想知道效果，不必再花一遍模型钱——直接回放上一次的记录。
    """
    path = DATASET_DIR / "last_run.json"
    if not path.exists():
        print("没有 last_run.json，先跑一次 python -m evalkit.run_eval")
        return 1
    prev = json.loads(path.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in load_golden()}
    by_q: Dict[str, Dict[str, Any]] = {}
    for t in trace_store.load_traces():
        if t.get("source") == "eval":
            by_q[t.get("question", "")] = t

    rows: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    missing: List[str] = []
    for it in prev.get("items", []):
        case = cases.get(it["id"])
        if not case:
            continue
        t = by_q.get(it["q"]) or {}
        ctx_texts = [c.get("text", "") for c in (t.get("contexts") or []) if isinstance(c, dict)]
        if not ctx_texts:
            ctx_texts = load_contexts(it["id"])
        if not ctx_texts:
            missing.append(it["id"])
        res = {
            "route": it["route_actual"],
            "answer": it["answer"],
            "elapsed": it["elapsed"],
            "rounds": it.get("rounds", 0),
            "tokens": it.get("tokens") or {},
            "tools": it.get("tools") or [],
            "contexts": [{"text": s} for s in ctx_texts],
        }
        # 没有上下文就不许查全语料：否则数字必然「命中」，会把幻觉判成通过
        rows.append((case, res, judge(case, res, use_corpus=bool(ctx_texts))))

    text = write_report(rows)
    _dump_run(rows)
    passed = sum(1 for _, _, j in rows if j["ok"])
    print(text)
    if missing:
        print(f"[replay] 注意：{len(missing)} 条没有冻结上下文（{', '.join(missing)}），已按「只认上下文」判", flush=True)
    print(f"[replay] 整体 {passed}/{len(rows)}，报告已重写（未调用模型，未花钱）", flush=True)
    if strict and passed < len(rows):
        return 1
    return 0


def cmd_offline() -> int:
    """不花钱：用已存 trace 重新跑一遍接地校验（改进了规则就能立刻看效果）。"""
    traces = trace_store.load_traces()
    if not traces:
        print("没有 trace 可复核，先跑一次评估或启动网页问几个问题")
        return 0
    bad = 0
    print(f"{'request_id':24s} {'route':18s} 判定")
    print("-" * 70)
    for t in traces[-30:]:
        contexts = [c.get("text", "") for c in (t.get("contexts") or [])]
        g = grounding.verify(t.get("answer", ""), contexts, use_corpus=True)
        if not g["ok"]:
            bad += 1
        print(f"{t.get('request_id','')[:24]:24s} {(t.get('route') or '-')[:18]:18s} {grounding.brief(g)}")
    print("-" * 70)
    print(f"最近 30 条里 {bad} 条有疑似幻觉数字")
    return 0


def cmd_behavior() -> int:
    rep = trace_store.behavior_report()
    print(trace_store.format_behavior(rep))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="golden set 跑批（L0 规则 + L1 接地）")
    ap.add_argument("--build", action="store_true", help="跑题并冻结上下文快照")
    ap.add_argument("--replay", action="store_true", help="回放上一轮结果重算判定，不花钱")
    ap.add_argument("--offline", action="store_true", help="用已存 trace 复核接地，不花钱")
    ap.add_argument("--behavior", action="store_true", help="行为信号报告")
    ap.add_argument("--only", default="", help="只跑 id 含该子串的用例")
    ap.add_argument("--limit", type=int, default=0, help="最多跑几条")
    ap.add_argument("--strict", action="store_true", help="有失败时退出码 1")
    args = ap.parse_args(argv)

    if args.offline:
        return cmd_offline()
    if args.replay:
        return cmd_replay(args.strict)
    if args.behavior:
        return cmd_behavior()

    import system_core

    async def _run() -> int:
        try:
            if args.build:
                return await cmd_build(system_core, args.only, args.limit)
            return await cmd_eval(system_core, args.only, args.limit, args.strict)
        finally:
            # 不关 aiosqlite 连接，进程会在报告打印完后挂住不退出
            await system_core.shutdown()

    return asyncio.run(_run())


if __name__ == "__main__":
    sys.exit(main())
