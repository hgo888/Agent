# -*- coding: utf-8 -*-
"""量一下改造后的「决策成本」：轮次、工具链、token、耗时。

这是 ADR 里「改后允许更贵，但要说得清为什么值」那一栏的数据来源。
样本按类型分层抽，不跑全量，也不改写 eval_report（避免覆盖正式报告）。

    .venv312\\Scripts\\python.exe scripts/measure_agentic.py
    .venv312\\Scripts\\python.exe scripts/measure_agentic.py --ids g-001,g-012
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

DEFAULT_IDS = "g-001,g-003,g-007,g-012,g-013,g-015,g-017,g-020,g-024"
OUT = BASE_DIR / "evalkit" / "dataset" / "week2_metrics.json"


def load_cases(ids: str):
    wanted = {x.strip() for x in ids.split(",") if x.strip()}
    rows = []
    for line in (BASE_DIR / "evalkit" / "dataset" / "golden.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            if c["id"] in wanted:
                rows.append(c)
    order = {x: i for i, x in enumerate(ids.split(","))}
    return sorted(rows, key=lambda c: order.get(c["id"], 99))


async def main(ids: str) -> int:
    from langchain_core.messages import HumanMessage

    import system_core

    cases = load_cases(ids)
    print(f"样本 {len(cases)} 条，会真实调用模型\n")
    records = []
    try:
        for case in cases:
            cap = {}
            t0 = time.time()
            final, route = await system_core.ask([HumanMessage(content=case["q"])], cap)
            rec = {
                "id": case["id"],
                "kind": case.get("kind"),
                "q": case["q"],
                "route_expect": case.get("route"),
                "route": route,
                "route_reason": cap.get("route_reason"),
                "rounds": cap.get("rounds", 0),
                "tools": [t.get("tool") for t in cap.get("tools") or []],
                "tokens": cap.get("tokens") or {},
                "elapsed": round(time.time() - t0, 1),
                "answer_chars": len((final.content if final else "") or ""),
                "refused": cap.get("refused"),
            }
            records.append(rec)
            print(
                f"{rec['id']:6s} {rec['rounds']} 轮 | tok {rec['tokens'].get('total', 0):5d} | "
                f"{rec['elapsed']:5.1f}s | {','.join(rec['tools']) or '-':40s} | {rec['q'][:22]}"
            )
    finally:
        await system_core.shutdown()

    totals = [r["tokens"].get("total", 0) for r in records]
    payload = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "deepseek-chat",
        "items": records,
        "summary": {
            "n": len(records),
            "avg_rounds": round(statistics.mean(r["rounds"] for r in records), 2),
            "avg_tokens": round(statistics.mean(totals), 0),
            "avg_elapsed": round(statistics.mean(r["elapsed"] for r in records), 1),
            "max_rounds": max((r["rounds"] for r in records), default=0),
            "tool_calls": sum(len(r["tools"]) for r in records),
        },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    s = payload["summary"]
    print(
        f"\n平均 {s['avg_rounds']} 轮 / {s['avg_tokens']} token / {s['avg_elapsed']}s；"
        f"共 {s['tool_calls']} 次工具调用 → {OUT.relative_to(BASE_DIR)}"
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=DEFAULT_IDS)
    args = ap.parse_args()
    raise SystemExit(asyncio.run(main(args.ids)))
