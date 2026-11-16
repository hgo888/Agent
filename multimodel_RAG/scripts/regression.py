#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
四路回归测试 —— 真实跑一遍 System_Agent.py，断言路由与回答。

不复制 System_Agent 的逻辑，而是把它当子进程驱动、解析它的输出，
这样测的就是「用户实际会用的那条路径」。

会真实调用模型接口，一轮约 ¥1，耗时 2~4 分钟（GraphRAG 那条最慢）。

用法
----
    python scripts/regression.py              # 跑全部 4 条
    python scripts/regression.py --only rag   # 只跑名字含 rag 的用例
    python scripts/regression.py --timeout 300

退出码：0 全部通过；1 有失败
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv312/Scripts/python.exe"

# 用例：问题 / 期望路由 / 期望回答里出现的关键词（任一命中即可）/ 超时秒数
CASES = [
    {
        "name": "1-rag-事实型",
        "q": "从大理坐大巴到双廊需要多久？",
        "route": "rag_agent",
        "keywords": ["小时", "1.5", "一个半"],
        "timeout": 120,
    },
    {
        "name": "2-rag-多轮追问",
        "q": "到了之后住哪里？",
        "route": "rag_agent",
        "keywords": ["住", "酒店", "民宿"],
        "timeout": 120,
    },
    {
        "name": "3-graphrag-归纳型",
        "q": "从上海出发有哪些景点可以去？",
        "route": "graphrag_agent",
        "keywords": ["景点", "古镇", "湖", "山"],
        "timeout": 240,
    },
    {
        "name": "4-multimodel-港澳台",
        "q": "香港有什么好玩的地方？",
        "route": "multi_model_agent",
        "keywords": ["香港", "维港", "太平山", "迪士尼"],
        "timeout": 180,
    },
]

ROUTE_RE = re.compile(r"res: rag_method='([a-z_]+)'")
ANSWER_RE = re.compile(r"本轮回复结果:\s*(.*)")


def run_case(case: dict) -> dict:
    """把单条问题喂给 System_Agent，解析路由与回答。"""
    proc = subprocess.Popen(
        [str(PYTHON), "-X", "utf8", "System_Agent.py"],
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdin and proc.stdout

    started = time.time()
    route, answer, raw = None, None, []

    try:
        # 启动后先等提示符，再依次发送 4 条问题（同一进程 = 保持多轮上下文）
        # 这里一次性写入全部问题，由程序逐个消费
        payload = "".join(c["q"] + "\n" for c in CASES) + "exit\n"
        proc.stdin.write(payload)
        proc.stdin.flush()

        deadline = started + sum(c["timeout"] for c in CASES) + 60
        for line in proc.stdout:
            raw.append(line.rstrip())

            # 每个问题打印一次「请输入本轮问题」提示，用序号对齐
            m_route = ROUTE_RE.search(line)
            if m_route and route is None:
                route = m_route.group(1)
            m_ans = ANSWER_RE.search(line)
            if m_ans and answer is None:
                answer = m_ans.group(1).strip()

            if route is not None and answer is not None:
                break
            if time.time() > deadline:
                break
    finally:
        try:
            proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=case["timeout"])
        except subprocess.TimeoutExpired:
            proc.kill()

    elapsed = time.time() - started
    return {"route": route, "answer": answer, "elapsed": elapsed, "log": "\n".join(raw)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="只跑名字包含该字符串的用例")
    args = ap.parse_args()

    if not PYTHON.is_file():
        print(f"[FAIL] 找不到解释器 {PYTHON}，先跑 bootstrap.bat")
        return 1

    cases = [c for c in CASES if args.only.lower() in c["name"].lower()]
    if not cases:
        print(f"[FAIL] 没有匹配 '{args.only}' 的用例")
        return 1

    print("=" * 64)
    print(f" 回归测试：{len(cases)} 条用例（会真实调用模型，约 ¥1）")
    print("=" * 64)
    print("说明：所有问题在同一个进程里顺序提问，以保留多轮上下文。\n")

    # 单进程跑全部用例，然后按出现顺序切分结果
    payload = "".join(c["q"] + "\n" for c in cases) + "exit\n"
    started = time.time()
    proc = subprocess.run(
        [str(PYTHON), "-X", "utf8", "System_Agent.py"],
        cwd=str(ROOT),
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=sum(c["timeout"] for c in cases) + 120,
    )
    total = time.time() - started
    out = proc.stdout or ""

    routes = ROUTE_RE.findall(out)
    answers = [a.strip() for a in ANSWER_RE.findall(out)]

    results = []
    for i, case in enumerate(cases):
        route = routes[i] if i < len(routes) else None
        answer = answers[i] if i < len(answers) else None

        ok_route = route == case["route"]
        ok_answer = bool(answer) and len(answer) > 10
        ok_kw = bool(answer) and any(k in answer for k in case["keywords"])
        ok = ok_route and ok_answer and ok_kw

        results.append((case, route, answer, ok_route, ok_answer, ok_kw, ok))

        print(f"[{'PASS' if ok else 'FAIL'}] {case['name']}")
        print(f"       问题: {case['q']}")
        print(f"       路由: {route}（期望 {case['route']}）{' ✓' if ok_route else ' ✗'}")
        preview = (answer or "（无回答）").replace("\n", " ")[:100]
        print(f"       回答: {preview}{'...' if answer and len(answer) > 100 else ''}")
        if not ok_answer:
            print("       ✗ 回答为空或过短")
        elif not ok_kw:
            print(f"       ✗ 回答里没出现预期关键词之一: {case['keywords']}")
        print()

    # 写报告
    passed = sum(1 for r in results if r[6])
    lines = [
        "# 回归测试报告",
        "",
        f"- 运行时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 用例: {passed}/{len(results)} 通过",
        f"- 总耗时: {total:.0f}s",
        "",
        "| 用例 | 问题 | 期望路由 | 实际路由 | 结果 |",
        "|---|---|---|---|---|",
    ]
    for case, route, answer, ok_route, ok_answer, ok_kw, ok in results:
        lines.append(
            f"| {case['name']} | {case['q']} | {case['route']} | {route} | {'✅' if ok else '❌'} |"
        )
    lines += ["", "## 回答摘要", ""]
    for case, route, answer, *_ in results:
        lines.append(f"### {case['name']}")
        lines.append("")
        lines.append(f"**问题**: {case['q']}")
        lines.append("")
        lines.append(f"**回答**: {(answer or '（空）')[:500]}")
        lines.append("")

    report = ROOT / "回归测试报告.md"
    report.write_text("\n".join(lines), encoding="utf-8")

    print("-" * 64)
    print(f"结果: {passed}/{len(results)} 通过，总耗时 {total:.0f}s")
    print(f"报告: {report.name}")
    if proc.returncode not in (0, None):
        print(f"注意: 子进程退出码 {proc.returncode}（不影响已解析的结果）")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
