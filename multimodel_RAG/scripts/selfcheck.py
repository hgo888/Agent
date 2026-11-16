#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境自检 —— 10 秒内回答「现在这套东西还能不能跑」。

只做本地检查 + 一次余额查询，**不调用任何按量计费的模型接口**。

用法
----
    python scripts/selfcheck.py             # 全量自检（含余额查询）
    python scripts/selfcheck.py --offline   # 不联网
    python scripts/selfcheck.py --deep      # 额外真实 import 四个 agent（慢 30~60s）

退出码：0 全部通过；1 有 FAIL
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 期望的版本组合（与 requirements.lock.txt 一致）
EXPECTED = {
    "graphrag": "2.7.0",
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "pyarrow": "17.0.0",
    "faiss-cpu": "1.15.1",
}

# graphrag 索引产物与预期最小行数
PARQUET_EXPECT = {
    "entities.parquet": 4000,
    "relationships.parquet": 7000,
    "communities.parquet": 500,
    "community_reports.parquet": 800,
    "text_units.parquet": 500,
}

results: list[tuple[str, bool, str, bool]] = []


def check(name: str, ok: bool, detail: str = "", fatal: bool = True) -> None:
    results.append((name, ok, detail, fatal))
    tag = "PASS" if ok else ("FAIL" if fatal else "WARN")
    print(f"[{tag}] {name}" + (f" — {detail}" if detail else ""))


def read_env_keys() -> dict[str, str]:
    keys: dict[str, str] = {}
    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            keys[k.strip()] = v.strip().strip("'\"")
    return keys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--deep", action="store_true")
    args = ap.parse_args()

    # faiss 在 Windows 上打不开含中文的绝对路径，必须切到项目根再用相对路径
    os.chdir(ROOT)

    print("=" * 62)
    print(" multimodel_RAG 环境自检")
    print(f" 项目根: {ROOT}")
    print("=" * 62)

    # ---------- 1. Python ----------
    py = sys.version_info
    check(
        "Python 版本",
        py.major == 3 and py.minor == 12,
        f"{py.major}.{py.minor}.{py.micro}（期望 3.12.x）",
        fatal=False,
    )

    # ---------- 2. 关键依赖版本 ----------
    from importlib.metadata import PackageNotFoundError, version

    for pkg, want in EXPECTED.items():
        try:
            got = version(pkg)
        except PackageNotFoundError:
            check(f"依赖 {pkg}", False, "未安装")
            continue
        check(f"依赖 {pkg}", got == want, f"{got}" + ("" if got == want else f"（期望 {want}）"))

    # ---------- 3. matplotlib 后端 ----------
    # 不检查环境变量（没人会记得设），而是检查入口文件是否已硬编码 Agg
    entry = ROOT / "System_Agent.py"
    try:
        hardcoded = 'matplotlib.use("Agg")' in entry.read_text(encoding="utf-8", errors="ignore")
        check("System_Agent 硬编码 Agg", hardcoded, "已硬编码，无需环境变量" if hardcoded else "缺少 matplotlib.use('Agg')，启动会弹窗卡住")
    except Exception as e:  # noqa: BLE001
        check("System_Agent 硬编码 Agg", False, str(e)[:80])

    # 三个 agent 模块在 import 阶段都会画流程图，若 plt.show() 没注释掉会阻塞启动
    blocking = []
    for rel in ("System_Agent.py", "Naive_RAG/rag_agent.py", "vlm/multi_model_agent.py", "GraphRAG/graphrag_agent.py"):
        try:
            for line in (ROOT / rel).read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("plt.show()"):
                    blocking.append(rel)
                    break
        except Exception:  # noqa: BLE001
            pass
    check("无阻塞式 plt.show()", not blocking, "都会阻塞启动: " + ", ".join(blocking) if blocking else "已全部注释")

    # ---------- 4. graphrag 补丁 ----------
    try:
        import graphrag

        cm = Path(graphrag.__file__).resolve().parent / "language_model/providers/litellm/chat_model.py"
        patched = 'api_kwargs["response_format"] = {"type": "json_object"}' in cm.read_text(
            encoding="utf-8", errors="ignore"
        )
        check("graphrag DeepSeek 补丁", patched, "已打入" if patched else "丢失！重建索引会在社区报告阶段卡死")
    except Exception as e:  # noqa: BLE001
        check("graphrag DeepSeek 补丁", False, f"无法检查: {e}")

    # ---------- 5. FAISS 索引 ----------
    for label, path in [("主库 faiss_index", "faiss_index"), ("多模态库 vlm/result_markdown", "vlm/result_markdown")]:
        try:
            import faiss

            idx = faiss.read_index(f"{path}/index.faiss")
            check(f"FAISS {label}", idx.ntotal > 0, f"ntotal={idx.ntotal}, dim={idx.d}")
            check(f"FAISS {label} pkl", Path(f"{path}/index.pkl").is_file(), "index.pkl 存在")
        except Exception as e:  # noqa: BLE001
            check(f"FAISS {label}", False, str(e)[:100])

    # ---------- 6. GraphRAG 索引 ----------
    out = ROOT / "GraphRAG/tourist_graphrag/output"
    try:
        import pandas as pd

        for fname, min_rows in PARQUET_EXPECT.items():
            f = out / fname
            if not f.is_file():
                check(f"GraphRAG {fname}", False, "文件缺失")
                continue
            n = len(pd.read_parquet(f, columns=None))
            check(f"GraphRAG {fname}", n >= min_rows, f"{n} 行")
    except Exception as e:  # noqa: BLE001
        check("GraphRAG parquet", False, str(e)[:100])

    lancedb = out / "lancedb"
    for tbl in [
        "default-entity-description.lance",
        "default-community-full_content.lance",
        "default-text_unit-text.lance",
    ]:
        check(f"LanceDB {tbl.split('.')[0]}", (lancedb / tbl).is_dir())

    # ---------- 7. .env Key ----------
    keys = read_env_keys()
    for k in ("DEEPSEEK_API_KEY", "QWEN_API_KEY"):
        v = keys.get(k, "")
        check(f".env {k}", len(v) > 20 and not v.startswith("<"), "已配置" if v else "缺失")

    # ---------- 8. 余额 ----------
    if not args.offline:
        dk = keys.get("DEEPSEEK_API_KEY", "")
        if dk:
            try:
                req = urllib.request.Request(
                    "https://api.deepseek.com/user/balance", headers={"Authorization": f"Bearer {dk}"}
                )
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = json.loads(r.read().decode())
                info = (data.get("balance_infos") or [{}])[0]
                bal = float(info.get("total_balance", 0))
                check(
                    "DeepSeek 余额",
                    bal >= 1.0,
                    f"¥{bal:.2f}" + ("" if bal >= 1.0 else "（低于 ¥1，GraphRAG 一问就耗光）"),
                    fatal=False,
                )
            except Exception as e:  # noqa: BLE001
                check("DeepSeek 余额", False, f"查询失败: {str(e)[:60]}", fatal=False)

    # ---------- 9. 深度导入 ----------
    if args.deep:
        for mod in ("Naive_RAG.rag_agent", "vlm.multi_model_agent", "GraphRAG.graphrag_agent"):
            try:
                __import__(mod)
                check(f"import {mod}", True)
            except Exception as e:  # noqa: BLE001
                check(f"import {mod.split('.')[-1]}", False, str(e)[:100])

    # ---------- 汇总 ----------
    fails = [r for r in results if not r[1] and r[3]]
    warns = [r for r in results if not r[1] and not r[3]]
    print("-" * 62)
    if warns:
        for name, _, detail, _ in warns:
            print(f"  ! {name} {detail}")
    if fails:
        print(f"结果: {len(fails)} 项失败 / 共 {len(results)} 项")
        for name, _, detail, _ in fails:
            print(f"  ✗ {name} {detail}")
        return 1
    print(f"结果: 全部通过（{len(results)} 项）" + (f"，{len(warns)} 项警告" if warns else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
