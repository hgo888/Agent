# -*- coding: utf-8 -*-
"""按需重新生成四张流程图 PNG。

原本四个模块在 import 阶段就会调用 draw_mermaid_png()，那意味着：
1) 每次启动都联网请求 mermaid 渲染服务，断网就抛错；
2) 每次启动都往磁盘写四个文件；
3) 默认 TkAgg 后端下 plt.show() 会弹窗并永久阻塞（曾经表现为"卡在构建完成"）。

所以把绘图集中到这里，只在需要更新图时手动跑：

    .venv312\\Scripts\\python.exe scripts\\draw_graphs.py

注意：draw_mermaid_png 需要联网（走 mermaid.ink），离线时会失败但不影响其它功能。
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

os.chdir(BASE_DIR)


def _save(graph, filename: str) -> bool:
    out = os.path.join(BASE_DIR, filename)
    try:
        png = graph.get_graph().draw_mermaid_png()
    except Exception as exc:  # noqa: BLE001
        print(f"[skip] {filename}: 渲染失败（多半是没联网）: {type(exc).__name__}: {exc}")
        return False
    with open(out, "wb") as f:
        f.write(png)
    print(f"[ok]   {filename}  {len(png) / 1024:.0f} KB")
    return True


def main() -> int:
    from Naive_RAG.rag_agent import rag_agent
    from GraphRAG.graphrag_agent import graphrag_agent
    from vlm.multi_model_agent import multi_model_agent
    from system_core import compiled_workflow

    results = [
        _save(rag_agent, "build_graph.png"),
        _save(graphrag_agent, "build_graphrag.png"),
        _save(multi_model_agent, "multimodel_agenticRAG.png"),
        _save(compiled_workflow, "build_system_graph.png"),
    ]
    ok = sum(results)
    print(f"\n{ok}/{len(results)} 张图已更新")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
