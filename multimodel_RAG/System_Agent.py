# -*- coding: utf-8 -*-
"""命令行入口：中心化监管架构的 LangGraph Agent。

路由与编排逻辑在 system_core.py 中，Web 后端（server.py）复用同一份实现。
本文件只保留终端交互循环，方便与课程原始用法保持一致。

本地运行：
    .venv312\\Scripts\\python.exe System_Agent.py
或双击 run.bat
"""
import asyncio
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

# 必须在导入核心之前：核心会在 import 阶段加载三个 agent 模块，其中的绘图层
# 在默认 TkAgg 后端下会弹窗并阻塞流程
import matplotlib

matplotlib.use("Agg")

from langchain_core.messages import AIMessage, HumanMessage

from evalkit import grounding
from evalkit import trace as trace_store
from system_core import ROUTE_META, ask_stream, compiled_workflow

print("总智能体流程:", compiled_workflow)

# 绘制流程图（不弹窗，只落盘）
from matplotlib import pyplot as plt
import matplotlib.image as mpimg
from io import BytesIO

graph_png = compiled_workflow.get_graph().draw_mermaid_png()
img = mpimg.imread(BytesIO(graph_png), format="PNG")
plt.imshow(img)
plt.axis("off")
# plt.show()  # Agg 后端没有窗口，图形已保存到 ./build_system_graph.png
with open(os.path.join(BASE_DIR, "build_system_graph.png"), "wb") as f:
    f.write(graph_png)


messages_list = []  # 历史对话记忆（生产环境应落库）


async def run_workflow():
    while True:
        print("\n请输入本轮问题（输入 'exit' 退出）:")
        try:
            user_input = input().strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出对话...")
            break
        if user_input.lower() == "exit":
            print("退出对话...")
            break
        if not user_input:
            print("问题不能为空，请重新输入！")
            continue

        human_msg = HumanMessage(content=user_input)
        messages_list.append(human_msg)

        async def emit(evt):
            if evt.get("type") == "routed":
                meta = evt.get("meta") or {}
                print(f"res: rag_method='{evt['route']}'（{meta.get('name', '')}）")

        try:
            capture = {}
            final_ai_msg, _route = await ask_stream(messages_list, emit, capture)
            if final_ai_msg:
                messages_list.append(final_ai_msg)
                print(f"本轮回复结果: {final_ai_msg.content}")
                # 落 trace + 接地校验，命令行会话同样进入数据闭环
                try:
                    g = grounding.verify(
                        capture.get("answer", ""),
                        [c["text"] for c in capture.get("contexts", [])],
                        use_corpus=True,
                    )
                    trace_store.write_trace(
                        request_id=trace_store.new_request_id(),
                        session_id="cli",
                        question=user_input,
                        answer=capture.get("answer", ""),
                        route=capture.get("route", ""),
                        elapsed=capture.get("elapsed", 0.0),
                        contexts=capture.get("contexts", []),
                        grounding=g,
                        source="cli",
                    )
                    print(f"[接地] {grounding.brief(g)}")
                except Exception as exc:  # noqa: BLE001
                    print(f"[trace] 写入失败（不影响回答）: {exc}")
            else:
                print("未获取到有效回复")
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"执行错误详情: {e}")
            traceback.print_exc()
            # 回滚：移除本次的人类消息，避免污染历史
            if human_msg in messages_list:
                messages_list.remove(human_msg)
            continue


if __name__ == "__main__":
    asyncio.run(run_workflow())
