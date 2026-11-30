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

from langchain_core.messages import HumanMessage

from evalkit import grounding
from evalkit import trace as trace_store
from system_core import ROUTE_META, ask_stream, compiled_workflow

# 流程图不再在 import 阶段绘制。需要更新 build_system_graph.png 时运行：
#   python scripts/draw_graphs.py
_ = compiled_workflow  # 供调试时 from System_Agent import compiled_workflow 使用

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
