# -*- coding: utf-8 -*-
"""命令行入口：与网页共用同一个 agentic 智能体。

历史由 checkpointer 负责（SQLite），不再靠进程内的 list 拼历史；
因此「中途 Ctrl+C 再启动」能接着上一次的 thread 继续，而不是从零开始。

本地运行：
    .venv312\\Scripts\\python.exe System_Agent.py
或双击 run.bat
"""
import asyncio
import os
import sys
import uuid

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(BASE_DIR, ".env"))

from langchain_core.messages import HumanMessage

from evalkit import grounding
from evalkit import trace as trace_store
from system_core import ROUTE_META, ask_stream, reset_thread, shutdown


def _print_tools(capture: dict) -> None:
    for t in capture.get("tools") or []:
        flag = "ok" if t.get("ok") else f"FAIL:{t.get('code')}"
        print(f"  · {t.get('tool')}({t.get('args', {})}) {flag} {t.get('chars')}字 {t.get('elapsed')}s")


async def run_workflow():
    thread_id = f"cli:{uuid.uuid4().hex[:8]}"
    print(f"会话 thread_id={thread_id}（历史落 logs/agent_state.db，可中断续聊）")

    while True:
        print("\n请输入本轮问题（输入 'exit' 退出，'reset' 清空本会话记忆）:")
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
        if user_input.lower() == "reset":
            await reset_thread(thread_id)
            print("已清空本会话记忆")
            continue

        async def emit(evt):
            if evt.get("type") == "routed":
                meta = evt.get("meta") or {}
                print(f"res: rag_method='{evt['route']}'（{meta.get('name', '')}）")
            elif evt.get("type") == "stage" and evt.get("stage") == "working":
                print(f"  … {evt.get('text', '')}")

        try:
            capture = {}
            final_ai_msg, _route = await ask_stream(
                [HumanMessage(content=user_input)],
                emit,
                capture,
                thread_id=thread_id,
                session_id="cli",
            )
            if final_ai_msg:
                print(f"\n本轮回复结果: {final_ai_msg.content}")
                _print_tools(capture)
                # 落 trace + 接地校验，命令行会话同样进入数据闭环
                try:
                    g = grounding.verify(
                        capture.get("answer", ""),
                        [c["text"] for c in capture.get("contexts", [])],
                        use_corpus=False,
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
            continue


async def _main():
    try:
        await run_workflow()
    finally:
        await shutdown()


if __name__ == "__main__":
    asyncio.run(_main())
