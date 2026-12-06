# -*- coding: utf-8 -*-
"""Web 后端：把命令行版的中心化智能体包装成 HTTP 服务。

接口：
    GET  /api/health   服务与知识库加载状态
    GET  /api/meta     索引规模 / 路由说明
    GET  /api/presets  推荐问题
    GET  /api/balance  DeepSeek 账户余额（失败不影响主流程）
    POST /api/chat     SSE 流式问答
    POST /api/reset    清空某个会话的记忆

启动：
    .venv312\\Scripts\\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
或双击 start_web.bat
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evalkit import grounding
from evalkit import trace as trace_store

DIST_DIR = BASE_DIR / "web" / "dist"

# ---------------------------------------------------------------- 运行状态
STATE: Dict[str, Any] = {
    "status": "loading",   # loading | ready | error
    "error": None,
    "seconds": None,
    "loaded_at": None,
    "started_at": time.time(),
}
CORE: Dict[str, Any] = {}          # 存放 system_core 模块与其索引元信息
CHAT_LOCK = asyncio.Lock()          # 单智能体共享模型与向量库，串行执行更稳


PRESETS = [
    {
        "question": "从大理坐大巴到双廊需要多久？",
        "route": "rag_agent",
        "hint": "事实类问题 · 向量检索",
    },
    {
        "question": "从上海出发有哪些景点可以去？",
        "route": "graphrag_agent",
        "hint": "归纳类问题 · 图谱检索",
    },
    {
        "question": "香港有什么好玩的地方？",
        "route": "multi_model_agent",
        "hint": "港澳台 · 多模态检索",
    },
]


def _collect_index_meta() -> Dict[str, Any]:
    """读取索引规模：parquet 只看 footer，不加载全表。"""
    meta: Dict[str, Any] = {}
    import pyarrow.parquet as pq

    out_dir = BASE_DIR / "GraphRAG" / "tourist_graphrag" / "output"
    for name in ("entities", "relationships", "communities", "community_reports", "text_units"):
        path = out_dir / f"{name}.parquet"
        if path.exists():
            try:
                meta[name] = pq.ParquetFile(path).metadata.num_rows
            except Exception:  # noqa: BLE001
                pass
    return meta


def _load_core() -> None:
    """后台线程加载知识库（约 60~90 秒），不阻塞服务启动。"""
    t0 = time.time()
    STATE["status"] = "loading"
    try:
        import system_core

        CORE["mod"] = system_core
        meta = _collect_index_meta()
        from agentic import stores as agent_stores

        meta.update(agent_stores.warm())
        CORE["meta"] = meta
        STATE["seconds"] = round(time.time() - t0, 1)
        STATE["loaded_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        STATE["status"] = "ready"
        print(f"[server] 知识库就绪，耗时 {STATE['seconds']}s", flush=True)

        # 后台预热原文索引（约 3MB，正则全文扫一遍要几秒），避免首个请求承担
        def _warm() -> None:
            try:
                t1 = time.time()
                grounding.corpus_index()
                print(f"[server] 接地语料索引就绪，耗时 {time.time() - t1:.1f}s", flush=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()

        threading.Thread(target=_warm, name="grounding-warm", daemon=True).start()
    except BaseException as exc:  # noqa: BLE001
        traceback.print_exc()
        STATE["status"] = "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[server] 加载失败: {STATE['error']}", flush=True)


async def _wait_ready(timeout: float = 300.0) -> Optional[Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if STATE["status"] == "ready":
            return CORE.get("mod")
        if STATE["status"] == "error":
            return None
        await asyncio.sleep(0.5)
    return None


# ---------------------------------------------------------------- FastAPI
@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_load_core, name="core-loader", daemon=True).start()
    yield


app = FastAPI(title="多模态 RAG 旅游咨询系统", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatIn(BaseModel):
    session_id: str = Field(default="default")
    user_id: str = Field(default="anon")   # thread_id = f"{user_id}:{session_id}"，防串号
    message: str = Field(min_length=1, max_length=2000)


class ResetIn(BaseModel):
    session_id: str = Field(default="default")
    user_id: str = Field(default="anon")


class FeedbackIn(BaseModel):
    session_id: str = Field(default="default")
    request_id: str = ""
    value: int = 1          # 1 = 👍，-1 = 👎
    reason: str = ""
    question: str = ""


def _sse(payload: Dict[str, Any]) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": STATE["status"],
        "error": STATE["error"],
        "seconds": STATE["seconds"],
        "loaded_at": STATE["loaded_at"],
        "uptime": round(time.time() - STATE["started_at"], 1),
    }


@app.get("/api/meta")
async def meta() -> Dict[str, Any]:
    mod = CORE.get("mod")
    routes = getattr(mod, "ROUTE_META", {}) if mod else {}
    return {"index": CORE.get("meta", {}), "routes": routes}


@app.get("/api/presets")
async def presets() -> Dict[str, Any]:
    return {"items": PRESETS}


@app.get("/api/balance")
async def balance() -> Dict[str, Any]:
    """查询 DeepSeek 余额，用于界面提示，失败静默。"""
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        from dotenv import load_dotenv

        load_dotenv(BASE_DIR / ".env")
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "未配置 DEEPSEEK_API_KEY"}
    try:
        import httpx

        async with httpx.AsyncClient(timeout=8) as client:
            resp = await client.get(
                "https://api.deepseek.com/user/balance",
                headers={"Authorization": f"Bearer {key}"},
            )
        data = resp.json()
        infos = data.get("balance_infos") or [{}]
        return {
            "ok": True,
            "available": data.get("is_available", False),
            "currency": infos[0].get("currency", "CNY"),
            "total": infos[0].get("total_balance", "0"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": str(exc)[:80]}


@app.post("/api/reset")
async def reset(body: ResetIn) -> Dict[str, Any]:
    """清空会话记忆：删的是 checkpointer 里的 thread，不是进程内 list。"""
    mod = CORE.get("mod")
    if mod is not None:
        await mod.reset_thread(f"{body.user_id}:{body.session_id}")
    return {"ok": True}


@app.post("/api/feedback")
async def feedback(body: FeedbackIn) -> Dict[str, Any]:
    """记录 👍/👎。刻意只落盘，不自动进 golden set。

    候选 case 必须人工过一道闸（笔记 5.6：机器圈出 5 条，人只签 1 条），
    否则回归集会很快被噪声和重复样本撑烂。
    """
    rec = trace_store.write_feedback(
        request_id=body.request_id,
        session_id=body.session_id,
        value=body.value,
        reason=body.reason,
        question=body.question,
    )
    return {"ok": True, "record": rec}


@app.get("/api/behavior")
async def behavior() -> Dict[str, Any]:
    """行为信号：追问率、点踩率、拒答率、接地失败率。"""
    return trace_store.behavior_report()


@app.post("/api/chat")
async def chat(body: ChatIn) -> StreamingResponse:
    session_id = body.session_id or "default"
    question = body.message.strip()

    async def event_stream():
        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

        async def emit(evt: Dict[str, Any]) -> None:
            await queue.put(evt)

        async def worker() -> None:
            try:
                mod = await _wait_ready()
                if mod is None:
                    err = STATE["error"] or "知识库加载超时"
                    await emit({"type": "error", "message": f"服务未就绪：{err}"})
                    return

                from langchain_core.messages import HumanMessage

                # 历史在 checkpointer 里，这里只送这一条；thread 由 user+session 决定
                thread_id = f"{body.user_id}:{session_id}"
                human_msg = HumanMessage(content=question)

                if CHAT_LOCK.locked():
                    await emit({"type": "stage", "stage": "queued", "text": "前面的问题还在处理，已排队…"})

                capture: Dict[str, Any] = {}
                request_id = trace_store.new_request_id()

                async with CHAT_LOCK:
                    started = time.time()

                    async def relay(evt: Dict[str, Any]) -> None:
                        evt = dict(evt)
                        evt["elapsed"] = round(time.time() - started, 1)
                        await emit(evt)

                    final, route = await mod.ask_stream(
                        [human_msg], relay, capture,
                        thread_id=thread_id, user_id=body.user_id, session_id=session_id,
                    )

                if final is None:
                    if capture.get("interrupted"):
                        # HITL 断点：答案还没生成，等 /api/resume 带决定继续
                        return
                    await emit({"type": "error", "message": "未获取到有效回复，请换个问法再试"})
                    return

                content = final.content
                if isinstance(content, list):  # 多模态消息体兜底
                    content = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in content
                    )
                answer_text = str(content)
                await emit(
                    {
                        "type": "answer",
                        "content": answer_text,
                        "route": route,
                        "elapsed": round(time.time() - started, 1),
                        "request_id": request_id,
                    }
                )

                # 答案已经推给浏览器，接地校验与落盘放到线程里，不拖慢首屏
                try:
                    contexts = capture.get("contexts") or []
                    g = await asyncio.to_thread(
                        grounding.verify,
                        answer_text,
                        [c.get("text", "") for c in contexts],
                        True,
                    )
                    trace_store.write_trace(
                        request_id=request_id,
                        session_id=session_id,
                        question=question,
                        answer=answer_text,
                        route=route,
                        elapsed=capture.get("elapsed") or round(time.time() - started, 1),
                        contexts=contexts,
                        grounding=g,
                        source="web",
                        tokens=capture.get("tokens"),
                        tools=capture.get("tools"),
                        route_reason=capture.get("route_reason", ""),
                    )
                    print(f"[trace] {request_id} {grounding.brief(g)}", flush=True)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                await emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            finally:
                await queue.put(None)

        task = asyncio.create_task(worker())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    # 心跳，避免长时间无输出被中间层断开
                    yield _sse({"type": "ping", "ts": round(time.time())})
                    continue
                if item is None:
                    break
                yield _sse(item)
            yield _sse({"type": "done"})
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


class ResumeIn(BaseModel):
    session_id: str = Field(default="default")
    user_id: str = Field(default="anon")
    decisions: List[Dict[str, Any]] = Field(default_factory=list)
    question: str = ""


@app.post("/api/resume")
async def resume_chat(body: ResumeIn) -> Dict[str, Any]:
    """HITL 断点续跑：decisions = [{type: approve|edit|reject, args?, message?}]。

    这个接口只在 AGENTIC_HITL=1 时会被走到；默认关闭，因为检索是只读动作，
    每次都要人点确认只会把 Agent 变成橡皮图章。
    """
    mod = CORE.get("mod")
    if mod is None:
        return JSONResponse({"detail": "服务未就绪"}, status_code=503)

    thread_id = f"{body.user_id}:{body.session_id}"
    capture: Dict[str, Any] = {}
    request_id = trace_store.new_request_id()
    final, route = await mod.resume(
        thread_id, body.decisions, None, capture,
        user_id=body.user_id, session_id=body.session_id,
    )
    answer = capture.get("answer") or ""
    if answer:
        try:
            g = await asyncio.to_thread(
                grounding.verify, answer,
                [c.get("text", "") for c in capture.get("contexts") or []], True,
            )
            trace_store.write_trace(
                request_id=request_id, session_id=body.session_id,
                question=body.question or "(resume)", answer=answer, route=route,
                elapsed=capture.get("elapsed") or 0.0,
                contexts=capture.get("contexts") or [], grounding=g, source="web",
                tokens=capture.get("tokens"), tools=capture.get("tools"),
                route_reason=capture.get("route_reason", ""),
            )
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    return {
        "ok": bool(answer),
        "answer": answer,
        "route": route,
        "interrupted": bool(capture.get("interrupted")),
        "request_id": request_id,
    }


# ---------------------------------------------------------------- 静态资源
if DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(DIST_DIR / "index.html"))

    @app.get("/{full_path:path}")
    async def spa_fallback(full_path: str):
        target = DIST_DIR / full_path
        if target.is_file():
            return FileResponse(str(target))
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        return FileResponse(str(DIST_DIR / "index.html"))

else:

    @app.get("/")
    async def missing_build() -> JSONResponse:
        return JSONResponse(
            {
                "detail": "前端尚未构建",
                "fix": "cd web && npm install && npm run build",
            },
            status_code=503,
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
