# -*- coding: utf-8 -*-
"""索引加载层：两个 FAISS + GraphRAG 输出，全部懒加载。

为什么不用 ``Naive_RAG.rag_agent`` 里现成的 ``vector_store``：
1. 那个模块在 import 时会构建 LangGraph、打印日志，工具层不需要这些副作用；
2. faiss 在 Windows 下打不开含中文的绝对路径，必须 ``os.chdir`` 到项目根 + 相对路径，
   这条约束集中在这里说明一次，比散在三个 agent 里好维护。

懒加载还有个实际好处：只问一个纯文本问题时，多模态索引与图谱 parquet 不会进内存。
"""
from __future__ import annotations

import os
import pickle
import threading
from functools import lru_cache
from typing import Any, Dict, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# faiss 的 Windows 中文路径问题：切到项目根，后面全部用相对路径
os.chdir(BASE_DIR)

MAIN_INDEX = "faiss_index"
MM_INDEX = os.path.join("vlm", "result_markdown")
GRAPHRAG_ROOT = os.path.join("GraphRAG", "tourist_graphrag")
GRAPH_OUTPUT = os.path.join(GRAPHRAG_ROOT, "output")

_LOCK = threading.Lock()
_CACHE: Dict[str, Any] = {}


def _load_faiss(path: str, embeddings) -> Any:
    """手动 read_index，不能用 FAISS.load_local（它会转绝对路径，中文路径打不开）。"""
    import faiss
    from langchain_community.vectorstores import FAISS

    index = faiss.read_index(os.path.join(path, "index.faiss"))
    with open(os.path.join(path, "index.pkl"), "rb") as f:
        docstore, index_to_docstore_id = pickle.load(f)
    return FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
    )


def _main_embeddings():
    from langchain_community.embeddings import DashScopeEmbeddings

    return DashScopeEmbeddings(
        model="text-embedding-v3",
        dashscope_api_key=os.getenv("QWEN_API_KEY"),
    )


def _mm_embeddings():
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        api_key=os.getenv("QWEN_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="text-embedding-v3",
        check_embedding_ctx_length=False,
    )


def main_store():
    with _LOCK:
        if "main" not in _CACHE:
            _CACHE["main"] = _load_faiss(MAIN_INDEX, _main_embeddings())
        return _CACHE["main"]


def multimodal_store():
    with _LOCK:
        if "mm" not in _CACHE:
            _CACHE["mm"] = _load_faiss(MM_INDEX, _mm_embeddings())
        return _CACHE["mm"]


def docstore_snapshot() -> Dict[str, Any]:
    """docstore_id -> Document，供 get_place_detail 按 id 取原文（多模态用）。"""
    store = multimodal_store()
    return dict(store.docstore._dict)


@lru_cache(maxsize=1)
def graph_assets() -> Tuple[Any, Any]:
    """(config, 五张表)。GraphRAG 的 global_search 需要这几张 parquet。"""
    import pandas as pd
    from pathlib import Path
    from graphrag.config.load_config import load_config

    # graphrag 2.7 的 load_config 要 Path，传 str 会在内部 .resolve() 处炸
    cfg = load_config(Path(GRAPHRAG_ROOT))
    tables = {
        name: pd.read_parquet(os.path.join(GRAPH_OUTPUT, f"{name}.parquet"))
        for name in ("entities", "communities", "community_reports", "text_units", "relationships")
    }
    return cfg, tables


def warm() -> Dict[str, int]:
    """服务启动时预热，避免首个请求承担 10 秒加载。"""
    meta = {}
    try:
        meta["faiss_main"] = int(main_store().index.ntotal)
    except Exception:  # noqa: BLE001
        pass
    try:
        meta["faiss_multimodal"] = int(multimodal_store().index.ntotal)
    except Exception:  # noqa: BLE001
        pass
    return meta


def reset() -> None:
    """测试用：丢掉缓存。"""
    with _LOCK:
        _CACHE.clear()
    graph_assets.cache_clear()
