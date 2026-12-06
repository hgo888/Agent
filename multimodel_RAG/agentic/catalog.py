# -*- coding: utf-8 -*-
"""CSV 目录层：让工具能说「这是哪儿、哪个字段」，而不是只知道一个向量 id。

主库 4824 个 Document 是按「行 × 6 字段」拼出来的：

    item_id = 字段序号 * 行数 + 行号

这个映射没有任何地方存着，只能从建库逻辑反推。反推出来之后，
检索结果才能带上目的地、字段名，``get_place_detail`` 才能按 id 取原文，
``check_constraints`` 才能判断「这个目的地到底在不在语料范围内」。
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "datasets", "travel_guide.csv")

# 与 Naive_RAG/create_vectorstore.py 的拼装顺序严格一致，顺序错了就会张冠李戴
FIELDS: Tuple[str, ...] = ("交通安排", "住宿推荐", "必打卡景点", "美食推荐", "实用小贴士", "旅行感悟")
FIELD_LABELS: Tuple[str, ...] = ("交通路线", "推荐住宿", "必打卡景点", "推荐美食", "注意事项", "旅行感悟")

# 港澳台：不是「境外」，但需要通行证/签注，这是硬约束，不能靠模型记
HMT_KEYWORDS = ("香港", "澳门", "台湾", "台北", "高雄", "花莲", "台中", "台南", "澳门半岛", "氹仔")


@lru_cache(maxsize=1)
def frame() -> pd.DataFrame:
    """读一次，缓存。GBK 是原始数据实际编码，按 utf-8 读不会报错但会全是乱码。"""
    df = pd.read_csv(CSV_PATH, encoding="gbk")
    df = df.fillna("")
    return df


@lru_cache(maxsize=1)
def rows() -> int:
    return int(len(frame()))


@lru_cache(maxsize=1)
def destinations() -> Tuple[str, ...]:
    """去重后的目的地，长的排前面（匹配时优先命中「云南大理双廊」而不是「大理」）。"""
    names = {str(d).strip() for d in frame()["目的地"].tolist() if str(d).strip()}
    return tuple(sorted(names, key=len, reverse=True))


@lru_cache(maxsize=1)
def destination_set() -> frozenset:
    return frozenset(destinations())


def decode_item_id(item_id: int) -> Optional[Tuple[int, int]]:
    """item_id -> (行号, 字段序号)。越界返回 None。"""
    n = rows()
    if not isinstance(item_id, int) or item_id < 0 or item_id >= n * len(FIELDS):
        return None
    return item_id % n, item_id // n


def record(item_id: int) -> Optional[Dict[str, str]]:
    """一个 Document 的完整语义：目的地 + 字段 + 原文。"""
    pos = decode_item_id(item_id)
    if pos is None:
        return None
    r, f = pos
    df = frame()
    return {
        "item_id": item_id,
        "destination": str(df.iloc[r]["目的地"]),
        "field": FIELDS[f],
        "text": str(df.iloc[r][FIELDS[f]]),
    }


def facts(destination: str) -> Dict[str, str]:
    """某目的地的六个字段（同名多行时取第一行，够用于约束校验）。"""
    df = frame()
    hit = df[df["目的地"] == destination]
    if hit.empty:
        return {}
    row = hit.iloc[0]
    return {f: str(row[f]) for f in FIELDS}


def detect_destination(text: str) -> str:
    """从用户问题里认出目的地。纯字符串匹配，不花一次模型调用。

    目的地全名是「云南大理双廊」这种复合词，用户只会说「双廊」。所以先按行政区
    后缀把名字切成片段（云南 / 大理 / 双廊），再用「命中片段的总长度」打分：
    「双廊」命中 2 字，比只命中「古城」的目的地更具体。
    """
    if not text:
        return ""
    best, best_score = "", 0
    for dest, tokens in _token_index():
        score = sum(len(t) for t in tokens if t in text)
        if score > best_score:
            best, best_score = dest, score
    return best if best_score >= 2 else ""


@lru_cache(maxsize=1)
def _token_index() -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    out = []
    for d in destinations():
        parts = [p for p in re.split(r"[省市区县镇州盟旗]", d) if len(p) >= 2]
        # 全名本身也算一个 token，让「云南大理双廊」整体命中时优先
        out.append((d, tuple(dict.fromkeys([d, *parts]))))
    return tuple(out)


def match_destinations(text: str, limit: int = 8) -> List[str]:
    return [d for d in destinations() if d in text][:limit]


def in_catalog(name: str) -> bool:
    """模糊判断「这个地方语料里有没有」。用于约束校验，不做精确对齐。"""
    if not name:
        return False
    if name in destination_set():
        return True
    toks = {t for t in re.split(r"[省市区县镇州盟旗]", name) if len(t) >= 2}
    for dest in destination_set():
        if name in dest or dest in name:
            return True
        if toks & {t for t in re.split(r"[省市区县镇州盟旗]", dest) if len(t) >= 2}:
            return True
    return False


def is_hmt(text: str) -> bool:
    return any(k in (text or "") for k in HMT_KEYWORDS)


def label_of(field: str) -> str:
    try:
        return FIELD_LABELS[FIELDS.index(field)]
    except ValueError:
        return field
