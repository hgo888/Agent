# -*- coding: utf-8 -*-
"""L1 接地校验：把答案里的「数字 + 单位」逐条回查原文。

对应《Agent 闭环实战笔记》5.2 —— 最被低估、也最便宜的一层：
规则全过、语气通顺、逻辑无误，但那个数字原文根本没有，只有接地校验能抓到。

三条设计取舍：
1. **只判二元**：每条数字断言要么有原文支撑，要么没有，不打分。
2. **单位不跨族等价**：7 个工作日 ≠ 7 天，宁可判严。仅允许 分钟 ↔ 小时 换算（无歧义）。
3. **序号不算断言**：「第 2 天」「第二站」这类序数跳过，否则会把行程结构误判成幻觉。

用法（库）：
    from evalkit import grounding
    res = grounding.verify(answer, contexts=[ctx1, ctx2], extra_texts=grounding.load_corpus())

用法（命令行）：
    python -m evalkit.grounding --selftest
    python -m evalkit.grounding --answer-file a.txt --context-file c.txt
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- 数字解析
_CN_DIGIT = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}

_FULLWIDTH = str.maketrans("０１２３４５６７８９．，", "0123456789.,")


def cn_to_float(text: str) -> Optional[float]:
    """把「十五」「两」「半」「三十点五」这类中文数字转成 float。"""
    s = (text or "").strip()
    if not s:
        return None
    if s == "半":
        return 0.5
    if "点" in s:
        head, _, tail = s.partition("点")
        base = cn_to_float(head) if head else 0.0
        if base is None:
            return None
        digits = "".join(str(_CN_DIGIT[c]) for c in tail if c in _CN_DIGIT)
        return float(f"{int(base)}.{digits}") if digits else base
    if "百" in s:
        head, _, tail = s.partition("百")
        hundreds = _CN_DIGIT.get(head, 1) if head else 1
        if head and head not in _CN_DIGIT:
            return None
        rest = cn_to_float(tail) if tail else 0.0
        return None if rest is None else float(hundreds * 100 + rest)
    if "十" in s:
        head, _, tail = s.partition("十")
        tens = _CN_DIGIT.get(head, 1) if head else 1
        ones = _CN_DIGIT.get(tail, 0) if tail else 0
        if head and head not in _CN_DIGIT:
            return None
        if tail and tail not in _CN_DIGIT:
            return None
        return float(tens * 10 + ones)
    if len(s) == 1 and s in _CN_DIGIT:
        return float(_CN_DIGIT[s])
    return None


# ---------------------------------------------------------------- 单位表
# (单位写法, 单位族)。长的写在前面，避免「千米」被「米」抢先切走。
_UNITS: List[Tuple[str, str]] = [
    ("元/人", "金额"), ("元每人", "金额"), ("元/张", "金额"),
    ("工作日", "工作日"),
    ("小时", "小时"), ("钟头", "小时"),
    ("分钟", "分钟"),
    ("公里", "距离"), ("千米", "距离"), ("km", "距离"), ("KM", "距离"), ("Km", "距离"),
    ("块钱", "金额"), ("元", "金额"), ("块", "金额"),
    ("班次", "班次"), ("班", "班次"),
    ("晚", "晚"),
    ("天", "天"), ("日", "天"),
    ("米", "米"),
    ("度", "温度"), ("℃", "温度"),
    ("岁", "岁"),
    ("人", "人数"),
    ("次", "次"),
    ("%", "百分比"),
]

_UNIT_ALT = "|".join(re.escape(u) for u, _ in sorted(_UNITS, key=lambda x: -len(x[0])))
_UNIT_FAMILY = dict(_UNITS)
_NUM_ALT = r"\d+(?:\.\d+)?|[一二两三四五六七八九十百]+(?:点[一二三四五六七八九])?|半"
_CLAIM_RE = re.compile(rf"(?P<num>{_NUM_ALT})\s*(?P<unit>{_UNIT_ALT})")
_HALF_RE = re.compile(r"(?P<n>[一二两三四五六七八九十\d])\s*个半")
# 「两个小时」里的量词「个」会把数字和单位隔开，不归一化就会漏抽（踩过的坑）
_GE_RE = re.compile(r"(?P<n>[一二两三四五六七八九十百\d]+)\s*个(?=(?:小时|钟头|分钟|星期|礼拜))")


def _normalize(text: str) -> str:
    """全角转半角，并折叠两种口语写法，避免数字被切碎。"""
    text = (text or "").translate(_FULLWIDTH)

    def repl(m: "re.Match[str]") -> str:
        base = cn_to_float(m.group("n"))
        return f"{base + 0.5:g}" if base is not None else m.group(0)

    def drop_counter(m: "re.Match[str]") -> str:
        raw = m.group("n")
        try:
            value = float(raw)
        except ValueError:
            value = cn_to_float(raw)
        return f"{value:g}" if value is not None else raw

    return _GE_RE.sub(drop_counter, _HALF_RE.sub(repl, text))


class Claim:
    """一条「数字 + 单位」断言。"""

    __slots__ = ("raw", "value", "unit", "family", "start", "end", "status", "advice")

    def __init__(self, raw: str, value: float, unit: str, family: str, start: int, end: int):
        self.raw = raw
        self.value = value
        self.unit = unit
        self.family = family
        self.start = start
        self.end = end
        self.status = "unsupported"
        self.advice = False

    def as_dict(self) -> Dict[str, object]:
        return {
            "raw": self.raw,
            "value": round(self.value, 2),
            "unit": self.unit,
            "family": self.family,
            "status": self.status,
            "advice": self.advice,
        }

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<Claim {self.raw} {self.value}{self.unit}/{self.family} {self.status}>"


def extract_claims(text: str) -> List[Claim]:
    """抽出所有数字断言；序号（第 2 天）与无单位数字不计。"""
    norm = _normalize(text)
    claims: List[Claim] = []
    for m in _CLAIM_RE.finditer(norm):
        start, end = m.start(), m.end()
        # 序数跳过：第 2 天、第 3 站（中间可能夹空格）
        j = start - 1
        while j >= 0 and norm[j] in " \t\r\n\u3000":
            j -= 1
        if j >= 0 and norm[j] == "第":
            continue
        raw = m.group(0)
        num_text = m.group("num")
        value = cn_to_float(num_text)
        if value is None:
            try:
                value = float(num_text)
            except ValueError:
                continue
        unit = m.group("unit")
        claims.append(Claim(raw, value, unit, _UNIT_FAMILY.get(unit, unit), start, end))
    return claims


# ---------------------------------------------------------------- 原文索引
def index_text(text: str) -> set:
    """把一段原文压成 {(数值, 单位族)} 集合，便于 O(1) 回查。"""
    out = set()
    for c in extract_claims(text):
        out.add((round(c.value, 2), c.family))
    return out


def index_texts(texts: Iterable[str]) -> set:
    out = set()
    for t in texts:
        if t:
            out |= index_text(t)
    return out


def _has(index: set, value: float, family: str, tol: float = 0.01) -> bool:
    if not index:
        return False
    target = round(value, 2)
    if (target, family) in index:
        return True
    if tol <= 0:
        return False
    # 容差匹配：1.6666 → 1.67 这类舍入差异
    return any(abs(v - target) <= tol and f == family for v, f in index)


def _supported(index: set, value: float, family: str) -> bool:
    if _has(index, value, family):
        return True
    # 唯一允许的换算：分钟 ↔ 小时
    if family == "分钟" and _has(index, value / 60.0, "小时", tol=0.06):
        return True
    if family == "小时" and _has(index, value * 60.0, "分钟", tol=0.6):
        return True
    return False


# ---------------------------------------------------------------- 语料
_CORPUS_INDEX: Optional[set] = None


def corpus_paths(root: Path = BASE_DIR) -> List[Path]:
    paths: List[Path] = []
    for name in ("travel_guide.txt", "foreign_guide.txt"):
        p = root / "GraphRAG" / "tourist_graphrag" / "input" / name
        if p.exists():
            paths.append(p)
    mm = root / "vlm" / "result_markdown"
    if mm.exists():
        paths.extend(sorted(mm.rglob("*.md")))
    return paths


def load_corpus(root: Path = BASE_DIR) -> List[str]:
    """读入全部原文（约 2~3MB），返回文本列表。"""
    texts: List[str] = []
    for p in corpus_paths(root):
        try:
            texts.append(p.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
    return texts


def corpus_index(root: Path = BASE_DIR) -> set:
    """原文索引，进程内只建一次。"""
    global _CORPUS_INDEX
    if _CORPUS_INDEX is None:
        _CORPUS_INDEX = index_texts(load_corpus(root))
    return _CORPUS_INDEX


# ---------------------------------------------------------------- 主判定
# 建议语境词：出现在断言附近时，这条数字更像「玩两天更从容」的建议，而非事实
ADVICE_WORDS = (
    "建议", "推荐", "可以", "够用", "足够", "够", "适合", "安排", "最好", "不妨",
    "从容", "差不多", "为宜", "之内", "以内",
)
# 「我查了两次」「再试一次」是过程叙述，不是关于世界的事实断言。
# 把它算成未接地会冤枉模型，也会让报告里出现莫名其妙的失败。
NARRATION_RE = re.compile(r"(我|我们|已|又|再|查|试|调用|重试|检索)")
ADVICE_WINDOW = 14


def verify(
    answer: str,
    contexts: Sequence[str] = (),
    use_corpus: bool = True,
    root: Path = BASE_DIR,
) -> Dict[str, object]:
    """校验一条答案的数字断言。

    出处口径：**有检索上下文就只认上下文**。模型只能依据它看到的东西作答，
    语料里别处出现过的数字不算这条答案的出处（否则整个语料库就是一个大池子，
    任何数字都能找到巧合，接地校验会形同虚设）。
    只有当本轮没有任何检索上下文（例如直接拒答、或走了不走检索的分支）时，
    才退回全量语料兜底，并在明细里标记为 source。

    建议型数字：`建议玩两天` 这类是主观建议，不是事实断言，附近出现建议语
    时标 advice=True 且不计入失败；`ok` 只反映事实型断言。

    返回：
        ok          bool，事实型断言全部有出处
        strict_ok   bool，连建议型断言也都有出处
        total       int，断言的数字条数
        unsupported int，无出处的事实型条数
        advice      int，无出处的建议型条数
        claims      list，逐条明细（status: context / source / unsupported）
        note        str，给人看的结论
    """
    claims = extract_claims(answer or "")
    ctx_index = index_texts(contexts or [])
    src_index = corpus_index(root) if (use_corpus and not ctx_index) else set()
    norm = _normalize(answer or "")

    bad: List[Claim] = []
    advice_bad: List[Claim] = []
    for c in claims:
        if _supported(ctx_index, c.value, c.family):
            c.status = "context"
            continue
        if src_index and _supported(src_index, c.value, c.family):
            c.status = "source"
            continue
        c.status = "unsupported"
        window = norm[max(0, c.start - ADVICE_WINDOW) : c.end + ADVICE_WINDOW]
        if c.family == "次" and NARRATION_RE.search(window):
            c.status = "narration"   # 过程叙述：保留明细，但不计入失败分母
            continue
        c.advice = any(w in window for w in ADVICE_WORDS)
        (advice_bad if c.advice else bad).append(c)

    total = len([c for c in claims if c.status != "narration"])
    # 区间两端共享语境：「7～10天」里 7 旁边有「建议」，10 也应算建议型
    for left, right in zip(claims, claims[1:]):
        if left.status != "unsupported" or right.status != "unsupported":
            continue
        if 0 <= right.start - left.end <= 2 and (left.advice or right.advice):
            left.advice = right.advice = True
    bad = [c for c in claims if c.status == "unsupported" and not c.advice]
    advice_bad = [c for c in claims if c.status == "unsupported" and c.advice]

    if total == 0:
        note = "答案不含可校验的数字断言（规则层之外无额外约束）"
    elif bad:
        note = "原文未出现的数字：" + "、".join(c.raw.strip() for c in bad[:5])
        if advice_bad:
            note += f"（另有 {len(advice_bad)} 条建议型数字）"
    elif advice_bad:
        note = f"{total} 条中 {len(advice_bad)} 条建议型数字原文未出现，事实型均有出处"
    else:
        note = f"{total} 条数字断言均有原文支撑"

    return {
        "ok": not bad,
        "strict_ok": not bad and not advice_bad,
        "total": total,
        "unsupported": len(bad),
        "advice": len(advice_bad),
        "claims": [c.as_dict() for c in claims],
        "note": note,
    }


def brief(res: Dict[str, object]) -> str:
    """一行摘要，便于写进 trace 与报告。"""
    total = int(res["total"])
    if total == 0:
        return "L1 无数字断言"
    bad = int(res["unsupported"])
    advice = int(res.get("advice") or 0)
    factual = total - advice
    if bad:
        return f"L1 事实型 {factual - bad}/{factual} 有出处（{res['note']}）"
    tail = f"，另 {advice} 条建议型未接地" if advice else ""
    return f"L1 事实型 {factual}/{factual} 有出处{tail}"


# ---------------------------------------------------------------- 自测
_SELFTEST = [
    (
        "笔记 5.2 的原例：规则全过、语法通顺，但 2% 是编的",
        "退款不收取任何手续费，7 个工作日内原路退回。需要注意可能产生 2% 的渠道服务费。",
        "退款不收取任何手续费，7 个工作日内原路退回至原支付账户。",
        False,
    ),
    (
        "单位换算：原文 90 分钟，答案 1.5 小时，应通过",
        "从大理坐大巴到双廊约 1.5 小时。",
        "大理到双廊的大巴车程约 90 分钟，票价 30 元。",
        True,
    ),
    (
        "单位不等价：原文 7 个工作日，答案 7 天，应判失败",
        "退款 7 天内到账。",
        "退款 7 个工作日内到账。",
        False,
    ),
    (
        "序数不是断言：第 2 天不该被判成幻觉",
        "第 2 天建议去洱海环湖，傍晚回古城。",
        "第一天抵达大理古城，第二天环洱海。",
        True,
    ),
    (
        "门票价格是原文没有的，应判失败",
        "古城维护费 60 元，学生半价。",
        "进入古城需要缴纳古城维护费，学生凭证件可优惠。",
        False,
    ),
    (
        "建议型数字不算幻觉：建议玩两天，原文没有天数也不判失败",
        "西湖一天够玩精华，想把周边也走完建议安排两天更从容。",
        "西湖景区范围很大，包含断桥残雪、苏堤、白堤、雷峰塔等景点。",
        True,
    ),
]


def selftest() -> int:
    print("接地校验自测（L1）")
    print("-" * 62)
    failed = 0
    for title, answer, context, expect_ok in _SELFTEST:
        res = verify(answer, [context], use_corpus=False)
        flag = "PASS" if res["ok"] == expect_ok else "FAIL"
        if res["ok"] != expect_ok:
            failed += 1
        print(f"[{flag}] {title}")
        print(f"       {brief(res)}")

    # 建议型那条：事实型通过，但严格口径应当仍为 False
    advice_case = verify(_SELFTEST[-1][1], [_SELFTEST[-1][2]], use_corpus=False)
    strict_ok = advice_case["strict_ok"] is False and advice_case["advice"] >= 1
    print(f"[{'PASS' if strict_ok else 'FAIL'}] 建议型数字在严格口径下仍记为未接地（advisory 不掩盖事实缺失）")
    if not strict_ok:
        failed += 1

    print("-" * 62)
    total_cases = len(_SELFTEST) + 1
    print(f"结果: {total_cases - failed}/{total_cases} 符合预期")
    return 0 if failed == 0 else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="L1 接地校验：数字断言回查原文")
    ap.add_argument("--selftest", action="store_true", help="跑内置用例")
    ap.add_argument("--answer-file", help="答案文本文件")
    ap.add_argument("--context-file", action="append", default=[], help="上下文文件，可多次给")
    ap.add_argument("--no-corpus", action="store_true", help="不查全量语料，只比对上下文")
    args = ap.parse_args(argv)

    if args.selftest or not args.answer_file:
        return selftest()

    answer = Path(args.answer_file).read_text(encoding="utf-8", errors="ignore")
    contexts = [Path(p).read_text(encoding="utf-8", errors="ignore") for p in args.context_file]
    res = verify(answer, contexts, use_corpus=not args.no_corpus)
    print(brief(res))
    for c in res["claims"]:
        print(f"  [{c['status']:11s}] {c['value']}{c['unit']}  ({c['raw'].strip()})")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
