#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把 graphrag 的 DeepSeek 兼容补丁打到 site-packages 里（幂等）。

背景
----
DeepSeek 的 OpenAI 兼容接口不支持 response_format={"type":"json_schema"}，
只支持 {"type":"json_object"}。graphrag 2.7.0 在生成社区报告时会把 pydantic 模型
直接当作 response_format 传下去，DeepSeek 会返回
    "This response_format type is unavailable now"
而且 litellm 会按 retry_strategy 重试 10 次（指数退避），表现为「卡死」而非报错。

补丁做的事
----------
在 LiteLLMChatModel.achat() 里，把 pydantic 类形式的 response_format 换成
{"type":"json_object"} 再发出去，但**保留原 pydantic 模型用于解析返回的 JSON**。
这样既绕过 DeepSeek 的限制，又不影响 graphrag 的类型化解析。

为什么用「整文件覆盖」而不是文本替换
------------------------------------
文本 patch 依赖上游代码的精确字符串，graphrag 一升级就会静默失配。
这里用整文件覆盖 + 版本白名单：版本不符直接拒绝执行，宁可失败也不产生半成品。

用法
----
    python patches/apply_patches.py            # 打补丁
    python patches/apply_patches.py --check    # 只检查是否已打，不改文件
    python patches/apply_patches.py --revert   # 从 .orig 备份还原

退出码：0 成功/已是目标状态；1 失败
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# 只允许打在这些版本上（改 graphrag 版本时需重新核对补丁内容）
SUPPORTED_VERSIONS = {"2.7.0"}

PATCH_DIR = Path(__file__).resolve().parent / "patched_files"
REL_TARGET = Path("language_model/providers/litellm/chat_model.py")

# 补丁生效的标志性代码
MARKER = 'api_kwargs["response_format"] = {"type": "json_object"}'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_graphrag_dir() -> Path:
    """返回已安装的 graphrag 包目录（.../site-packages/graphrag）。"""
    try:
        import graphrag
    except ImportError:
        print("[FAIL] 当前环境没有装 graphrag，请先 pip install -r requirements.lock.txt")
        sys.exit(1)

    return Path(graphrag.__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查，不改文件")
    ap.add_argument("--revert", action="store_true", help="从 .orig 备份还原")
    args = ap.parse_args()

    # 1) 版本闸门
    try:
        installed = version("graphrag")
    except PackageNotFoundError:
        print("[FAIL] 未检测到 graphrag 包")
        return 1

    print(f"graphrag 版本: {installed}")
    if installed not in SUPPORTED_VERSIONS:
        print(
            f"[FAIL] 该补丁只针对 graphrag {sorted(SUPPORTED_VERSIONS)}，当前 {installed}。\n"
            f"       升级后需重新核对 chat_model.achat() 是否仍把 pydantic 模型塞进 "
            f"response_format，再更新 patches/patched_files/ 下的文件。"
        )
        return 1

    # 2) 定位目标文件
    pkg_dir = find_graphrag_dir()
    target = pkg_dir / REL_TARGET
    source = PATCH_DIR / "graphrag" / REL_TARGET

    if not source.is_file():
        print(f"[FAIL] 补丁源文件缺失: {source}")
        return 1
    if not target.is_file():
        print(f"[FAIL] 目标文件不存在: {target}")
        return 1

    backup = target.with_suffix(".py.orig")

    # 3) 还原模式
    if args.revert:
        if not backup.is_file():
            print(f"[FAIL] 没有备份文件，无法还原: {backup}")
            return 1
        shutil.copy2(backup, target)
        print(f"[OK] 已还原为原始文件: {target}")
        return 0

    # 4) 判断当前状态
    src_hash, tgt_hash = sha256(source), sha256(target)
    patched = MARKER in target.read_text(encoding="utf-8", errors="ignore")

    if args.check:
        print(f"[{'OK' if patched else 'FAIL'}] 补丁状态: {'已打' if patched else '未打'}")
        print(f"       文件内容与归档一致: {src_hash == tgt_hash}")
        return 0 if patched else 1

    if src_hash == tgt_hash:
        print("[OK] 目标文件与补丁归档完全一致，无需重复打补丁")
        return 0

    # 5) 首次打补丁前备份原文件（只备份一次，避免用已打补丁的文件覆盖真备份）
    if not backup.is_file():
        shutil.copy2(target, backup)
        print(f"[OK] 已备份原始文件 -> {backup.name}")
    else:
        print(f"[--] 备份已存在，保留原备份: {backup.name}")

    # 6) 覆盖
    shutil.copy2(source, target)

    # 7) 校验
    if sha256(target) != src_hash:
        print("[FAIL] 覆盖后校验不一致")
        return 1

    print(f"[OK] 补丁已打入: {target}")
    print("     验证：python scripts/selfcheck.py --offline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
