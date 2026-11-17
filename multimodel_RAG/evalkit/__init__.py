# -*- coding: utf-8 -*-
"""evalkit —— 给这套旅游 RAG 系统造一个「便宜、可执行、不靠人嘴说」的裁判。

模块分工：
    grounding.py  L1 接地校验：答案里的数字逐条回查原文（零 API 成本）
    trace.py      trace 落盘 + 行为信号（追问率、点踩、拒答率、接地失败率）
    run_eval.py   golden set 跑批：路由 + L0 规则 + L1 接地，出报告

设计口径见项目根目录《闭环对照.md》与《Agent 闭环实战笔记》。
"""
