# LangGraph + Agentic 多模态 RAG 旅游咨询系统

单 Agent 调 7 工具的多模态 RAG 旅游问答：结构化目录 + FAISS 向量库 + GraphRAG 知识图谱 + 多模态文档库四路知识，回答中的关键数字可回溯原文条目。

项目代码与完整说明在 **[`multimodel_RAG/`](./multimodel_RAG)**：

- [项目总览 README](./multimodel_RAG/README.md)
- [运行手册（环境 / 启动 / 排错）](./multimodel_RAG/README_运行手册.md)
- [第 2 周 Agentic 改造 ADR（架构决策记录）](./multimodel_RAG/第2周_Agentic改造ADR.md)

## 速览

| 项 | 内容 |
|---|---|
| 执行结构 | LangChain 1.x `create_agent` + LangGraph：单 Agent、7 工具、3 个中间件、HITL、`AsyncSqliteSaver` 断点 |
| 知识源 | 大陆结构化目录 804 条 / 主向量库 4,824 块 / GraphRAG 890 社区 / 港澳台多模态库 363 块 |
| 多租户 | `thread_id = f"{user_id}:{session_id}"` |
| 评测（24 条 golden） | 路由 24/24，端到端 21/24（87.5%），平均 1.04 轮 / 5,371 token / 5.2s |
| 入口 | `System_Agent.py`（CLI，`run.bat`） / `server.py` + `web/`（Vue 3 + FastAPI SSE，`start_web.bat`） |
