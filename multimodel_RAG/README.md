# 多模态 Agentic RAG 旅游咨询智能系统

基于 **LangChain 1.x `create_agent` + LangGraph** 的中国旅游问答智能体。一个模型在 ReAct 循环里自主调用 7 个工具，连接「结构化目录 + FAISS 向量库 + GraphRAG 知识图谱 + 多模态文档库」四路知识，回答中的关键数字可回溯到原文条目。

> 第 2 周把原先「路由节点 + 三套固定子图」重构成「单 Agent + 工具 + 中间件」——产品形态不变，只改执行结构。
> 改造动机、完整调用链与验收数据见 [`第2周_Agentic改造ADR.md`](./第2周_Agentic改造ADR.md)。

## 架构

```
用户提问
   │
   ▼
┌────────────────────────────── LangGraph ──────────────────────────────┐
│  create_agent("travel_agent")                                          │
│                                                                         │
│  before_model ──► ContextBudget（超 16000 字符折叠旧消息）               │
│        │                                                                │
│        ▼                                                                │
│  model (deepseek-chat, tool calling)  ◄── 自己决定调哪个工具、调几次     │
│        │                                                                │
│        ▼                                                                │
│  wrap_tool_call ──► ToolGuard（参数归一 / 轮次预算 / 错误分级 / 截断）    │
│        │                                                                │
│   7 个工具：search_places · get_place_detail · graph_search ·           │
│            search_multimodal · check_constraints ·                      │
│            get_user_preference · remember_preference                    │
│        │                                                                │
│  before_model ──► FailureBudget（硬失败累计 3 次 → 降级为说明失败步骤）   │
│  [可选] HumanInTheLoopMiddleware（写记忆前人工确认，AGENTIC_HITL=1）      │
│        │                                                                │
│  AsyncSqliteSaver（logs/agent_state.db，按 thread_id 断点）              │
└─────────────────────────────────────────────────────────────────────────┘
```

图里没有「路由节点」。三条展示通道 `rag_agent` / `graphrag_agent` / `multi_model_agent` 是**工具调用的副产物**：每个工具在 `TOOL_ROUTE` 声明所属通道，多跳时按优先级 `search_places(1) < search_multimodal(2) < graph_search(3)` 取最高。例如先查主库再查图谱，前端徽章会显示 `graphrag_agent`。

### 7 个工具

一个工具 = 一次「模型可能需要独立决定」的动作；重试、格式化、连接管理不设工具，归中间件。

| 工具 | 作用 | 约束 / 数据 |
|---|---|---|
| `search_places(query, city="", top_k=5)` | 大陆主库相似度检索，返回 `p:<item_id>` | FAISS 4,824 条；相关性下限 `MIN_SCORE=0.50`；无命中返回 `code=NO_HIT` + hint |
| `get_place_detail(place_id)` | 按 id 取原文 | `p:` 走 CSV 单字段全文（item_id 取模反解）；`m:` 走多模态 docstore |
| `graph_search(query)` | GraphRAG `global_search`，返回社区报告摘要 | 580 文本单元 / 4,414 实体 / 7,510 关系 / 890 社区；180s 超时；每轮最多 1 次 |
| `search_multimodal(query, top_k=5)` | 港澳台攻略文档检索 | FAISS 363 条（VLM/OCR 解析后的 markdown） |
| `check_constraints(plan)` | 行程硬约束校验 | 10 类校验码：`DAYS_MISSING` / `DAYS_TOO_LONG` / `DEST_MISSING` / `HMT_SOURCE` / `COVERAGE_GAP` / `TOO_MANY_CITIES` / `BUDGET_TIGHT` / `BUDGET_MISSING` / `DOC_REQUIRED` / `PACE_TOO_DENSE` |
| `get_user_preference()` | 读长期偏好 | `logs/preferences.json`，6 键 |
| `remember_preference(key, value)` | 写长期偏好（开启 HITL 时需人工确认） | 同上；`os.replace` 原子写入 |

### 中间件

| 中间件 | 钩子 | 做什么 | 关键参数 |
|---|---|---|---|
| `ToolGuard` | `wrap_tool_call` | 参数归一（query 截 120 字、top_k 夹到 1~8、`place_id` 必须 `p:`/`m:` 前缀）；`graph_search` 每轮限一次；异常转 `ToolMessage(status="error", content=json)`；单条结果截断 | `MAX_TOOL_CHARS=4000` |
| `ContextBudget` | `before_model` | 上下文超预算时把旧工具结果折到 200 字、旧回答折到 800 字（**同 id `model_copy` 覆盖，不删消息**，保住 `tool_call` 配对） | `CONTEXT_CHAR_BUDGET=16000`、`KEEP_RECENT_TOOLS=3` |
| `FailureBudget` | `before_model` | 累计硬失败 3 次后注入 `SystemMessage`，要求停止调工具并说明失败步骤；`state.degraded` 防重复 | `MAX_FAILURES=3` |
| `HumanInTheLoopMiddleware` | 断点 | 仅拦截 `remember_preference`（检索只读不打断）；三种决策 approve / edit / reject | `AGENTIC_HITL=1` 开启 |

### 拒答是一等公民

- **相关性阈值 0.50**：实测 相关命中 0.58~0.76 ｜ 邻近城市误命中（问深圳召回香港）0.48 ｜ 无关 0.40 ｜ 代码类 0.12。0.50 切在邻近城市与无关之间
- **软未命中 vs 硬失败**：`NO_HIT`（工具正常、知识库没这条）**不计入**失败预算；`HARD_ERRORS`（`GRAPH_ERROR` / `RETRIEVAL_ERROR` / `TIMEOUT` / `TOOL_EXEC_ERROR` / `BAD_ID` / `BAD_KEY` / `BAD_VALUE` / `EMPTY_QUERY` / `GRAPH_BUDGET`）才计入
- `system prompt` 明确拒答政策：与旅游无关、境外目的地、知识库缺口都直接说明，不用常识补，不拿邻近城市顶替

### 状态与断点

- `AsyncSqliteSaver`（`aiosqlite`）+ `logs/agent_state.db`，会话按 `thread_id` 持久化
- `thread_id = f"{user_id}:{session_id}"`：同 `session_id` 不同 `user_id` 互相不可见（多租户隔离）
- 清空会话：CLI 输入 `reset`，或 `POST /api/reset` / 网页「新会话」；本质是删掉 SQLite 里该 thread 的检查点
- HITL 恢复：`POST /api/resume`，载荷 `{"user_id","session_id","decisions":[...]}`

## 数据规模

| 知识源 | 规模 | 说明 |
|---|---|---|
| 结构化目录 `datasets/travel_guide.csv` | 804 行 × 6 字段 / 437 个目的地 | 字段：交通安排 / 住宿推荐 / 必打卡景点 / 美食推荐 / 实用小贴士 / 旅行感悟 |
| 主向量库 `faiss_index/` | 4,824 条（= 804×6，一字段一文档） | `text-embedding-v3`，1024 维；`item_id = 行号 + 804 × 字段序号`，命中后取模反解回原文 |
| 多模态向量库 `vlm/result_markdown/` | 363 条 | 港澳台攻略 PDF → markdown → 向量 |
| GraphRAG 索引 `GraphRAG/tourist_graphrag/output/` | 580 文本单元 / 4,414 实体 / 7,510 关系 / 890 社区报告 | 2 篇文档，chunk 1200 / overlap 100，索引 47MB |

> 数据文件与索引（`datasets/`、`faiss_index/`、`GraphRAG/.../output|cache`）体积较大或可重建，**未纳入仓库**；重建步骤见 [`README_运行手册.md`](./README_运行手册.md)。

## 技术栈

| 类别 | 技术 | 说明 |
|---|---|---|
| Agent 编排 | LangChain 1.x + LangGraph | `create_agent`、middleware 三钩子、`Command(resume=...)`、checkpointer |
| LLM | DeepSeek `deepseek-chat` | 工具调用、对话生成；GraphRAG 生成 |
| Embedding | DashScope `text-embedding-v3` | 主库 / 多模态库 / GraphRAG 共用（1024 维） |
| 向量检索 | FAISS（faiss-cpu） | 主库 + 多模态库 |
| 知识图谱 | GraphRAG 2.7.0 | 实体/关系抽取、社区聚类与报告、global_search |
| 多模态解析 | olmOCR-7B + vLLM；Tesseract + Unstructured | 两条 PDF 解析管线对比后选 VLM 管线 |
| 状态持久化 | AsyncSqliteSaver + aiosqlite | `langgraph-checkpoint-sqlite==3.1.3`、`aiosqlite==0.22.1` |
| Web 服务 | FastAPI + SSE | `/api/chat` `/api/resume` `/api/reset` `/api/meta` `/api/behavior` 等 |
| 前端 | Vue 3 + Vite | 构建产物 `web/dist`，由 FastAPI 直接托管 |
| 评估 | 自研 evalkit | L0 规则 + L1 数字接地 + 路由命中 + 行为信号 |

## 目录结构

```
multimodel_RAG/
├── agentic/                     # 执行层（当前架构）
│   ├── agent.py                 #   build_agent / ask_stream / resume / shutdown / checkpointer
│   ├── tools.py                 #   7 个工具 + TOOL_ROUTE / RETRIEVAL_TOOLS
│   ├── middleware.py            #   ToolGuard / ContextBudget / FailureBudget
│   ├── state.py                 #   AgenticState / AgentContext / RunContext(contextvar)
│   ├── catalog.py               #   CSV 目录层：item_id 反解、目的地识别、港澳台判定
│   └── stores.py                #   FAISS / GraphRAG / docstore 懒加载
├── system_core.py               # 兼容层：名称转发到 agentic/，不再有编排逻辑
├── System_Agent.py              # CLI 入口（run.bat）
├── server.py                    # FastAPI + SSE 后端（start_web.bat）
├── web/                         # Vue 3 前端（src/ 源码 + dist/ 构建产物）
├── evalkit/                     # 评估：24 条 golden、L0/L1 判定、trace、行为信号
├── scripts/
│   ├── agentic_selfcheck.py     #   35 项离线自检（工具契约/中间件/多租户/HITL）
│   ├── selfcheck.py             #   环境自检（依赖/索引/Key/余额）
│   ├── regression.py            #   4 条快速回归（只看路由）
│   ├── measure_agentic.py       #   抽样量轮次/token/耗时
│   └── draw_graphs.py           #   按需画图（不再进启动路径）
├── GraphRAG/ Naive_RAG/ vlm/ pure_ocr/   # 索引构建与旧管线代码（保留作数据构建参考）
├── patches/                     # GraphRAG 的 DeepSeek 适配补丁
├── bootstrap.bat                # 一键重建 .venv312 + 依赖 + 补丁 + 自检
├── requirements.lock.txt        # 实际跑通的精确版本（重建用这个）
├── README_运行手册.md            # 环境要求 / 启动 / 报错对照 / 运维动作
├── 第2周_Agentic改造ADR.md       # 架构决策记录（问题 / 备选 / 选择 / 指标）
└── 数据层剖析.md / 验收记录.md / eval_report.md ...
```

## 快速开始

环境要求：Windows 10/11、**Python 3.12.x**（3.13+ 装不上 graphrag 2.7.0）、可访问 `api.deepseek.com` 与 `dashscope.aliyuncs.com`。

1. 在项目根创建 `.env`：

```
DEEPSEEK_API_KEY=sk-xxxxxxxx
QWEN_API_KEY=sk-xxxxxxxx
```

2. 双击 `bootstrap.bat`（建 `.venv312` → 按锁文件装 185 个包 → 打 graphrag 补丁 → 自检），约 5~15 分钟
3. 启动：

| 入口 | 启动方式 | 地址 |
|---|---|---|
| 网页界面（推荐） | 双击 `start_web.bat` | http://127.0.0.1:8000 |
| 终端问答 | 双击 `run.bat` | 提示符输入问题，`reset` 清会话，`exit` 退出 |

更多（索引重建、报错对照、运维动作）见 [`README_运行手册.md`](./README_运行手册.md)。

## 评测

24 条人工标注 golden（事实型 / 归纳型 / 港澳台 / 应拒答），L0 规则 + L1 数字接地 + 路由命中；同一知识库指纹下改造前后对比：

| 指标 | 改造前（路由 + 三子图） | 改造后（单 Agent + 7 工具） |
|---|---|---|
| 路由准确率 | 24/24 | **24/24** |
| L0 规则 | 21/24 | **24/24** |
| L1 接地 | 11/12 | 12/15 |
| 整体通过 | 20/24 | **21/24（87.5%）** |
| 平均轮次 | — | **1.04** |
| 平均 token / 题 | — | **5,371** |
| 平均耗时 / 题 | — | **5.2s** |
| 冷启动 | 48~57s | **8.4s** |

> L0 的 +3 里 2 条来自判定口径修正（语义正确拒答开始计命中、过程叙述不计入接地分母），1 条来自模型行为变化（g-017 台岛 10 天幻觉题通过）。端到端 87.5% 为评测集口径，不是线上指标。剩余 3 条失败为行程建议偏差（g-002 / g-008 / g-012），不是幻觉。

复现：

```bash
.venv312\Scripts\python.exe scripts/agentic_selfcheck.py    # 35 项离线自检，不花钱
.venv312\Scripts\python.exe -m evalkit.run_eval            # 24 条 golden 全量（约 ¥1）
.venv312\Scripts\python.exe -m evalkit.run_eval --replay   # 回放上一轮结果重算，不花钱
```

## 已知限制

1. 图谱题偏慢：单题约 25s / 9.5k token（global_search 多级摘要）
2. `check_constraints` 已作为工具提供，但「先校验再出行程」靠 system prompt 约束，不是硬门槛
3. HITL 只有后端 `/api/resume` 接口，前端暂无 approve / edit / reject 按钮
4. 索引是离线构建的，不随 CSV 自动更新；重建 GraphRAG 约 30 分钟 / ¥6.7（保留 `cache/` 可省）
5. 评估只到 L0 规则 + L1 数字接地，L2 语义 judge 未纳入
