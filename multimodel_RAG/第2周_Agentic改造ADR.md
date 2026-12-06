# 第 2 周 · Agentic 改造 ADR（多模态 RAG 旅游问答）

> 对应方案：《week2-改造方案与调用链.md》。
> 原则：**不改产品形态，只改执行结构**。界面、入口、回答风格都保持原样；
> 改的是「下一步做什么由谁决定」。

## 0. 结论

| 维度 | 改造前（三套固定管线 + 前置路由） | 改造后（单 Agent + 工具） |
|---|---|---|
| 控制流 | 路由 LLM 先分类 → 每个 agent 内部写死「检索→评分→改写→生成」 | 模型按 `tool_calls` 决定查什么、查几次、何时停 |
| 检索 | 3 个 `retriever_tool`，每个 agent 只绑定 1 个 | 7 个工具，一个智能体全部可见 |
| 失败处理 | 评分判 no 就改写，最多 2 次；失败无降级 | 错误原文回灌，模型自修；连续 3 次失败 → 降级为「明确说查不到」 |
| 状态 | 进程内 `messages_list`，重启即丢 | SQLite checkpointer，`thread_id = user:session`，可断点续跑 |
| 横切逻辑 | 散在三个 agent 的节点里 | 中间件三个钩子，主循环不动 |
| 人工介入 | 无 | HITL：approve / edit / reject（默认关闭，仅拦「写记忆」） |
| 可解释性 | 只有最终答案 | 每次调用都有 trace：工具链、轮次、token、错误码 |
| 冷启动 | 约 48~57 秒（要构建 3 张图 + 渲染 4 张 PNG） | **8.4 秒**（不再 import 绘图，不再重复加载索引） |

一句话：**改完之后，路由不再是「先分类」，而是「模型实际调了哪个工具」的副产物。**

---

## 1. 工具怎么切

标准：一个工具 = 一次「模型可能需要独立决定」的动作。太粗没决策空间，太细浪费上下文。

| 工具 | 签名 | 为什么单独成工具 |
|---|---|---|
| `search_places` | `(query, city="", top_k=5) -> hits[]` | 主检索。只回 280 字节选 + `place_id`，把「要不要看全文」的决定权交给模型 |
| `get_place_detail` | `(place_id) -> {text, siblings}` | 两段式检索的第二步。检索只给摘要，详情按需取 —— 这是 token 的主要节省点 |
| `graph_search` | `(query) -> 社区报告摘要` | 图谱检索贵且慢，必须由模型判断「这题值不值得做全局归纳」，不能每题都跑 |
| `search_multimodal` | `(query, top_k=5) -> hits[]` | 港澳台/图文是独立索引、独立评分口径，不能和内陆混在一个池子里 |
| `check_constraints` | `(plan) -> violations[]` | 预算/天数/证件/覆盖范围是**硬规则**，不该让模型在 prompt 里心算 |
| `get_user_preference` | `() -> prefs` | 从记忆层读，不让模型猜「用户是不是带娃」 |
| `remember_preference` | `(key, value)` | 唯一有副作用的工具 → 唯一需要人工确认的工具 |

**没做成工具的**：索引加载、重试、结果格式化、路线规划模板。那些是基础设施或产品逻辑，不是模型的决策。

### 1.1 相关性阈值的改动（一个容易被忽略的质量点）

原管线用 `score_threshold=0.3`。实测分数分布：

| 查询 | 最高分 |
|---|---|
| 从大理坐大巴到双廊需要多久 | 0.76 |
| 从上海出发有哪些景点 | 0.58 |
| 香港有什么好玩的地方（主库） | **0.48（深圳）** |
| 冰岛看极光几月份最合适 | 0.40 |
| 帮我写一个 Python 快速排序脚本 | 0.12 |

0.3 会让「香港」在主库里命中深圳，模型拿着一堆邻近城市的内容硬答。
现改为 **0.50**：宁可回 `NO_HIT` 让模型明确拒答，也不拿错料。

---

## 2. 调用链（改造后，以「从上海出发有哪些景点」为例）

```mermaid
flowchart TD
    U[用户提问] --> A[Agent: model]
    A -->|tool_calls: search_places| T1[工具: 向量检索 4824 条]
    T1 -->|5 条摘要 + place_id| A
    A -->|tool_calls: graph_search| T2[工具: GraphRAG global_search]
    T2 -->|社区报告摘要| A
    A -->|tool_calls: get_place_detail p:499| T3[工具: 取原文]
    T3 -->|完整字段| A
    A -->|无 tool_calls| R[最终回答 + 来源 id]
    R --> G[L1 接地校验: 数字回查本轮证据]
    G --> TR[(logs/traces.jsonl)]
```

中间件挂在「model ↔ tools」之间，不在业务代码里：

```mermaid
flowchart LR
    M1[before_model: ContextBudget] --> M2[model]
    M2 --> M3[wrap_tool_call: ToolGuard]
    M3 --> M4[tools]
    M4 --> M5[before_model: FailureBudget]
```

实测这一题的链路是 `graph_search → search_places → search_places`，3 轮、24.9 秒、9.5k token。
**模型先做全局归纳，再补本地细节** —— 这是旧管线做不到的：旧 `rag_agent` 不会主动升级到图谱。

---

## 3. 中间件的三个钩子

| 中间件 | 钩子 | 管什么 | 边界（为什么不放别处） |
|---|---|---|---|
| `ToolGuard` | `wrap_tool_call` | 参数规范化（top_k 夹到 8、query 截到 120 字）、非法 `place_id` 直接拒、`graph_search` 一轮最多一次、结果超 4k 字截断、异常转成 `{code, message, hint}` | 策略不是工具的能力。策略会变，工具不该跟着改 |
| `ContextBudget` | `before_model` | 超 16k 字时折叠旧工具结果（200 字）与旧回答（800 字） | 只折叠、不删除：删掉 `ToolMessage` 会拆散 tool_call 配对，接口直接 400 |
| `FailureBudget` | `before_model` | 连续 3 次硬失败 → 注入系统提示，禁止再调工具，要求明确说明失败步骤 | 不抛异常（用户要的是「查不到」这个答案），也不静默重试（同样错误重试 3 次只是多烧 3 倍钱） |

错误码分两类，这是「失败预算」不误伤的关键：

- **硬失败**：`TOOL_EXEC_ERROR`、`RETRIEVAL_ERROR`、`GRAPH_ERROR`、`TIMEOUT`、`BAD_ID`、`GRAPH_BUDGET`
- **软未命中**：`NO_HIT` —— 知识库没覆盖是正常结果，连问三个查不到的地方不该触发降级

> 错误原文必须回灌，不能换一句「查询失败」。Agent 的自我修正能力来自错误信息的保真度。

---

## 4. 状态与断点

- 检查点：`logs/agent_state.db`（SQLite，`langgraph-checkpoint-sqlite`）
- `thread_id = f"{user_id}:{session_id}"` —— **必须带 user_id**。只用 session_id 会让 A 用户的状态串到 B 用户头上，这是多租户最经典的线上事故。实测已隔离：同一 session 不同 user 互不可见。
- 两种调用模式：
  - 给了 `thread_id`：只送本轮最后一条用户消息，历史由 checkpointer 负责（增量，避免 `add_messages` 重复追加）
  - 没给：一次性 thread + 完整 history（兼容旧调用方与评估）
- CLI 现在也走 checkpointer：Ctrl+C 重开后 `reset` 才清，`exit` 退出不清。

### 4.1 踩到的坑

| 坑 | 现象 | 解法 |
|---|---|---|
| 同步 `SqliteSaver` 配异步图 | `NotImplementedError: does not support async methods` | 异步路径改 `AsyncSqliteSaver` + `aiosqlite`，按事件循环缓存连接 |
| aiosqlite 工作线程不是 daemon | 报告打印完、进程不退（批处理挂 20 分钟） | 结束前 `await system_core.shutdown()` 关连接 |
| HITL 恢复载荷 | `list indices must be integers` | batched 模式要 `Command(resume={"decisions": [...]})`，不是裸 list |

---

## 5. HITL：只拦「有副作用」的动作

`AGENTIC_HITL=1` 时启用 `HumanInTheLoopMiddleware`，`interrupt_on={"remember_preference": approve/edit/reject}`。

为什么不是每次检索都确认：检索是只读的，每次都点确认会把 Agent 变成橡皮图章，用户三天就关掉。
写记忆不同——它会改变下一次会话的行为，值得一次人工闸门。

接口：

```
POST /api/chat          → SSE 里出现 {"type":"interrupt", "value": {"action_requests": [...]}}
POST /api/resume        → {"user_id","session_id","decisions":[{"type":"approve"}]}
```

默认关闭，评估与日常问答不受影响。

---

## 6. 验收

### 6.1 质量（同一 24 条 golden set，同一知识库指纹）

| 维度 | 改造前 | 改造后 | 说明 |
|---|---|---|---|
| 路由 | 24/24 | **24/24** | 路由由工具反推，仍与预期通道一致 |
| L0 规则 | 21/24 | **24/24** | 修掉了「正确拒答被判失败」：`我只回答旅游相关问题/帮不上忙` 现在算拒答 |
| L1 接地 | 11/12 | **12/15** | 分母 +3：改造后答案里的数字更多，被校验的断言多了 25% |
| 整体 | 20/24 | **21/24** | +1；且失败项性质变了（见 6.3） |

### 6.2 决策成本（9 条分层抽样，`scripts/measure_agentic.py`）

24 条全量（报告里的「成本」栏）：

| 指标 | 数值 |
|---|---|
| 平均轮次 | **1.04**（>1 说明模型确实在分多步走，而非一次成型） |
| 最多轮次 | 2（9 条分层抽样里，图谱题出现过 3 轮：图谱 → 文本 → 文本） |
| 平均 token | **5,371 / 题** |
| 平均耗时 | **5.2 秒** |
| 零检索题 | 5 条（全部是拒答题，0 轮、约 2k token） |

9 条分层抽样（`scripts/measure_agentic.py`，含图谱与多模态）：
平均 1.22 轮 / 6,044 token / 7.9 秒，12 次工具调用。

按 DeepSeek 价目折算，单题约 ¥0.01~0.02；一轮 24 条评估约 ¥0.35。
比旧管线贵一点（多轮决策的必然结果），换来的是「查不到会停、能升级到图谱、能自修参数」。

### 6.3 剩下的 3 条失败，全是 L1，且都不是「编数字」

| case | 失败数字 | 判读 |
|---|---|---|
| g-002 | 一日、两日 | 结尾问「要不要我排一日或两日行程」——行程建议，不是事实断言 |
| g-008 | 一天 ×3、两天 | 「一天够玩/一天走完不现实」——判断句，原文没有这个措辞 |
| g-012 | 两天 | 「周末两天」——行程建议 |

没有一条是「把知识库没有的数字当事实写」。旧版 g-017（台湾环岛把 10 天说成原文有）
这一轮通过了：模型给出 15 天上限（原文「半个月」）并标注「仅供参考」的通用经验。
**这是提示词里「数字只能来自工具返回，查不到就说查不到」的直接结果。**

### 6.4 可诊断性

任取一条 trace 都能在 30 秒内回答「第几步、哪个工具、什么错误」：

```
[agent] thread=u1:smoke route=multi_model_agent(tool:search_multimodal)
        rounds=2 tools=['search_multimodal', 'search_multimodal']
        elapsed=3.9s tokens=8041
```

失败时 `traces.jsonl` 里有 `tools: [{tool, ok, code, chars, elapsed}]`，报告「失败项」也会打印工具链。

---

## 7. 与方案文档的偏差（如实说明）

| 方案要求 | 实际做了 | 原因 |
|---|---|---|
| 5 个工具 | 7 个（多 `graph_search`、`remember_preference`） | 本项目有三套索引，图谱检索必须能被独立决策；记忆只有读没有写就不可用 |
| 「六个钩子」 | 用了 3 个（`before_model`×2、`wrap_tool_call`） | 只实现有真实用途的。为凑数加空钩子等于给主循环加噪声 |
| HITL 三条路径 | approve / edit / reject 已实现并验证 | 但默认关闭；前端未做按钮，只有 API。理由是检索只读，强打断会伤体验 |
| ChatBI 同步改造 | **未做**（本次只改旅游项目） | 方案覆盖两个项目，本次按你的指令只改这一个 |
| 20 条人工基线 | 用既有 24 条 golden + 自动判定替代 | 人工打分需要你本人参与；自动判定至少可复现、可比 |

---

## 8. 复现

```bat
REM 不花钱：工具契约 / 守卫 / 折叠 / 降级 / 隔离 / HITL
.venv312\Scripts\python.exe scripts\agentic_selfcheck.py        :: 35/35

REM 不花钱：用快照重算判定
.venv312\Scripts\python.exe -m evalkit.run_eval --replay

REM 花钱：抽样测轮次与 token
.venv312\Scripts\python.exe scripts\measure_agentic.py

REM 日常
run.bat          :: 命令行（thread 落 SQLite，可中断续聊）
start_web.bat    :: 网页
```

代码位置：

| 文件 | 职责 |
|---|---|
| `agentic/tools.py` | 7 个工具 + 路由映射 |
| `agentic/middleware.py` | ToolGuard / ContextBudget / FailureBudget |
| `agentic/agent.py` | create_agent 装配、checkpointer、HITL、ask_stream |
| `agentic/catalog.py` | CSV 目录：`item_id ↔ 目的地/字段` 反解 |
| `agentic/stores.py` | 两个 FAISS + GraphRAG 资产的懒加载 |
| `system_core.py` | 兼容层（旧入口签名不变，内部零编排） |

---

## 9. 下一步（按收益排序）

1. **把 `check_constraints` 接进真实行程生成**：现在模型会调，但还没强制「先校验再输出」。可在 `before_model` 里做一个「给了行程草案但没校验就拦下」的软提醒。
2. **HITL 前端**：`/api/resume` 已有，缺三个按钮。真正值得打断的是「保存偏好」和「提交订单」这类副作用。
3. **L2 语义 judge**：L0/L1 只能判「有没有出处」，判不了「答得对不对」。24 条里 g-008 的「够不够」就是语义判断题。
4. **语料补口**：g-012 图谱报告覆盖了杭州/苏州，但主库只有周庄；两份数据不同源的问题仍在。
