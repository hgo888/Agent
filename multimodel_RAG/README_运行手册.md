# 运行手册

> 这份文档面向「要把它跑起来的人」，不是「想知道它当初为什么跑不起来的人」。
> 后者请看《运行诊断报告.md》。

---

## 1. 这套东西是什么

一个旅游咨询系统。**第 2 周已从「三套固定管线 + 前置路由」改成单个 Agentic 智能体**：
模型自己决定查哪个库、查几次、什么时候停；下面的 `route` 只是「实际调了哪个工具」的标签，
不再有一个先跑的分类器。

| 通道（标签） | 背后的工具 | 负责范围 | 单次耗时 |
|---|---|---|---|
| `rag_agent` | `search_places` / `get_place_detail` | 大陆事实型咨询 | 3~6 秒 |
| `multi_model_agent` | `search_multimodal` | 港澳台、图文内容 | 4~8 秒 |
| `graphrag_agent` | `graph_search` | 跨城市比较、主题归纳 | 20~40 秒 |

工具共 7 个：上表三个检索入口，加 `check_constraints`（行程硬校验）、
`get_user_preference` / `remember_preference`（偏好记忆）、`get_place_detail`（按需取原文）。

入口有两个，走的是同一个智能体（`agentic/`，`system_core.py` 只做兼容转发）：

| 入口 | 形态 | 启动方式 |
|---|---|---|
| `System_Agent.py` | 终端问答 | 双击 `run.bat` |
| `server.py` + `web/` | 网页聊天界面（Vue 3 + FastAPI） | 双击 `start_web.bat` |

---

## 2. 环境要求

| 项 | 要求 |
|---|---|
| 系统 | Windows 10/11 |
| Python | **3.12.x**（3.13+ 装不上 graphrag 2.7.0） |
| 磁盘 | 约 2.5 GB（venv 1.7G + 索引 47M + 缓存 156M） |
| 网络 | 能访问 `api.deepseek.com` 与 `dashscope.aliyuncs.com` |
| 账号 | DeepSeek Key（对话）+ 阿里云 DashScope Key（向量化），写在项目根 `.env` |

`.env` 格式（两行，**值不要带尖括号或引号**）：

```
DEEPSEEK_API_KEY=sk-xxxxxxxx
QWEN_API_KEY=sk-xxxxxxxx
```

> 注意：`GraphRAG/tourist_graphrag/.env` 是 graphrag 单独读的，重建环境后由 bootstrap 之外的手工步骤维护（它读 `GRAPHRAG_API_KEY` / `QWEN_API_KEY`）。

---

## 3. 首次运行 / 环境重建

**双击 `bootstrap.bat`**，它会依次做：找 Python 3.12 → 建 `.venv312` → 按锁文件装 185 个包 → 打 graphrag 补丁 → 跑自检。

约 5~15 分钟（看网速），中途别关窗口。看到 `Environment ready` 就成了。

> 想彻底重建：先删掉 `.venv312` 整个目录，再双击 `bootstrap.bat`。

---

## 3.5 新增的三个运维动作

| 动作 | 怎么做 | 说明 |
|---|---|---|
| 清空某个会话的记忆 | 网页左侧「新会话」/ `POST /api/reset`；CLI 输入 `reset` | 删的是 SQLite 检查点里的 thread，不是进程内数组 |
| 跑 Agentic 自检 | `.venv312\Scripts\python.exe scripts/agentic_selfcheck.py` | 35 项，不花钱，秒级：工具契约、守卫、上下文折叠、失败降级、多租户隔离、HITL |
| 打开人工确认（HITL） | 启动前设 `AGENTIC_HITL=1` | 只拦截 `remember_preference`（写记忆有副作用）；检索是只读的，不打断 |

会话历史落在 `logs/agent_state.db`；清库直接删这个文件即可（会自动重建）。

---

## 4. 日常启动

### 4.1 网页界面（推荐）

**双击 `start_web.bat`**，会自动开浏览器到 `http://127.0.0.1:8000`。

界面里能看到：本次路由命中了哪个智能体（彩色徽章）、检索引擎、耗时、知识库规模、DeepSeek 余额。首次打开约 10 秒是在加载知识库（实测 9.8 秒），页面顶部状态点变绿即可提问。

命令行等价写法：

```cmd
cd /d "C:\Users\hu\Desktop\AI应用\【LangGraph+Agentic多模态RAG系统实战】资料\multimodel_RAG"
.venv312\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

前端改了代码要重新构建一次：

```cmd
cd web
npm install
npm run build
```

> 前端是 Vue 3 + Vite，构建产物在 `web/dist/`，由 FastAPI 直接托管，不需要另开服务、也没有跨域问题。

### 4.2 终端界面

**双击 `run.bat`** 即可。或命令行：

```cmd
cd /d "C:\Users\hu\Desktop\AI应用\【LangGraph+Agentic多模态RAG系统实战】资料\multimodel_RAG"
.venv312\Scripts\python.exe System_Agent.py
```

不需要设任何环境变量，也不需要图形库：流程图已改为按需生成（`python scripts/draw_graphs.py`），启动路径不再 import matplotlib。

启动约 **10 秒**（要加载图谱与两个向量库；不再联网渲染流程图），期间没有输出是正常的。出现下面这行就可以提问：

```
请输入本轮问题（输入 'exit' 退出）:
```

---

## 5. 怎么验证它是好的

### 自检（不花钱，10 秒）

```cmd
.venv312\Scripts\python.exe scripts\selfcheck.py
```

检查 23 项：Python 版本、5 个关键依赖版本、import 无绘图副作用、流程图脚本在位、graphrag 补丁在位、两个 Faiss 索引条数、5 个 parquet 行数、3 个 LanceDB 表、两个 Key、余额。

- `[PASS]` / `[WARN]` / `[FAIL]`，退出码 0 表示无 FAIL
- 加 `--offline` 跳过余额查询，加 `--deep` 额外真实 import 三个旧管线模块（慢 30~60 秒）

### 回归（约 ¥1，2~4 分钟）

```cmd
.venv312\Scripts\python.exe scripts\regression.py
```

跑 4 条标准问题，断言路由命中与回答有效，结果写进 `回归测试报告.md`。

### golden set 评估（L0 规则 + L1 接地，约 ¥1.2，4~5 分钟）

`scripts/regression.py` 只回答「程序有没有把问题送到对的智能体」，**不回答「答案对不对」**。
判答案对错的是 `evalkit/`：

```cmd
:: 判答案对错（路由 + 必含/禁含 + 数字是否编的），写 eval_report.md
.venv312\Scripts\python.exe -m evalkit.run_eval

:: 改完判定规则后回放上一轮结果重算（不花钱、秒级）
.venv312\Scripts\python.exe -m evalkit.run_eval --replay

:: 不花钱：用已存 trace 重新跑一遍接地校验
.venv312\Scripts\python.exe -m evalkit.run_eval --offline

:: 行为信号：同意图追问率、点踩率、拒答率、接地失败率
.venv312\Scripts\python.exe -m evalkit.run_eval --behavior

:: L1 自测（不花钱，7 条内置用例）
.venv312\Scripts\python.exe -m evalkit.grounding --selftest
```

24 条用例覆盖四类：事实型、归纳型、港澳台、**应拒答**（写代码/股票/境外/法律）。
`evalkit/README.md` 有判定口径与已知漏点，改规则前请先读。

---

## 6. 四条标准测试问题

| 问题 | 期望路由 | 期望耗时 |
|---|---|---|
| 从大理坐大巴到双廊需要多久？ | `rag_agent` | 5~10s |
| 到了之后住哪里？（多轮追问） | `rag_agent` | 5~10s |
| 从上海出发有哪些景点可以去？ | `graphrag_agent` | 20~40s |
| 香港有什么好玩的地方？ | `multi_model_agent` | 10~20s |

回答前会打印一行 `res: rag_method='xxx'`，这就是路由结果。

---

## 7. 报错对照表

| 现象 | 原因 | 处理 |
|---|---|---|
| `'MPLBACKEND' 不是内部或外部命令` | 在 CMD 里用了 bash 的 `VAR=x cmd` 语法 | 不要加前缀；现在启动路径根本不需要该变量 |
| `ModuleNotFoundError: No module named 'dotenv'` | 用错了环境（比如系统 Python 或已删除的旧 .venv） | 用 `.venv312\Scripts\python.exe` 启动 |
| `could not open .../index.faiss` | faiss 打不开含中文的绝对路径 | 从项目根启动（run.bat 已做 `cd /d %~dp0`） |
| `401 / Authentication Fails` | Key 无效或带了尖括号 | 检查 `.env`，值不要写成 `<sk-...>` |
| `Insufficient Balance` 或流水线卡住不报错 | DeepSeek 余额耗尽，litellm 在指数退避重试 | 充值；`selfcheck.py` 会提前告警 |
| 重建索引卡在 `create_community_reports` | graphrag 补丁丢失 | `python patches\apply_patches.py` |
| `This response_format type is unavailable` | 同上的真正原因（被重试日志淹没了） | 同上 |
| `python: can't open file` / 中文乱码 | 在错误的目录执行 | 先 `cd /d` 到项目根 |
| 启动卡住不再前进（停在 `xxx Agent构建完成`） | 有模块在 import 阶段调用了绘图或大模型（网络不通就永久等） | 已全部移出 import 路径；`selfcheck.py` 有一项静态检查「import 无绘图副作用」 |
| 启动后停在提示符不动 | 在等 `input()`，正常 | 直接输入问题回车 |
| 网页打开显示 `前端尚未构建` | `web/dist` 不存在 | `cd web && npm install && npm run build` |
| 网页一直停在「正在加载知识库」 | 后端起来了但核心加载失败 | 看命令行窗口的 `[server] 加载失败:` 与 traceback |
| `[Errno 10048]` 端口占用 | 已有一个 uvicorn 在跑 | 关掉旧窗口，或改 `--port 8001` |

---

## 8. 目录说明

```
multimodel_RAG/
├─ System_Agent.py            终端入口
├─ run.bat                    终端启动
├─ server.py                  Web 后端（FastAPI + SSE）
├─ system_core.py             兼容转发层（re-export agentic/agent.py，两个入口共用）
├─ start_web.bat              网页界面启动
├─ web/                       Vue 3 前端源码
│  ├─ src/App.vue             主界面
│  ├─ src/components/         消息气泡、侧栏
│  └─ dist/                   构建产物（FastAPI 托管这个目录）
├─ bootstrap.bat              环境重建（纯 ASCII，勿加中文）
├─ requirements.lock.txt      实际跑通的 185 个精确版本 ← 重建用这个
├─ requirements.txt           课程原始清单（含装不上的 olmocr[gpu] 等，仅存档）
├─ patches/                   graphrag 的 DeepSeek 补丁（含说明与脚本）
├─ agentic/                   第 2 周新增的单智能体实现
│  ├─ agent.py                create_agent 装配、流式问答、断点恢复
│  ├─ tools.py                7 个工具（检索 / 详情 / 约束校验 / 偏好记忆）
│  ├─ middleware.py           ToolGuard / ContextBudget / FailureBudget
│  ├─ state.py                AgenticState / AgentContext / RunContext
│  ├─ catalog.py              CSV 目录层（item_id 反解、目的地识别）
│  └─ stores.py               索引懒加载（Faiss / 多模态 / GraphRAG）
├─ scripts/
│  ├─ selfcheck.py            环境自检
│  ├─ agentic_selfcheck.py    Agentic 自检（35 项）
│  ├─ measure_agentic.py      轮次 / token / 耗时抽样度量
│  └─ regression.py           四路回归（只看通道，不看答案对错）
├─ evalkit/                   答案对错的裁判（L0 规则 + L1 接地 + 行为信号）
│  ├─ grounding.py            数字断言回查原文
│  ├─ trace.py                trace 落盘与行为统计
│  ├─ run_eval.py             golden set 跑批
│  └─ dataset/                24 条用例 + 冻结上下文快照
├─ logs/                      traces.jsonl / feedback.jsonl / agent_state.db（线上数据与断点，不入库）
├─ eval_report.md             最近一次评估报告
├─ faiss_index/               主向量库（4824 条）
├─ vlm/result_markdown/       多模态向量库（363 条）
└─ GraphRAG/tourist_graphrag/
   ├─ input/                  源数据 1.4MB
   ├─ output/                 索引 47MB（parquet + lancedb）← 检索实际读这里
   └─ cache/                  LLM 响应缓存 156MB ← 别删，删了重建要重花钱
```

**`cache/` 千万别删。** 它不是索引，但重建索引时能省掉已完成的 LLM 调用；删了就要重新花约 ¥6.7。

---

## 9. 已知限制

1. **并发是串行的** —— 会话历史已持久化到 SQLite 检查点（`logs/agent_state.db`），刷新页面或重启服务不丢；`thread_id = user_id:session_id` 做隔离。但单智能体共享模型与向量库，同时提问会排队（SSE 会提示「已排队」）。
2. **不是逐字流式** —— 智能体用 `astream(stream_mode="updates")`，拿不到 token 级流。界面上的进度是真实的阶段事件（检索工具调用 → 通道），答案到达后在浏览器端做打字动画。
3. **成本** —— GraphRAG 一问几十次模型调用，约 ¥0.5~1；另两路每次几分钱。余额低于 ¥5 时 selfcheck 会告警。
4. **补丁在 site-packages** —— 重装/升级 graphrag 后必须重打（`patches/apply_patches.py`）。
5. **索引已固化** —— 换了 `input/` 里的语料要重建：`graphrag index --root GraphRAG/tourist_graphrag`，约 30 分钟 / ¥6.7。
