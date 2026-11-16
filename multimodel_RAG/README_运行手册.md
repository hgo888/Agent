# 运行手册

> 这份文档面向「要把它跑起来的人」，不是「想知道它当初为什么跑不起来的人」。
> 后者请看《运行诊断报告.md》。

---

## 1. 这套东西是什么

一个旅游咨询系统，用户提问后由 `router` 判断该交给哪个智能体回答：

| 智能体 | 检索方式 | 负责范围 | 单次耗时 |
|---|---|---|---|
| `rag_agent` | Faiss 向量库（4824 条切片） | 大陆旅游咨询 | 5~10 秒 |
| `multi_model_agent` | Faiss 向量库（363 条，图文混排） | 港澳台旅游 | 10~20 秒 |
| `graphrag_agent` | 知识图谱 + 社区报告 | 需要跨章节归纳的问题 | 60~90 秒 |

入口：`System_Agent.py`，命令行交互（无网页界面）。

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

**双击 `bootstrap.bat`**，它会依次做：找 Python 3.12 → 建 `.venv312` → 按锁文件装 183 个包 → 打 graphrag 补丁 → 跑自检。

约 5~15 分钟（看网速），中途别关窗口。看到 `Environment ready` 就成了。

> 想彻底重建：先删掉 `.venv312` 整个目录，再双击 `bootstrap.bat`。

---

## 4. 日常启动

**双击 `run.bat`** 即可。或命令行：

```cmd
cd /d "C:\Users\hu\Desktop\AI应用\【LangGraph+Agentic多模态RAG系统实战】资料\multimodel_RAG"
.venv312\Scripts\python.exe System_Agent.py
```

不需要设任何环境变量（matplotlib 后端已硬编码为 Agg）。

启动约 **60~90 秒**（要加载图谱、向量库、并渲染三张流程图），期间没有任何输出是正常的。出现下面这行就可以提问：

```
请输入本轮问题（输入 'exit' 退出）:
```

---

## 5. 怎么验证它是好的

### 自检（不花钱，10 秒）

```cmd
.venv312\Scripts\python.exe scripts\selfcheck.py
```

检查 22 项：Python 版本、5 个关键依赖版本、Agg 硬编码、graphrag 补丁在位、两个 Faiss 索引条数、5 个 parquet 行数、3 个 LanceDB 表、两个 Key、余额。

- `[PASS]` / `[WARN]` / `[FAIL]`，退出码 0 表示无 FAIL
- 加 `--offline` 跳过余额查询，加 `--deep` 额外真实 import 三个 agent（慢 30~60 秒）

### 回归（约 ¥1，2~4 分钟）

```cmd
.venv312\Scripts\python.exe scripts\regression.py
```

跑 4 条标准问题，断言路由命中与回答有效，结果写进 `回归测试报告.md`。

---

## 6. 四条标准测试问题

| 问题 | 期望路由 | 期望耗时 |
|---|---|---|
| 从大理坐大巴到双廊需要多久？ | `rag_agent` | 5~10s |
| 到了之后住哪里？（多轮追问） | `rag_agent` | 5~10s |
| 从上海出发有哪些景点可以去？ | `graphrag_agent` | 60~90s |
| 香港有什么好玩的地方？ | `multi_model_agent` | 10~20s |

回答前会打印一行 `res: rag_method='xxx'`，这就是路由结果。

---

## 7. 报错对照表

| 现象 | 原因 | 处理 |
|---|---|---|
| `'MPLBACKEND' 不是内部或外部命令` | 在 CMD 里用了 bash 的 `VAR=x cmd` 语法 | 不要加前缀，Agg 已写进代码 |
| `ModuleNotFoundError: No module named 'dotenv'` | 用错了环境（比如系统 Python 或已删除的旧 .venv） | 用 `.venv312\Scripts\python.exe` 启动 |
| `could not open .../index.faiss` | faiss 打不开含中文的绝对路径 | 从项目根启动（run.bat 已做 `cd /d %~dp0`） |
| `401 / Authentication Fails` | Key 无效或带了尖括号 | 检查 `.env`，值不要写成 `<sk-...>` |
| `Insufficient Balance` 或流水线卡住不报错 | DeepSeek 余额耗尽，litellm 在指数退避重试 | 充值；`selfcheck.py` 会提前告警 |
| 重建索引卡在 `create_community_reports` | graphrag 补丁丢失 | `python patches\apply_patches.py` |
| `This response_format type is unavailable` | 同上的真正原因（被重试日志淹没了） | 同上 |
| `python: can't open file` / 中文乱码 | 在错误的目录执行 | 先 `cd /d` 到项目根 |
| 启动卡住不再前进（停在 `xxx Agent构建完成`） | 有模块在 import 阶段调用了 `plt.show()` 或大模型（网络不通就永久等） | 已全部修复；`selfcheck.py` 有一项专门检查这个 |
| 启动后停在提示符不动 | 在等 `input()`，正常 | 直接输入问题回车 |

---

## 8. 目录说明

```
multimodel_RAG/
├─ System_Agent.py            入口（终端交互）
├─ run.bat                    日常启动
├─ bootstrap.bat              环境重建（纯 ASCII，勿加中文）
├─ requirements.lock.txt      实际跑通的 183 个精确版本 ← 重建用这个
├─ requirements.txt           课程原始清单（含装不上的 olmocr[gpu] 等，仅存档）
├─ patches/                   graphrag 的 DeepSeek 补丁（含说明与脚本）
├─ scripts/
│  ├─ selfcheck.py            环境自检
│  └─ regression.py           四路回归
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

1. **无网页界面** —— 纯命令行。要界面可以另加 Gradio。
2. **成本** —— GraphRAG 一问几十次模型调用，约 ¥0.5~1；另两路每次几分钱。余额低于 ¥5 时 selfcheck 会告警。
3. **补丁在 site-packages** —— 重装/升级 graphrag 后必须重打（`patches/apply_patches.py`）。
4. **索引已固化** —— 换了 `input/` 里的语料要重建：`graphrag index --root GraphRAG/tourist_graphrag`，约 30 分钟 / ¥6.7。
