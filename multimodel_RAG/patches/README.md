# graphrag DeepSeek 兼容补丁

## 症状

用 DeepSeek 作为 GraphRAG 的 chat 模型重建索引时，跑到 `create_community_reports` 阶段会**卡住不报错**：

```
Error processing community: 1.0
... 重试 10 次，指数退避 ...
```

看起来像死锁，实际日志里藏着真正的错误：

```
This response_format type is unavailable now
```

## 原因

DeepSeek 的 OpenAI 兼容接口只支持 `response_format={"type":"json_object"}`，
**不支持 `{"type":"json_schema"}`**（结构化输出）。

而 graphrag 2.7.0 生成社区报告时，会把 `CommunityReportResponse` 这个 pydantic 类
直接塞进 `response_format` 传给 litellm → DeepSeek 拒绝 → litellm 按
`retry_strategy: exponential_backoff, max_retries: 10` 重试 → 表现为卡死。

## 补丁内容

只改一个文件：

```
site-packages/graphrag/language_model/providers/litellm/chat_model.py
```

在 `LiteLLMChatModel.achat()` 里加 6 行：**发给服务端的 `response_format` 降级为
`{"type":"json_object"}`，但保留原 pydantic 模型做结果解析**。

```python
api_kwargs = dict(new_kwargs)
if inspect.isclass(api_kwargs.get("response_format")) and issubclass(
    api_kwargs["response_format"], BaseModel
):
    api_kwargs["response_format"] = {"type": "json_object"}
```

关键点：graphrag 后续仍用 `CommunityReportResponse.model_validate(...)` 解析返回的 JSON，
所以类型约束没丢，只是不再要求服务端帮你保证 schema。

## 怎么用

由 `bootstrap.bat` 自动调用，也可单独执行：

```bat
.venv312\Scripts\python.exe patches\apply_patches.py           :: 打补丁（幂等）
.venv312\Scripts\python.exe patches\apply_patches.py --check   :: 只检查
.venv312\Scripts\python.exe patches\apply_patches.py --revert  :: 还原
```

机制：整文件覆盖 `patches/patched_files/` 下的归档副本，不是文本替换 ——
文本替换一遇上上游代码改动就会静默失配。同时有 **版本白名单**：只允许 graphrag
`2.7.0`，其他版本直接拒绝执行，避免打出半成品。

首次打补丁会把原文件备份为 `chat_model.py.orig`。

## 升级 graphrag 时怎么办

1. 升级后 `apply_patches.py` 会拒绝执行（版本不在白名单）
2. 对比新版 `chat_model.achat()` 是否仍把 pydantic 模型塞进 `response_format`
3. 若逻辑未变：把新版文件同样改一遍，覆盖 `patched_files/` 里的归档，更新 `SUPPORTED_VERSIONS`
4. 若 graphrag 已原生支持 `json_object`：删掉本目录与 bootstrap 里的打补丁步骤

## 另一个坑（不是本补丁能解决的）

`settings.yaml` 的 `default_embedding_model` **不能指向 DeepSeek** —— DeepSeek 没有
embedding 接口。本项目用 DashScope `text-embedding-v3`，且必须设 `batch_size: 10`
（DashScope 单请求上限）。
