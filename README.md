# 企业级知识中台（Personal Knowledge OS）

多源知识统一接入（微信群聊 / 个人聊天 / 文件传输助手 + PDF / Word / Excel），双索引混合检索（向量 + BM25 + 时间衰减），LLM 增强索引与会话语义重构，最终给出**带引用**的回答。

## 架构

```
用户提问 → Query Rewrite → Conversation Memory → Intent Classification
        → 路由(文档 / 聊天) → Retriever → Hybrid Search(BM25+Vector+Time)
        → Rerank(BGE) → Context Builder → LLM → 最终回答(带引用)
```

特点：聊天按时间窗口+上下文聚合会话（非逐条切块）；双索引混合检索；元数据过滤（群/联系人/时间/类型/标签）；LLM 增强索引；增量更新（checksum 去重）。

## 技术栈

| 层 | 选型 |
|---|---|
| Chat LLM | DeepSeek API（OpenAI 兼容协议，可插拔） |
| Embedding / Reranker | **默认本地 BGE**（sentence-transformers，零额外 key）；可一行切到任意 OpenAI 兼容 API |
| 向量库 | ChromaDB（本地，可切 Milvus） |
| 关键词 | rank_bm25 + jieba（本地，可切 Elasticsearch） |
| 元数据 | SQLite（可切 MySQL） |
| 对象存储 | 本地文件（可切 MinIO） |

> **仅凭一个 DeepSeek key 即可跑通**：chat 走 DeepSeek API；embedding/rerank 默认本地 BGE，离线、零额外费用。代价是引入 torch（~2GB）+ 首次下载 BGE 模型。

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# 或 Git Bash
source .venv/Scripts/activate
pip install -r requirements.txt
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env，至少填：LLM__API_KEY=<你的 DeepSeek key>
# 其余默认：本地 BGE embedding/rerank，无需额外 key
# 国内网络务必保留：HF_ENDPOINT=https://hf-mirror.com（首次自动下载 BGE 模型）
```

切换 embedding 到 API（卸掉 torch）：把 `.env` 里 `EMBEDDING__PROVIDER=api` 并填 `EMBEDDING__BASE_URL/API_KEY/MODEL/DIM`；同时建议 `RERANKER__PROVIDER=noop`。

> 注意：`EMBEDDING__DIM` 必须与模型一致（bge-small-zh=512，bge-m3=1024，text-embedding-3-small=1536）。切换 embedding 模型需重建索引（删除 `data/chroma`）。

**Windows 中文 I/O**：CLI 已自动把控制台切到 UTF-8。若仍有乱码，设环境变量 `PYTHONUTF8=1` 后再运行。

### 3. 导入样例数据 + 问答

```bash
# 导入微信样例（首次会下载 BGE 模型，稍等）
python -m knowledge_base.cli ingest-wechat --path samples/wechat_export.csv

# 交互问答
python -m knowledge_base.cli chat

# 或启动 API 服务
python -m knowledge_base.cli serve
# curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
#   -d '{"question":"项目讨论组明天几点开会？","session_id":"s1"}'
```

## 添加数据（聊天记录 / 文档）

### 方式一：Web 界面上传（推荐）

启动服务后打开 `http://localhost:8000/`，点右上角「**＋ 添加数据**」（或把文件拖进输入框）：
- `.csv` 微信聊天记录 → 自动走聊天入库
- `.pdf / .docx / .xlsx` 文档 → 自动走文档入库

上传后即可立刻提问，回答会标注来源。

### 方式二：命令行

```bash
# 微信聊天记录 CSV（标准列：msg_id,chat_id,chat_type,chat_name,sender_id,sender_name,content,timestamp）
./.venv/Scripts/python.exe -m knowledge_base.cli ingest-wechat --path samples/wechat_export.csv

# PDF / Word / Excel 文档（按扩展名自动选择 loader，checksum 去重）
./.venv/Scripts/python.exe -m knowledge_base.cli ingest-doc --path samples/产品知识手册.docx
./.venv/Scripts/python.exe -m knowledge_base.cli ingest-doc --path samples/团队周报.xlsx
```

### 微信聊天记录的来源

微信无官方读取 API。本项目定义了**标准 CSV 中间格式**（见 `samples/wechat_export.csv` 列名）。
用 [WeChatMsg](https://github.com/LC044/WeChatMsg) / 留痕 等工具导出 CSV 后，若列名不同，
在 `knowledge_base/ingestion/wechat_loader.py` 调整 `column_map`（或调用时传入）即可。
HTML 导出走 `load_wechat_html`（尽力而为，建议优先用 CSV）。

> 所有入库均为**增量**：聊天按 `msg_id`、文档按文件 `sha256` 去重，重复导入不会重复索引；文档变更会自动删旧建新。

## Web 对话界面

```bash
./.venv/Scripts/python.exe -m knowledge_base.cli serve
# 浏览器打开 http://localhost:8000/
```

功能：
- 对话问答，回答带 `[n]` 引用，点击编号可展开来源（群名/时间/发言人 或 文档标题）
- 上传聊天 CSV / PDF / Word / Excel 即时入库
- 顶部显示当前索引量；支持清空对话、拖拽上传
- 多轮记忆（同一次会话内做指代消解）

> 首次启动若 `RERANKER__PROVIDER=local`（默认），会下载 `bge-reranker-base`（约 1.1GB，走 HF 镜像）。想立即流畅体验可在 `.env` 设 `RERANKER__PROVIDER=noop`。

## 目录
```
knowledge_base/
├── config.py / pipeline.py / cli.py
├── models/        # Document / Conversation / Chunk / Hit
├── ingestion/     # 各数据源 loader（wechat/pdf/word/excel）
├── preprocess/    # 会话重构、文档切块、摘要、主题
├── embedding/     # embedder / vector_store / bm25_store / reranker
├── retriever/     # 混合检索、元数据过滤、上下文构建
├── llm/           # 改写、回答、引用、记忆
├── storage/       # sqlite/local/prod(MySQL/MinIO/ES/Milvus) 仓储
└── scheduler/     # 增量索引、任务队列
```

## 验证

```bash
pytest tests/                       # 会话重构 + 混合检索单测
python -m knowledge_base.cli chat   # 端到端问答 demo
```

## 后续演进

邮件、企业微信、飞书、Notion、Git、网页收藏等数据源接入；知识图谱、Agent、MCP 等能力 → 完整 Personal Knowledge OS。
