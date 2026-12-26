# campus_policy_RAG

校园政策检索增强生成（RAG）问答服务，基于 FastAPI + LangChain + Chroma。

## 环境

- Python 3.12（由 uv 管理，见 `.python-version`）
- 依赖与虚拟环境：uv
- Node.js 18+（前端）

## 一键启动前后端

```bash
./dev.sh
```

同时启动后端（<http://127.0.0.1:8000>）和前端（<http://localhost:5173>），按 `Ctrl+C` 一起停止。
首次运行会自动安装前端依赖；缺少 `.env` 时会自动从 `.env.example` 复制并提示填写 Key。

启动前会自动执行一次增量入库：把 `data/docs` 中新增/修改的文档写入向量库，并清理已删除文档的旧片段，
因此更新 `data/docs` 后重新运行 `./dev.sh` 即可生效。跳过入库可用 `SKIP_INGEST=1 ./dev.sh`（文档目录可用 `DOCS_DIR` 覆盖）。

## 快速开始（仅后端）

```bash
uv sync                          # 按 uv.lock 安装依赖并同步 .venv
cp .env.example .env             # 首次：复制环境变量模板，并填入 DEEPSEEK_API_KEY、EMBEDDING_API_KEY
uv run python -m app.ingest data/docs --reset   # 清空后把 data/docs 下的文档入库（更换 embedding 后必须加 --reset；平时增量入库可不加）
uv run fastapi dev main.py       # 开发模式启动（自动重载）
```

- 接口文档：<http://127.0.0.1:8000/docs>
- `GET /`：服务信息
- `GET /health`：健康检查
- `POST /api/ask`：问答接口，请求体 `{"question": "...", "top_k": 5}`
  - 返回 `answer`（回答）+ `sources`（命中的片段：`title`、`source`、`content`、`score`）
  - 检索为向量 + BM25 混合召回（RRF 融合），`score` 是融合得分，**越大越相关**
  - 未检索到资料时不调用 LLM，直接提示；上游模型调用失败返回 `502`

## 环境变量（.env）

配置见 `app/config.py`，从项目根目录 `.env` 读取（`cp .env.example .env` 后填写）。
`.env` 已在 `.gitignore` 中，不会提交到 Git。

| 变量 | 说明 | 默认值 |
|---|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek API Key（**必填**，在 platform.deepseek.com 申请） | 无 |
| `DEEPSEEK_MODEL` | 对话模型：`deepseek-flash` / `deepseek-v4-pro` | `deepseek-flash` |
| `DEEPSEEK_BASE_URL` | DeepSeek API 地址 | `https://api.deepseek.com` |
| `DEEPSEEK_THINKING` | 是否开启思考模式（开启更慢、更费 token） | `false` |
| `EMBEDDING_BASE_URL` / `EMBEDDING_API_KEY` / `EMBEDDING_MODEL` | 可选的 OpenAI 兼容 embedding 服务（推荐阿里云百炼） | 空（占位） |
| `EMBEDDING_BATCH_SIZE` | 每请求最多发送的文本条数（百炼 `text-embedding-v4` 上限 10，`qwen3.7-*` 上限 20） | `10` |
| `EMBEDDING_DIMENSIONS` | 向量维度，0 = 模型默认 | `0` |
| `RAG_PERSIST_DIR` | 向量库持久化目录 | `data/vector_store` |

> **embedding 说明**：DeepSeek 只提供对话模型，不提供 embedding 接口。
> 不配置 `EMBEDDING_*` 时使用 `FakeEmbeddings` 占位（检索无语义相关性）；
> 需要真实语义检索时，配置任意 OpenAI 兼容服务。阿里云百炼示例：
>
> ```dotenv
> EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
> EMBEDDING_API_KEY=sk-百炼APIKey
> EMBEDDING_MODEL=qwen3.7-text-embedding   # 最新；也可用 qwen3.7-text-embedding-flash / text-embedding-v4
> EMBEDDING_BATCH_SIZE=10
> ```
>
> **更换 embedding 后需清空 `data/vector_store/` 并重新入库**，因为旧向量与新模型不在同一空间。

## 测试

```bash
uv run pytest
```

## 前端（Vue 3 + Vite）

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173（已代理 /api 到 127.0.0.1:8000）
```

先启动后端 `uv run fastapi dev main.py`，再启动前端即可在浏览器提问并查看回答与来源。
也可以直接在项目根目录运行 `./dev.sh` 一键启动前后端。
详见 [frontend/README.md](frontend/README.md)。

## 目录结构

- `main.py`：FastAPI 入口
- `app/config.py`：环境变量配置（pydantic-settings）
- `app/routers/`：路由（health、chat）
- `app/schemas.py`：请求/响应模型
- `app/services/rag.py`：RAG 引擎（LangChain：加载 → 切分 → 向量化 → 混合检索 → 生成）
- `app/services/bm25.py`：零依赖 BM25 关键词检索（中文单字 + 二元组分词）
- `app/ingest.py`：文档入库命令行工具（增量更新：未变化的文件跳过，变化的替换，删除的清理；支持 `--reset` 清空重建）
- `tests/`：pytest 测试
- `data/docs/`：政策文档（.txt/.md，gitignore 外的内容不入库）
- `data/vector_store/`：Chroma 向量库持久化目录（gitignore）
- `frontend/`：Vue 3 + Vite 前端（聊天式问答界面）

## 技术栈说明

- **框架**：FastAPI + Pydantic + pydantic-settings
- **RAG**：LangChain 1.x（`langchain-core` LCEL 链式调用）+ Chroma 向量库；检索为向量 + BM25 混合召回，RRF 融合
- **LLM**：DeepSeek（`langchain-deepseek` 的 `ChatDeepSeek`，密钥来自 `.env`）
- **Embedding**：配置 `EMBEDDING_*` 时走 OpenAI 兼容服务（推荐阿里云百炼 `qwen3.7-text-embedding` / `text-embedding-v4`）；否则 `FakeEmbeddings` 占位
- **测试**：使用 `PlaceholderChatModel` + `FakeEmbeddings`，不联网、不需要真实 Key
- **PDF/Docx 支持**：按需接入 `langchain-pypdf` 或 `langchain-docling`。
