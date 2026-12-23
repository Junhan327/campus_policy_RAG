# campus_policy_RAG

校园政策检索增强生成（RAG）问答服务（当前为骨架）。

## 环境

- Python 3.12（由 uv 管理，见 `.python-version`）
- 依赖与虚拟环境：uv

## 快速开始

```bash
uv sync                      # 按 uv.lock 安装依赖并同步 .venv
uv run fastapi dev main.py   # 开发模式启动（自动重载）
```

- 接口文档：<http://127.0.0.1:8000/docs>
- `GET /`：服务信息
- `GET /health`：健康检查
- `POST /api/ask`：问答接口（骨架占位）

## 测试

```bash
uv run pytest
```

## 目录结构

- `main.py`：FastAPI 入口
- `app/routers/`：路由（health、chat）
- `app/schemas.py`：请求/响应模型
- `app/services/rag.py`：RAG 引擎骨架（加载 → 切分 → 向量化 → 检索 → 生成）
- `tests/`：pytest 测试
- `data/`：政策文档与向量库（已 gitignore）
