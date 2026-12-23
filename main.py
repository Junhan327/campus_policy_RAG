"""FastAPI 入口：校园政策 RAG 问答服务。"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.routers import chat, health
from app.services.rag import RAGEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时加载重资源（向量库、模型客户端等）
    app.state.rag_engine = RAGEngine(
        persist_directory=get_settings().rag_persist_dir
    )
    yield
    # 关闭时释放资源
    app.state.rag_engine = None


app = FastAPI(
    title="campus-policy-rag",
    version="0.1.0",
    description="校园政策检索增强生成问答服务",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(chat.router)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "campus-policy-rag",
        "docs": "/docs",
        "health": "/health",
    }
