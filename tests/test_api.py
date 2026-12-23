"""API 冒烟测试。"""

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import FakeEmbeddings

from app.config import get_settings
from app.services.rag import PlaceholderChatModel, RAGEngine
from main import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # lifespan 会按配置构建引擎：给占位 key + 临时向量库，测试不依赖 .env、不联网
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("RAG_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("EMBEDDING_MODEL", "")
    get_settings.cache_clear()
    try:
        with TestClient(app) as c:
            # 换成临时向量库 + 假模型，避免受 data/vector_store 已有内容影响
            app.state.rag_engine = RAGEngine(
                persist_directory=tmp_path / "chroma",
                llm=PlaceholderChatModel(),
                embeddings=FakeEmbeddings(size=384),
            )
            yield c
    finally:
        get_settings.cache_clear()


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["service"] == "campus-policy-rag"


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ask_without_documents_returns_fallback(client):
    resp = client.post(
        "/api/ask", json={"question": "研究生如何申请宿舍？", "top_k": 5}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "未在政策文档中检索到" in body["answer"]
    assert body["sources"] == []


def test_ask_with_documents_returns_sources(client):
    engine: RAGEngine = app.state.rag_engine
    engine.ingest_document("研究生宿舍申请需在开学前两周提交申请表。", title="宿舍政策")

    resp = client.post(
        "/api/ask", json={"question": "研究生如何申请宿舍？", "top_k": 5}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "占位模型" in body["answer"]
    source = body["sources"][0]
    assert source["title"] == "宿舍政策"
    assert "score" in source


def test_ask_rejects_empty_question(client):
    resp = client.post("/api/ask", json={"question": ""})
    assert resp.status_code == 422


def test_ask_upstream_error_returns_502(client):
    class BrokenEngine:
        def ask(self, payload):
            raise RuntimeError("upstream down")

    app.state.rag_engine = BrokenEngine()
    resp = client.post("/api/ask", json={"question": "测试"})
    assert resp.status_code == 502
    assert "问答服务调用失败" in resp.json()["detail"]
