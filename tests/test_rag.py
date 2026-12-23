"""RAG 引擎单元测试（临时向量库 + 占位模型，不污染 data/、不联网）。"""

from langchain_core.embeddings import FakeEmbeddings

from app.schemas import AskRequest
from app.services.rag import PlaceholderChatModel, RAGEngine


def _make_engine(tmp_path) -> RAGEngine:
    return RAGEngine(
        persist_directory=tmp_path / "chroma",
        llm=PlaceholderChatModel(),
        embeddings=FakeEmbeddings(size=384),
    )


def test_ingest_and_retrieve_roundtrip(tmp_path):
    engine = _make_engine(tmp_path)
    engine.ingest_document(
        "研究生宿舍申请需在开学前两周提交申请表。", title="宿舍政策"
    )
    engine.ingest_document(
        "图书馆借书期限为三十天，可续借一次。", title="图书馆政策"
    )

    sources = engine.retrieve("宿舍怎么申请？", top_k=2)
    assert sources, "向量库中应有检索结果"
    assert any("宿舍" in s.content for s in sources)


def test_ask_runs_full_chain(tmp_path):
    engine = _make_engine(tmp_path)
    engine.ingest_document("研究生宿舍申请需在开学前两周提交申请表。", title="宿舍政策")
    response = engine.ask(AskRequest(question="研究生如何申请宿舍？"))

    assert "占位模型" in response.answer
    assert response.sources


def test_ask_without_documents_returns_fallback(tmp_path):
    engine = _make_engine(tmp_path)
    response = engine.ask(AskRequest(question="研究生如何申请宿舍？"))

    assert response.sources == []
    assert "未在政策文档中检索到" in response.answer


def test_ingest_directory_skips_unsupported_files(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("校园卡补办需携带学生证。", encoding="utf-8")
    (docs_dir / "b.txt").write_text("奖学金评定每学年一次。", encoding="utf-8")
    (docs_dir / "c.pdf").write_bytes(b"%PDF-fake")  # 应被跳过

    engine = _make_engine(tmp_path)
    count = engine.ingest_directory(docs_dir)
    assert count > 0


def test_ingest_is_idempotent(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "dorm.md").write_text(
        "研究生宿舍申请需在开学前两周提交申请表。", encoding="utf-8"
    )

    engine = _make_engine(tmp_path)
    first = engine.ingest_directory(docs_dir)
    second = engine.ingest_directory(docs_dir)

    assert first == second > 0
    assert len(engine.vectorstore.get()["ids"]) == first


def test_reset_clears_vector_store(tmp_path):
    engine = _make_engine(tmp_path)
    engine.ingest_document("校园卡补办需携带学生证。", title="校园卡政策")
    assert engine.vectorstore.get()["ids"]

    engine.reset()
    assert engine.vectorstore.get()["ids"] == []
