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
    total = len(engine.vectorstore.get()["ids"])
    second = engine.ingest_directory(docs_dir)

    assert first == total > 0
    assert second == 0
    assert len(engine.vectorstore.get()["ids"]) == total


def test_ingest_directory_only_reembeds_changed_files(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "card.md").write_text("校园卡补办需携带学生证。", encoding="utf-8")
    (docs_dir / "scholarship.md").write_text(
        "奖学金评定每学年一次。", encoding="utf-8"
    )

    engine = _make_engine(tmp_path)
    engine.ingest_directory(docs_dir)
    unchanged_ids = engine.vectorstore.get(where={"source": "card.md"})["ids"]

    (docs_dir / "scholarship.md").write_text(
        "奖学金评定改为每学期一次。", encoding="utf-8"
    )
    new_count = engine.ingest_directory(docs_dir)

    assert new_count > 0
    assert engine.vectorstore.get(where={"source": "card.md"})["ids"] == unchanged_ids


def test_ingest_directory_removes_deleted_documents(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "card.md").write_text("校园卡补办需携带学生证。", encoding="utf-8")
    (docs_dir / "scholarship.md").write_text(
        "奖学金评定每学年一次。", encoding="utf-8"
    )

    engine = _make_engine(tmp_path)
    engine.ingest_document("研究生宿舍申请需在开学前两周提交申请表。", title="宿舍政策")
    engine.ingest_directory(docs_dir)

    (docs_dir / "scholarship.md").unlink()
    engine.ingest_directory(docs_dir)

    metadatas = engine.vectorstore.get(include=["metadatas"])["metadatas"]
    sources = {m.get("source") for m in metadatas if m}
    assert sources == {"card.md", None}  # 目录内已删文档被清理，无 source 的文档保留


def test_retrieve_fuses_bm25_keyword_hits(tmp_path):
    engine = _make_engine(tmp_path)
    for i in range(1, 9):
        engine.ingest_document(f"关于第{i}批活动安排的通知。", title=f"文档{i}")
    engine.ingest_document("区块链微专业招生简章：面向全校本科生开放报名。", title="区块链微专业")

    sources = engine.retrieve("区块链微专业", top_k=5)

    assert any("区块链" in s.content for s in sources)


def test_reset_clears_vector_store(tmp_path):
    engine = _make_engine(tmp_path)
    engine.ingest_document("校园卡补办需携带学生证。", title="校园卡政策")
    assert engine.vectorstore.get()["ids"]

    engine.reset()
    assert engine.vectorstore.get()["ids"] == []
