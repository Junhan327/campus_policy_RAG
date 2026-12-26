"""RAG 服务：文档加载 → 切分 → 向量化 → 检索 → 生成（基于 LangChain）。

LLM 使用 DeepSeek（配置见 app/config.py 与 .env）；embedding 若未配置
OpenAI 兼容服务，则退回 FakeEmbeddings 占位。
"""

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings, FakeEmbeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings, get_settings
from app.schemas import AskRequest, AskResponse, SourceDocument
from app.services.bm25 import BM25, tokenize

logger = logging.getLogger(__name__)

# 支持入库的文件后缀
SUPPORTED_SUFFIXES = {".txt", ".md"}

# 倒数排名融合（RRF）的平滑常数
RRF_K = 60


def build_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """按配置创建 DeepSeek 对话模型。"""
    settings = settings or get_settings()
    api_key = settings.deepseek_api_key.get_secret_value()
    if not api_key:
        raise RuntimeError(
            "未配置 DEEPSEEK_API_KEY：请在项目根目录的 .env 中填入 DeepSeek API Key"
            "（可复制 .env.example 为 .env）"
        )
    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=api_key,
        base_url=settings.deepseek_base_url,
        timeout=60,
        max_retries=2,
        # DeepSeek 默认开启思考模式；政策问答一般不需要，显式关闭更快更省
        extra_body={
            "thinking": {"type": "enabled" if settings.deepseek_thinking else "disabled"}
        },
    )


def build_embeddings(settings: Settings | None = None) -> Embeddings:
    """按配置创建 embedding 模型。

    DeepSeek 目前不提供 embedding 接口：
    - 配置了 EMBEDDING_BASE_URL + EMBEDDING_MODEL（OpenAI 兼容服务，如阿里云百炼）时使用它；
    - 否则退回 FakeEmbeddings 占位（检索无语义，仅保证链路可跑）。
    """
    settings = settings or get_settings()
    if settings.embedding_base_url and settings.embedding_model:
        api_key = settings.embedding_api_key.get_secret_value()
        if not api_key and not _is_local_url(settings.embedding_base_url):
            raise RuntimeError(
                "未配置 EMBEDDING_API_KEY：请在 .env 中填入 embedding 服务的 API Key"
                "（百炼 API Key 在 https://bailian.console.aliyun.com/ 获取）"
            )
        kwargs: dict[str, Any] = {}
        if settings.embedding_dimensions > 0:
            kwargs["dimensions"] = settings.embedding_dimensions
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            api_key=api_key or "not-needed",
            check_embedding_ctx_length=False,
            # 百炼等服务的单次请求条数有上限，需按 EMBEDDING_BATCH_SIZE 分批
            chunk_size=settings.embedding_batch_size,
            **kwargs,
        )
    logger.warning(
        "未配置 EMBEDDING_BASE_URL/EMBEDDING_MODEL，使用 FakeEmbeddings 占位：检索结果没有语义相关性"
    )
    return FakeEmbeddings(size=384)


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


class PlaceholderChatModel(BaseChatModel):
    """占位聊天模型：不调用任何外部 API，只回显问题（供测试使用）。"""

    @property
    def _llm_type(self) -> str:
        return "placeholder"

    def _generate(
        self,
        messages: list,
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        user_text = str(messages[-1].content)
        match = re.search(r"问题：\s*(.+)", user_text, re.S)
        question = match.group(1).strip() if match else ""
        answer = f"（占位模型，未接入真实 LLM）已收到问题：{question}。检索与生成链路已跑通。"
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=answer))]
        )


def _read_text(path: Path) -> str:
    """读取文本文件，兼容常见编码（utf-8 / gb18030 等）。"""
    for encoding in ("utf-8", "utf-8-sig", "gb18030"):
        try:
            return path.read_bytes().decode(encoding)
        except UnicodeDecodeError:
            continue
    return path.read_bytes().decode("utf-8", errors="ignore")


@dataclass
class RAGEngine:
    """检索增强生成引擎（LangChain 实现）。

    用法：
        engine = RAGEngine()
        engine.ingest_directory("data/docs")
        engine.ask(AskRequest(question="研究生如何申请宿舍？"))
    """

    persist_directory: str | Path = "data/vector_store"
    chunk_size: int = 500
    chunk_overlap: int = 50
    llm: BaseChatModel | None = None
    embeddings: Embeddings | None = None

    # 运行期组件（__post_init__ 中初始化）
    splitter: RecursiveCharacterTextSplitter = field(init=False, repr=False)
    vectorstore: Chroma = field(init=False, repr=False)
    _bm25: BM25 | None = field(init=False, default=None, repr=False)
    _bm25_chunks: list[tuple[str, dict[str, Any]]] = field(
        init=False, default_factory=list, repr=False
    )

    def __post_init__(self) -> None:
        if self.embeddings is None:
            self.embeddings = build_embeddings()
        if self.llm is None:
            self.llm = build_chat_model()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        self.vectorstore = Chroma(
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
            # 使用余弦距离，便于把距离换算成"相似度（越大越相关）"
            collection_metadata={"hnsw:space": "cosine"},
        )

    def _delete_by_metadata(self, where: dict[str, str]) -> None:
        """删除满足元数据条件的旧片段，避免重复入库。"""
        existing = self.vectorstore.get(where=where)
        ids = existing.get("ids") or []
        if ids:
            self.vectorstore.delete(ids=ids)

    def reset(self) -> None:
        """清空向量库中的全部片段。"""
        self.vectorstore.reset_collection()
        self._invalidate_bm25()

    def _invalidate_bm25(self) -> None:
        """片段有增删改后丢弃 BM25 索引，下次检索时按需重建。"""
        self._bm25 = None
        self._bm25_chunks = []

    def _ensure_bm25(self) -> BM25:
        if self._bm25 is None:
            data = self.vectorstore.get(include=["documents", "metadatas"])
            documents = data.get("documents") or []
            metadatas = data.get("metadatas") or []
            self._bm25_chunks = [
                (str(text), metadata or {})
                for text, metadata in zip(documents, metadatas)
            ]
            self._bm25 = BM25.from_texts([text for text, _ in self._bm25_chunks])
        return self._bm25

    def _bm25_retrieve(
        self, question: str, top_k: int
    ) -> list[tuple[str, dict[str, Any]]]:
        bm25 = self._ensure_bm25()
        hits = bm25.search(tokenize(question), top_k=top_k)
        return [self._bm25_chunks[idx] for idx, _score in hits]

    # ---- 入库阶段 ----

    def ingest_document(self, content: str, title: str = "") -> int:
        """入库单篇文档：切分 → 向量化 → 写入向量库，返回片段数。

        title 非空时先删除同名旧片段，重复入库不会产生重复数据。
        """
        if not content.strip():
            return 0
        if title:
            self._delete_by_metadata({"title": title})
        chunks = self.splitter.split_documents(
            [Document(page_content=content, metadata={"title": title})]
        )
        self.vectorstore.add_documents(chunks)
        self._invalidate_bm25()
        return len(chunks)

    def ingest_directory(self, path: str | Path) -> int:
        """批量入库目录下的 .txt/.md 文档，返回本次新增的片段数。

        按内容指纹做增量更新：未变化的文件跳过，变化的文件替换旧片段，
        目录中已删除的文档会从向量库中清理（无 source 的记录不受影响）。
        """
        # TODO: PDF/Docx 支持可接入 langchain-pypdf / langchain-docling
        root = Path(path)
        existing = self.vectorstore.get(include=["metadatas"])
        stored_ids: dict[str, list[str]] = {}
        stored_fingerprints: dict[str, set[str]] = {}
        for chunk_id, metadata in zip(
            existing.get("ids") or [], existing.get("metadatas") or []
        ):
            metadata = metadata or {}
            source = str(metadata.get("source") or "")
            stored_ids.setdefault(source, []).append(chunk_id)
            stored_fingerprints.setdefault(source, set()).add(
                str(metadata.get("fingerprint") or "")
            )

        count = 0
        seen_sources: set[str] = set()
        for file in sorted(root.rglob("*")):
            if not file.is_file() or file.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            content = _read_text(file)
            if not content.strip():
                continue
            source = file.relative_to(root).as_posix()
            seen_sources.add(source)
            fingerprint = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if stored_fingerprints.get(source) == {fingerprint}:
                continue
            self._delete_by_metadata({"source": source})
            docs = [
                Document(
                    page_content=content,
                    metadata={
                        "source": source,
                        "title": file.stem,
                        "fingerprint": fingerprint,
                    },
                )
            ]
            chunks = self.splitter.split_documents(docs)
            if not chunks:
                continue
            self.vectorstore.add_documents(chunks)
            count += len(chunks)

        # 清理目录中已删除文档的旧片段
        pruned = False
        for source, ids in stored_ids.items():
            if source and source not in seen_sources:
                self.vectorstore.delete(ids=ids)
                pruned = True
        if count or pruned:
            self._invalidate_bm25()
        return count

    # ---- 检索阶段 ----

    def retrieve(self, question: str, top_k: int = 5) -> list[SourceDocument]:
        """混合检索：向量召回 + BM25 关键词召回，用 RRF 融合后取 top_k。"""
        vector_hits = self.vectorstore.similarity_search_with_score(question, k=top_k)
        bm25_hits = self._bm25_retrieve(question, top_k)

        scores: dict[tuple[str, str], float] = {}
        docs: dict[tuple[str, str], Document] = {}
        for rank, (doc, _distance) in enumerate(vector_hits, start=1):
            key = (doc.metadata.get("source", ""), doc.page_content)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)
        for rank, (text, metadata) in enumerate(bm25_hits, start=1):
            key = (metadata.get("source", ""), text)
            docs.setdefault(key, Document(page_content=text, metadata=metadata))
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [
            SourceDocument(
                title=docs[key].metadata.get("title")
                or docs[key].metadata.get("source", ""),
                source=docs[key].metadata.get("source", ""),
                content=docs[key].page_content,
                score=round(score, 6),
            )
            for key, score in ranked[:top_k]
        ]

    # ---- 生成阶段 ----

    def generate(self, question: str, context: list[SourceDocument]) -> str:
        """基于检索到的上下文生成回答（LCEL 链：prompt | llm | parser）。"""
        if not context:
            return "未在政策文档中检索到相关内容，无法回答该问题。"

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是校园政策问答助手。请严格依据给定资料回答用户问题；"
                    "资料中没有的信息要明确说明，不要编造。回答时可用《来源》标注引用出处。",
                ),
                ("user", "资料：\n{context}\n\n问题：{question}"),
            ]
        )
        chain = prompt | self.llm | StrOutputParser()
        context_text = "\n\n".join(
            f"【片段 {i}｜来源：{c.source or c.title or '未知'}】\n{c.content}"
            for i, c in enumerate(context, 1)
        )
        return chain.invoke({"context": context_text, "question": question})

    # ---- 完整链路 ----

    def ask(self, request: AskRequest) -> AskResponse:
        """完整问答链路：检索 → 生成。"""
        sources = self.retrieve(request.question, request.top_k)
        answer = self.generate(request.question, sources)
        return AskResponse(answer=answer, sources=sources)
