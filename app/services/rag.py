"""RAG 服务骨架：文档加载 → 切分 → 向量化 → 检索 → 生成。

当前为占位实现，各阶段留待接入具体组件（embedding 模型、向量库、LLM）。
"""

from dataclasses import dataclass, field

from app.schemas import AskRequest, AskResponse, SourceDocument


@dataclass
class RAGEngine:
    """检索增强生成引擎（骨架）。

    用法：
        engine = RAGEngine()
        engine.ask(AskRequest(question="研究生如何申请宿舍？"))
    """

    documents: list[str] = field(default_factory=list)
    index: object | None = None  # 向量索引占位

    def ingest_document(self, content: str, title: str = "") -> None:
        """入库单篇文档：切分 → 向量化 → 写入索引。"""
        # TODO: 接入文档加载与切分（如 langchain splitters）
        raise NotImplementedError("文档入库尚未实现")

    def ingest_directory(self, path: str) -> int:
        """批量入库目录下全部文档，返回文档数。"""
        # TODO: 遍历目录并解析 pdf/docx/md 等格式
        raise NotImplementedError("目录批量入库尚未实现")

    def retrieve(self, question: str, top_k: int = 5) -> list[SourceDocument]:
        """检索与问题最相关的 top_k 个片段。"""
        # TODO: 问题向量化 + 相似度检索（接入向量库）
        return []

    def generate(self, question: str, context: list[SourceDocument]) -> str:
        """基于检索到的上下文生成回答。"""
        # TODO: 组装 prompt 并调用 LLM
        return f"（骨架占位）已收到问题：{question}。RAG 检索与生成尚未实现。"

    def ask(self, request: AskRequest) -> AskResponse:
        """完整问答链路：检索 → 生成。"""
        sources = self.retrieve(request.question, request.top_k)
        answer = self.generate(request.question, sources)
        return AskResponse(answer=answer, sources=sources)
