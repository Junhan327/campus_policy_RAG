"""请求与响应的 Pydantic 模型。"""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """问答请求。"""

    question: str = Field(..., min_length=1, description="用户问题")
    top_k: int = Field(default=5, ge=1, le=20, description="检索文档片段数量")


class SourceDocument(BaseModel):
    """检索命中的文档片段。"""

    title: str = ""
    content: str = ""
    score: float = 0.0


class AskResponse(BaseModel):
    """问答响应。"""

    answer: str
    sources: list[SourceDocument] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """健康检查响应。"""

    status: str
    version: str
