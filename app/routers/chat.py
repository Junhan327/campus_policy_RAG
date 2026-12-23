"""问答路由。"""

from fastapi import APIRouter, Request

from app.schemas import AskRequest, AskResponse
from app.services.rag import RAGEngine

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    engine: RAGEngine = request.app.state.rag_engine
    return engine.ask(payload)
