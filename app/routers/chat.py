"""问答路由。"""

import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas import AskRequest, AskResponse
from app.services.rag import RAGEngine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    engine: RAGEngine = request.app.state.rag_engine
    try:
        return engine.ask(payload)
    except Exception as exc:
        logger.exception("问答处理失败")
        raise HTTPException(
            status_code=502, detail=f"问答服务调用失败：{exc}"
        ) from exc