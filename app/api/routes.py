import uuid
from fastapi import APIRouter, Depends, Request
from app.models.schemas import ChatRequest, ChatResponse, HealthResponse
from app.orchestration.pipeline import GuardrailPipeline
from app.api.dependencies import get_pipeline
from app.core.logger import logger

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok")

@router.post("/chat", response_model=ChatResponse)
async def chat(
    chat_request: ChatRequest,
    raw_request: Request,
    pipeline: GuardrailPipeline = Depends(get_pipeline),
):
    request_id = raw_request.headers.get("X-Request-ID") or str(uuid.uuid4())
    logger.info(f"Received chat request from user: {chat_request.user_id} (request_id={request_id})")
    
    # Complete end-to-end request lifecycle with privacy-safe audit record
    response_text, audit_record = await pipeline.run_with_audit(
        prompt=chat_request.prompt,
        request_id=request_id,
        user_id=chat_request.user_id,
    )
    
    return ChatResponse(
        response=response_text,
        request_id=request_id,
    )
