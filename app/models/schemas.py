from pydantic import BaseModel, Field
from typing import Optional

class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=5, description="The user's input prompt")
    user_id: Optional[str] = Field(None, description="Optional user identifier")

class ChatResponse(BaseModel):
    response: str
    status: str = "success"
    request_id: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
