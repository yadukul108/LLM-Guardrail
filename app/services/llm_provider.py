from abc import ABC, abstractmethod
import asyncio
from app.core.config import settings
from app.core.logger import logger
from app.core.exceptions import SecurityException

class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, prompt: str) -> str:
        pass

class MockLLMProvider(LLMProvider):
    def __init__(self, response: str | None = None):
        self.response = response

    async def generate(self, prompt: str) -> str:
        logger.info(f"MockLLMProvider processing prompt: {prompt[:50]}...")
        if "error" in prompt.lower():
            raise SecurityException(detail="Prompt contains a forbidden keyword.", status_code=400)
        # Simulate network latency
        await asyncio.sleep(0.01)
        if self.response is not None:
            return self.response
        return f"{settings.mock_llm_response} (Echo: {prompt})"
