import pytest
from app.services.llm_provider import MockLLMProvider
from app.core.config import settings

@pytest.mark.asyncio
async def test_mock_llm_provider():
    provider = MockLLMProvider()
    prompt = "Test prompt"
    response = await provider.generate(prompt)
    assert settings.mock_llm_response in response
    assert prompt in response
