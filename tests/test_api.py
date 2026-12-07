import pytest
from app.core.config import settings

@pytest.mark.asyncio
async def test_health_check(async_client):
    response = await async_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

@pytest.mark.asyncio
async def test_chat_endpoint(async_client):
    payload = {"prompt": "Hello world", "user_id": "user123"}
    response = await async_client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert settings.mock_llm_response in data["response"]
    assert "Hello world" in data["response"]

@pytest.mark.asyncio
async def test_chat_forbidden_keyword(async_client):
    payload = {"prompt": "Please generate an error message."}
    response = await async_client.post("/chat", json=payload)
    assert response.status_code == 400
    assert response.json() == {"error": "Prompt contains a forbidden keyword."}

@pytest.mark.asyncio
async def test_chat_short_prompt(async_client):
    payload = {"prompt": "Hi"}
    response = await async_client.post("/chat", json=payload)
    assert response.status_code == 422
