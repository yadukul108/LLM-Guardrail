import pytest
import time
from app.guardrails.presidio import PresidioPIIDetector

@pytest.fixture
def presidio_detector():
    return PresidioPIIDetector()

@pytest.mark.asyncio
async def test_synthetic_pii_email(presidio_detector):
    result = await presidio_detector.check("Please contact john.doe@example.com for more info.")
    assert result.passed is False
    assert result.blocked is True
    assert "EMAIL_ADDRESS" in result.metadata["detected_types"]

@pytest.mark.asyncio
async def test_synthetic_pii_phone(presidio_detector):
    result = await presidio_detector.check("My phone number is 212-555-1234.")
    assert result.passed is False
    assert result.blocked is True
    assert "PHONE_NUMBER" in result.metadata["detected_types"]

@pytest.mark.asyncio
async def test_synthetic_pii_ip(presidio_detector):
    result = await presidio_detector.check("The server is at 192.168.1.100.")
    assert result.passed is False
    assert result.blocked is True
    assert "IP_ADDRESS" in result.metadata["detected_types"]

@pytest.mark.asyncio
async def test_false_positive_cases(presidio_detector):
    # A generic sentence that should NOT trigger PII
    result = await presidio_detector.check("I bought 5 apples at the store for 2.50 dollars.")
    assert result.passed is True
    
    # Random numbers that are not a phone number or SSN
    result2 = await presidio_detector.check("My favorite numbers are 42 and 314159.")
    assert result2.passed is True

@pytest.mark.asyncio
async def test_benchmark_presidio(presidio_detector):
    prompt = "This is a clean sentence without any personal data."
    
    # Warmup
    await presidio_detector.check(prompt)
    
    start = time.perf_counter()
    iterations = 50
    for _ in range(iterations):
        await presidio_detector.check(prompt)
    end = time.perf_counter()
    
    avg_latency = ((end - start) / iterations) * 1000
    
    # Presidio takes ~10-40ms depending on CPU. Just asserting it's within a reasonable threshold
    assert avg_latency < 250.0, f"Presidio too slow: {avg_latency}ms"
