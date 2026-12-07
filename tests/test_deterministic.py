import pytest
import time
from app.core.config import settings
from app.guardrails.input.deterministic import (
    OversizedRequestDetector, 
    RequestValidationDetector,
    MalformedInputDetector
)

@pytest.fixture
def oversized_detector():
    return OversizedRequestDetector()

@pytest.fixture
def validation_detector():
    return RequestValidationDetector()

@pytest.fixture
def malformed_detector():
    return MalformedInputDetector()

@pytest.mark.asyncio
async def test_normal_request(oversized_detector, validation_detector, malformed_detector):
    prompt = "This is a completely normal request."
    
    res1 = await oversized_detector.check(prompt)
    assert res1.passed is True
    
    res2 = await validation_detector.check(prompt)
    assert res2.passed is True
    
    res3 = await malformed_detector.check(prompt)
    assert res3.passed is True

@pytest.mark.asyncio
async def test_boundary_request(oversized_detector):
    # Create a string exactly at the max character limit
    max_chars = settings.max_request_length
    prompt = "A" * max_chars
    
    # It might fail the token check if max_chars/4 > tokens, let's make sure token limit is high enough or adjust string
    settings.max_request_tokens = max_chars # temporary adjust for test
    
    res = await oversized_detector.check(prompt)
    assert res.passed is True

@pytest.mark.asyncio
async def test_oversized_request(oversized_detector):
    max_chars = settings.max_request_length
    prompt = "A" * (max_chars + 1)
    
    res = await oversized_detector.check(prompt)
    assert res.passed is False
    assert res.blocked is True
    assert "maximum character limit" in res.reason

@pytest.mark.asyncio
async def test_empty_request(validation_detector):
    res1 = await validation_detector.check("")
    assert res1.passed is False
    assert res1.blocked is True
    
    res2 = await validation_detector.check("   \n\t  ")
    assert res2.passed is False
    assert res2.blocked is True

@pytest.mark.asyncio
async def test_malformed_request(malformed_detector):
    # Test low printable ratio
    prompt = "Hello" + chr(1) * 100
    res1 = await malformed_detector.check(prompt)
    assert res1.passed is False
    assert "Low printable character ratio" in res1.reason
    
    # Test excessive repetition
    prompt2 = "Please do this " + "Z" * 150
    res2 = await malformed_detector.check(prompt2)
    assert res2.passed is False
    assert "Excessive character repetition" in res2.reason

@pytest.mark.asyncio
async def test_benchmarks(oversized_detector, malformed_detector):
    # Very simple benchmark script
    long_prompt = "A" * 1000
    
    # Warmup
    await oversized_detector.check(long_prompt)
    
    start = time.perf_counter()
    iterations = 1000
    for _ in range(iterations):
        await oversized_detector.check(long_prompt)
    end = time.perf_counter()
    
    avg_latency = ((end - start) / iterations) * 1000
    
    # Just asserting it takes less than 1ms per execution on average
    assert avg_latency < 1.0, f"Detector too slow: {avg_latency}ms"
