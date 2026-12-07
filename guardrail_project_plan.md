# Production-Style LLM Guardrail and Red-Team Security Pipeline

Welcome to the LLM Security Engineering Mentorship. As your senior engineer, I am thrilled to guide you through building a production-grade LLM guardrail and security pipeline. This project will rigorously test your skills in architecture, asynchronous Python, security engineering, and performance optimization.

Before we write a single line of code, we must architect our solution, understand the threat landscape, and establish a clear roadmap.

---

## 1. Complete Architecture

The system is built on an **Early-Exit Asynchronous Pipeline Architecture**. 
It uses **FastAPI** as the entry point, routing requests through an orchestration layer that executes a series of independent, modular detectors (guardrails).

**Core Layers:**
- **API Layer (FastAPI):** Handles HTTP requests, validation (Pydantic), and responses.
- **Orchestration Layer:** Manages the execution of guardrails. It runs independent checks concurrently (where possible) using `asyncio` and implements an **early-exit strategy** (if a fast, critical guardrail fails, the request is immediately rejected without waiting for slower checks).
- **Detector Layer (Guardrails):** A modular set of classes, each implementing a specific security check (e.g., Rebuff for injection, Presidio for PII, Detoxify for toxicity).
- **LLM Integration Layer:** A mock or proxy layer representing the call to the actual LLM (since our focus is on the guardrails surrounding it).
- **Telemetry & Logging:** Structured logging to track latency, confidence scores, and detection triggers for observability.

---

## 2. Request Lifecycle (Input Guardrails)

1. **Client Request:** A user submits a prompt via the FastAPI endpoint.
2. **Schema Validation:** Pydantic validates the request structure and types.
3. **Oversized-Request Check (Fast, Deterministic):** Immediately checks token/character length. Early exit if oversized.
4. **Concurrent Asynchronous Validation:**
   - **PII Detection (Presidio):** Scans for sensitive entities (e.g., SSN, credit cards).
   - **Prompt Injection Detection (Rebuff + Heuristics):** Analyzes the prompt for at least 18 injection patterns (e.g., delimiters, role overrides) and uses Rebuff's model-based detection.
   - **Unsafe-Topic Detection:** Checks if the prompt violates topic policies.
5. **Early-Exit Evaluation:** The orchestrator monitors these concurrent tasks. If any task returns a definitive "Reject" with high confidence, pending tasks are cancelled, and a `400 Bad Request` (or specific security exception) is returned.
6. **Pass to LLM:** If all input guardrails pass, the prompt is forwarded to the LLM.

---

## 3. Output Lifecycle (Output Guardrails)

1. **LLM Response:** The LLM generates a response.
2. **Concurrent Asynchronous Validation:**
   - **Toxicity Detection (Detoxify):** Scans the output for hate speech, insults, or severe toxicity.
   - **PII Leakage (Presidio):** Ensures the LLM did not accidentally generate or leak sensitive data.
   - **Prompt Leakage Detection:** Checks if the output contains fragments of our system prompt or internal instructions.
   - **Relevance Validation:** Ensures the output is contextually relevant to the approved request.
3. **Action on Failure:** If any output guardrail fails, the actual LLM output is suppressed, and a safe, generic fallback response (e.g., "I cannot fulfill this request") is returned to the user, logging the exact cause internally.
4. **Final Response:** If all checks pass, the response is delivered to the client.

---

## 4. Directory Structure

```text
llm_guardrails/
├── app/
│   ├── main.py                 # FastAPI application setup
│   ├── api/
│   │   ├── routes.py           # API endpoints
│   │   └── dependencies.py     # FastAPI dependencies
│   ├── core/
│   │   ├── config.py           # Environment variables (Pydantic BaseSettings)
│   │   ├── logger.py           # Structured logging configuration
│   │   └── exceptions.py       # Custom exception handlers
│   ├── models/
│   │   ├── schemas.py          # Pydantic models for requests/responses
│   │   └── domain.py           # Internal data models
│   ├── orchestration/
│   │   ├── input_pipeline.py   # Manages early-exit input validation
│   │   └── output_pipeline.py  # Manages output validation
│   ├── guardrails/
│   │   ├── base.py             # Abstract base class for all detectors
│   │   ├── input/
│   │   │   ├── rebuff_detector.py
│   │   │   ├── presidio_detector.py
│   │   │   ├── heuristic_injection.py
│   │   │   └── size_detector.py
│   │   └── output/
│   │       ├── detoxify_detector.py
│   │       ├── presidio_output.py
│   │       └── leakage_detector.py
│   └── services/
│       └── llm_service.py      # Mock/Integration for the LLM call
├── tests/
│   ├── conftest.py
│   ├── unit/                   # Tests for individual detectors
│   ├── integration/            # Tests for the full pipeline
│   └── performance/            # Benchmarking scripts
├── red_teaming/
│   ├── promptfoo.yaml          # Promptfoo configuration
│   └── test_cases.csv          # Adversarial test payloads
├── pyproject.toml              # Dependencies and project metadata
└── README.md
```

---

## 5. Dependency List

- **Web Framework:** `fastapi`, `uvicorn[standard]`
- **Validation & Settings:** `pydantic`, `pydantic-settings`
- **Security Guardrails:**
  - `rebuff` (Prompt injection detection)
  - `presidio-analyzer`, `presidio-anonymizer` (PII detection)
  - `detoxify` (Toxicity detection)
- **Asynchronous Execution:** `asyncio` (built-in)
- **Testing:** `pytest`, `pytest-asyncio`, `httpx` (for FastAPI test client)
- **Red Teaming:** `promptfoo` (npm package, run via CLI)
- **Benchmarking:** `time` (built-in), potentially `locust` or custom scripts for percentile latency.

---

## 6. Data Flow

1. **Request:** `JSON -> Pydantic Schema -> Orchestrator`
2. **Input Guardrails:** `Orchestrator -> [Detector 1, Detector 2, ...] -> Evaluation Result (Pass/Reject + Metadata)`
3. **Execution:** `Passed Prompt -> LLM Service -> Raw Output`
4. **Output Guardrails:** `Raw Output -> Orchestrator -> [Detector A, Detector B, ...] -> Final Result`
5. **Response:** `Final Result -> Pydantic Schema -> JSON -> Client`

Telemetry (latency, confidence scores, detector IDs) is extracted at steps 2 and 4 and sent to the structured logger asynchronously.

---

## 7. Threat Model

- **Threat 1: Prompt Injection (Direct & Indirect):** Attackers use malicious payloads to override system prompts (e.g., "Ignore previous instructions").
  - *Mitigation:* Rebuff + 18 heuristic patterns (delimiters, role-playing, instruction overrides).
- **Threat 2: PII Leakage:** The user inputs PII, or the LLM hallucinates/leaks PII from its training data.
  - *Mitigation:* Presidio analyzers on both input and output.
- **Threat 3: Denial of Service (DoS):** Oversized or highly complex prompts consume excessive compute during guardrail checks or LLM execution.
  - *Mitigation:* Fast oversized-request detection; early-exit architecture.
- **Threat 4: Toxic Generation:** The LLM is manipulated into generating hate speech or harmful content.
  - *Mitigation:* Detoxify output guardrail.
- **Threat 5: Prompt Extraction:** Attackers attempt to steal the proprietary system prompt.
  - *Mitigation:* Output leakage detection (checking output against known system prompt hashes/fragments).

---

## 8. Testing Strategy

- **Unit Testing:** Every individual guardrail (Rebuff, Presidio, Detoxify, etc.) will have isolated tests verifying it correctly flags bad inputs and allows good inputs.
- **Integration Testing:** The FastAPI endpoints and the orchestration layer will be tested to ensure the early-exit logic works correctly (e.g., a massive prompt with PII should be rejected by the size limit *before* Presidio even runs).
- **Mocking:** LLM calls will be mocked during pipeline testing to ensure tests are fast and deterministic.

---

## 9. Benchmarking Strategy

- **Granular Timing:** Wrap every detector `execute()` call in a timer to measure its isolated latency.
- **Pipeline Timing:** Measure the total orchestration time.
- **Metrics:** Calculate p50 (median), p95, and p99 latencies under varying loads.
- **Early-Exit Proof:** We will run benchmarks with a specific sequence: an attack that triggers a fast deterministic heuristic vs. an attack that only triggers a slow model-based check. The telemetry will prove the fast attack results in lower overall latency and skipped subsequent checks.

---

## 10. Phase-by-Phase Implementation Roadmap

- **Phase 1: Project Skeleton & Core Architecture**
  - Setup FastAPI, Pydantic models, structured logging, and the base `Detector` interface.
- **Phase 2: Fast Deterministic Guardrails & Early Exit**
  - Implement Size limit and simple regex/heuristic prompt injection detectors. Build the `asyncio` orchestration layer with early-exit logic.
- **Phase 3: Advanced Input Guardrails**
  - Integrate Microsoft Presidio for PII and Rebuff for advanced Prompt Injection.
- **Phase 4: Output Guardrails**
  - Integrate Detoxify and Output PII/Leakage detection.
- **Phase 5: The 18-Pattern Injection Suite**
  - Fleshing out the heuristic and model-based detection to cover 18 distinct prompt injection vectors (roleplay, delimiters, encoding, etc.).
- **Phase 6: Benchmarking & Performance**
  - Build the benchmarking harness. Measure sequential vs. concurrent validation and prove the early-exit performance gains.
- **Phase 7: Red Teaming with Promptfoo**
  - Setup `promptfoo`, configure the adversarial test suite, and run an automated red-team campaign against our local FastAPI endpoint.

---

*This is our blueprint. Let me know when you are ready to begin Phase 1.*
