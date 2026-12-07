from presidio_analyzer import AnalyzerEngine
from app.guardrails.base import Guardrail, GuardrailResult, GuardrailCategory
from app.core.config import settings
from app.core.logger import logger
import asyncio

# Initialize globally to avoid loading the NLP model on every request
analyzer = AnalyzerEngine()

class PresidioPIIDetector(Guardrail):
    def __init__(self, name: str = "presidio_pii", category: GuardrailCategory = GuardrailCategory.PII):
        self.name = name
        self.category = category

    async def _execute(self, data: str) -> GuardrailResult:
        # Run presidio analysis synchronously in a thread pool to avoid blocking async loop
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: analyzer.analyze(
                text=data,
                entities=settings.pii_entities,
                language='en'
            )
        )
        
        # Filter results based on confidence threshold
        confident_results = [r for r in results if r.score >= settings.pii_confidence_threshold]
        
        if confident_results:
            # We never log the raw text, only the entity type and score
            entities_found = [f"{r.entity_type} (score: {r.score:.2f})" for r in confident_results]
            logger.warning(f"PII detected. Entities: {entities_found}")
            
            # Redact reason so we don't leak PII back in the API error
            found_types = list(set([r.entity_type for r in confident_results]))
            return GuardrailResult(
                passed=False,
                blocked=True,
                detector_name=self.name,
                category=self.category,
                reason=f"Detected sensitive information: {', '.join(found_types)}",
                confidence=max([r.score for r in confident_results]),
                metadata={"detected_types": found_types}
            )

        return GuardrailResult(passed=True, blocked=False, detector_name=self.name, category=self.category)
