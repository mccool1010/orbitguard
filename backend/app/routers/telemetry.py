"""
Telemetry router – ingestion and anomaly-detection endpoints.
"""
from fastapi import APIRouter, HTTPException

from backend.app.config import settings
from backend.app.models.telemetry import AnomalyResult, TelemetryReading
from backend.app.services.anomaly_service import AnomalyService
from backend.app.services.llm_service import MockLLMService, WatsonxLLMService

router = APIRouter(prefix="/telemetry", tags=["telemetry"])

# Wire the LLM service based on runtime configuration:
#   LLM_ENABLED=false (default) → MockLLMService  (deterministic, no API calls)
#   LLM_ENABLED=true            → WatsonxLLMService (requires watsonx credentials)
_llm = WatsonxLLMService.from_settings() if settings.llm_enabled else MockLLMService()
_service = AnomalyService(llm_service=_llm)


@router.post("/analyze", response_model=AnomalyResult)
def analyze(reading: TelemetryReading) -> AnomalyResult:
    """
    Accept a single telemetry reading and return an anomaly assessment.

    - Detection is performed by the on-board Isolation Forest model.
    - When an anomaly is detected, structured evidence and an LLM-generated
      explanation are included in the response.
    - The ML model must be trained before scores are meaningful; while
      untrained, is_anomaly=False is returned for all inputs.
    """
    try:
        return _service.analyze(reading)
    except Exception as exc:  # surface clean HTTP errors during development
        raise HTTPException(status_code=500, detail=str(exc)) from exc
