"""
AnomalyService – thin bridge between the FastAPI layer and the ML detector.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from backend.app.models.telemetry import (
    AnomalyEvidenceModel,
    AnomalyExplanationModel,
    AnomalyResult,
    ChannelEvidenceModel,
    LlmMetaModel,
    PerformanceMetrics,
    TelemetryReading,
)
from backend.app.services.event_logger import event_logger
from backend.app.services.llm_service import FALLBACK_PREFIX, BaseLLMService
from ml.data.synthetic import generate_normal
from ml.detector.isolation_forest import IsolationForestDetector
from ml.evidence.builder import DEFAULT_BUILDER

logger = logging.getLogger(__name__)

# Channels fed into the model (must match TelemetryReading fields)
FEATURE_CHANNELS = [
    "battery_voltage",
    "temperature_c",
    "attitude_error_deg",
    "signal_strength_dbm",
]

_MODEL_FILENAME = "isolation_forest.joblib"

# Decision threshold: IsolationForest scores < 0 are anomalies
ANOMALY_THRESHOLD = 0.0


def _load_or_train(model_dir: Path, contamination: float) -> IsolationForestDetector:
    """
    Return a trained IsolationForestDetector.

    If a saved model exists at ``model_dir/_MODEL_FILENAME``, load and return
    it.  Otherwise train a fresh detector on 2 000 synthetic normal samples,
    save it, and return it.  This runs once at API startup.
    """
    model_path = model_dir / _MODEL_FILENAME
    if model_path.exists():
        logger.info("Loading anomaly detector from %s", model_path)
        return IsolationForestDetector.load(model_path)

    logger.info("No saved model found — training on synthetic data…")
    detector = IsolationForestDetector(
        feature_names=FEATURE_CHANNELS,
        contamination=contamination,
    )
    df = generate_normal(n_samples=2_000, seed=0)
    detector.fit(df[FEATURE_CHANNELS].to_numpy())
    model_dir.mkdir(parents=True, exist_ok=True)
    detector.save(model_path)
    logger.info("Model trained and saved to %s", model_path)
    return detector


class AnomalyService:
    """
    Owns the detector instance and translates domain objects to/from numpy.

    Parameters
    ----------
    llm_service
        Optional LLM service for generating explanations.  Pass None (default)
        to skip explanation generation entirely; pass MockLLMService() for
        deterministic offline explanations; pass WatsonxLLMService() for live
        IBM watsonx.ai calls.
    """

    def __init__(self, llm_service: Optional[BaseLLMService] = None) -> None:
        from backend.app.config import settings  # local import avoids circular dep
        self._detector = _load_or_train(settings.model_dir, settings.anomaly_contamination)
        self._llm      = llm_service
        self._model_version = settings.model_version

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, reading: TelemetryReading) -> AnomalyResult:
        """
        Run the detector on a single TelemetryReading.

        Detection is always performed by the Isolation Forest.
        Evidence and explanation are populated only when is_anomaly=True.

        flagged_channels is derived from evidence.significant_signals so
        that it agrees with the evidence layer and the LLM explanation.
        The Isolation Forest's internal _flag_channels heuristic is based
        on model-global feature importances and does not reflect the actual
        values in the incoming reading, so it is not used here.
        """
        t_total_start = time.perf_counter()

        # --- Preprocessing ---
        t_preprocess_start = time.perf_counter()
        features = [getattr(reading, ch) for ch in FEATURE_CHANNELS]
        t_preprocess_end = time.perf_counter()

        # --- Inference ---
        t_inference_start = time.perf_counter()
        try:
            is_anomaly, score, _unused_flagged = self._detector.predict_single(features)
        except Exception as exc:
            logger.error("Model inference failed: %s", exc)
            # Log the error event
            event_logger.log_error(
                spacecraft_id=reading.spacecraft_id,
                error_type="inference_failure",
                error_message=str(exc),
                model_version=self._model_version,
            )
            raise RuntimeError(f"Model inference failed: {exc}") from exc
        t_inference_end = time.perf_counter()

        evidence         = None
        explanation      = None
        llm_meta         = None
        flagged_channels: list[str] = []
        t_evidence_ms    = 0.0
        t_explanation_ms = 0.0
        severity         = None
        affected_subsystem = None
        llm_provider     = None

        if is_anomaly:
            # --- Evidence building ---
            t_evidence_start = time.perf_counter()
            raw = {ch: getattr(reading, ch) for ch in FEATURE_CHANNELS}
            try:
                ev  = DEFAULT_BUILDER.build(raw)
                evidence = AnomalyEvidenceModel(
                    channels=[
                        ChannelEvidenceModel(**ch.__dict__)
                        for ch in ev.channels
                    ],
                    significant_signals=ev.significant_signals,
                    significance_threshold=ev.significance_threshold,
                )
                # Derive flagged_channels directly from the evidence layer so that
                # flagged_channels, evidence.significant_signals, and the LLM
                # explanation all agree about which channels caused the alert.
                flagged_channels = ev.significant_signals
            except Exception as exc:
                logger.error("Evidence building failed: %s", exc)
                # Continue without evidence rather than crashing
            t_evidence_end = time.perf_counter()
            t_evidence_ms = (t_evidence_end - t_evidence_start) * 1000

            # --- LLM Explanation ---
            t_explanation_start = time.perf_counter()
            if self._llm is not None and ev is not None:
                try:
                    expl = self._llm.explain(ev)
                    explanation = AnomalyExplanationModel(
                        affected_subsystem=expl.affected_subsystem,
                        summary=expl.summary,
                        severity=expl.severity,
                        confidence=expl.confidence,
                        recommended_actions=expl.recommended_actions,
                    )
                    severity = expl.severity
                    affected_subsystem = expl.affected_subsystem

                    # Determine which engine actually produced the explanation.
                    # If the summary carries the fallback prefix the watsonx call
                    # failed and _fallback_explanation() was used instead.
                    is_fallback = expl.summary.startswith(FALLBACK_PREFIX)
                    if is_fallback:
                        llm_meta = LlmMetaModel(
                            provider="fallback",
                            display_name="LLM unavailable · Deterministic fallback",
                            model_id=None,
                        )
                        llm_provider = "fallback"
                    elif self._llm.provider == "watsonx":
                        llm_meta = LlmMetaModel(
                            provider="watsonx",
                            display_name=f"Powered by IBM watsonx.ai · {self._llm.model_id or 'Granite'}",
                            model_id=self._llm.model_id,
                        )
                        llm_provider = "watsonx"
                    else:
                        llm_meta = LlmMetaModel(
                            provider="mock",
                            display_name="Powered by MockLLM · Deterministic analysis",
                            model_id=None,
                        )
                        llm_provider = "mock"
                except Exception as exc:
                    logger.error("LLM explanation failed: %s", exc)
                    # Continue without explanation rather than crashing
            t_explanation_end = time.perf_counter()
            t_explanation_ms = (t_explanation_end - t_explanation_start) * 1000

        t_total_end = time.perf_counter()

        # --- Timing ---
        preprocessing_ms = (t_preprocess_end - t_preprocess_start) * 1000
        inference_ms     = (t_inference_end - t_inference_start) * 1000
        total_ms         = (t_total_end - t_total_start) * 1000

        performance = PerformanceMetrics(
            preprocessing_ms=round(preprocessing_ms, 2),
            inference_ms=round(inference_ms, 2),
            evidence_ms=round(t_evidence_ms, 2),
            explanation_ms=round(t_explanation_ms, 2),
            total_ms=round(total_ms, 2),
        )

        # --- Event logging ---
        event_logger.log_prediction(
            spacecraft_id=reading.spacecraft_id,
            is_anomaly=is_anomaly,
            anomaly_score=score,
            flagged_channels=flagged_channels,
            processing_time_ms=total_ms,
            model_version=self._model_version,
            severity=severity,
            affected_subsystem=affected_subsystem,
            llm_provider=llm_provider,
        )

        return AnomalyResult(
            spacecraft_id=reading.spacecraft_id,
            timestamp=reading.timestamp,
            is_anomaly=is_anomaly,
            anomaly_score=score,
            flagged_channels=flagged_channels,
            evidence=evidence,
            explanation=explanation,
            llm_meta=llm_meta if explanation is not None else None,
            model_version=self._model_version,
            anomaly_threshold=ANOMALY_THRESHOLD,
            performance=performance,
        )
