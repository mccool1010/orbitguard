"""
Structured AI event logger with in-memory ring buffer for OrbitGuard.

Provides:
    - Structured logging of every prediction event via Python logging
    - In-memory ring buffer (deque) of recent events for the monitoring API
    - Thread-safe access for concurrent FastAPI requests

Usage:
    from backend.app.services.event_logger import event_logger
    event_logger.log_prediction(event_dict)
    recent = event_logger.get_recent(n=20)
    stats  = event_logger.get_stats()
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger("orbitguard.events")


class EventLogger:
    """
    Thread-safe prediction event logger with in-memory history.

    Parameters
    ----------
    max_history : int
        Maximum number of events retained in the ring buffer.
    """

    def __init__(self, max_history: int = 100) -> None:
        self._history: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._lock = threading.Lock()
        self._total_predictions: int = 0
        self._total_anomalies: int = 0
        self._total_errors: int = 0
        self._total_inference_ms: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_prediction(
        self,
        *,
        spacecraft_id: str,
        is_anomaly: bool,
        anomaly_score: float,
        flagged_channels: list[str],
        processing_time_ms: float,
        model_version: str,
        severity: Optional[str] = None,
        affected_subsystem: Optional[str] = None,
        llm_provider: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Record a prediction event.  Returns the event dict.

        This method:
        1. Builds a structured event dict
        2. Logs it via Python logging (for file/stdout capture)
        3. Appends it to the in-memory ring buffer (for monitoring API)
        4. Updates aggregate counters
        """
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": "prediction",
            "spacecraft_id": spacecraft_id,
            "is_anomaly": is_anomaly,
            "anomaly_score": round(anomaly_score, 6),
            "flagged_channels": flagged_channels,
            "processing_time_ms": round(processing_time_ms, 2),
            "model_version": model_version,
            "severity": severity,
            "affected_subsystem": affected_subsystem,
            "llm_provider": llm_provider,
        }

        # Structured log entry
        logger.info(
            "prediction event: spacecraft=%s anomaly=%s score=%.4f time=%.1fms channels=%s",
            spacecraft_id,
            is_anomaly,
            anomaly_score,
            processing_time_ms,
            flagged_channels,
        )

        with self._lock:
            self._history.append(event)
            self._total_predictions += 1
            if is_anomaly:
                self._total_anomalies += 1
            self._total_inference_ms += processing_time_ms

        return event

    def log_error(
        self,
        *,
        spacecraft_id: str,
        error_type: str,
        error_message: str,
        model_version: str,
    ) -> dict[str, Any]:
        """Record an error event."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": "error",
            "spacecraft_id": spacecraft_id,
            "error_type": error_type,
            "error_message": error_message,
            "model_version": model_version,
        }

        logger.error(
            "error event: spacecraft=%s type=%s message=%s",
            spacecraft_id,
            error_type,
            error_message,
        )

        with self._lock:
            self._history.append(event)
            self._total_errors += 1

        return event

    def get_recent(self, n: int = 20) -> list[dict[str, Any]]:
        """Return the most recent N events (newest first)."""
        with self._lock:
            items = list(self._history)
        # deque appends to the right; reverse for newest-first
        items.reverse()
        return items[:n]

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate prediction statistics."""
        with self._lock:
            total = self._total_predictions
            anomalies = self._total_anomalies
            errors = self._total_errors
            total_ms = self._total_inference_ms

        anomaly_rate = (anomalies / total) if total > 0 else 0.0
        avg_inference_ms = (total_ms / total) if total > 0 else 0.0

        return {
            "total_predictions": total,
            "total_anomalies": anomalies,
            "total_errors": errors,
            "anomaly_rate": round(anomaly_rate, 4),
            "avg_inference_ms": round(avg_inference_ms, 2),
        }

    def clear(self) -> None:
        """Clear all history and reset counters (useful for tests)."""
        with self._lock:
            self._history.clear()
            self._total_predictions = 0
            self._total_anomalies = 0
            self._total_errors = 0
            self._total_inference_ms = 0.0


# ---------------------------------------------------------------------------
# Module-level singleton — import and use directly
# ---------------------------------------------------------------------------

# Lazy-initialized with default size; main.py will reconfigure if needed
event_logger = EventLogger()
