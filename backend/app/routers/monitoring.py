"""
Monitoring router – dashboard data endpoints for OrbitGuard.

Provides system status, prediction metrics, and recent event history
for an AI monitoring dashboard without requiring a separate database.
"""
from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter

from backend.app.config import MODEL_VERSION, settings
from backend.app.services.event_logger import event_logger

router = APIRouter(prefix="/monitoring", tags=["monitoring"])

# Track when the API started (set during module import at startup)
_start_time = time.time()


@router.get("/status")
def system_status() -> dict[str, Any]:
    """
    System status overview.

    Returns model status, API uptime, and configuration metadata.
    """
    from backend.app.routers.telemetry import _service

    model_loaded = _service._detector._is_trained
    uptime_seconds = round(time.time() - _start_time, 1)

    return {
        "status": "healthy" if model_loaded else "degraded",
        "model": {
            "status": "loaded" if model_loaded else "not_loaded",
            "version": MODEL_VERSION,
            "type": "IsolationForest",
        },
        "api": {
            "status": "running",
            "uptime_seconds": uptime_seconds,
        },
        "llm": {
            "enabled": settings.llm_enabled,
            "provider": "watsonx" if settings.llm_enabled else "mock",
        },
    }


@router.get("/metrics")
def prediction_metrics() -> dict[str, Any]:
    """
    Aggregated prediction metrics.

    Returns total predictions, anomaly rate, average inference time, etc.
    """
    stats = event_logger.get_stats()
    return {
        "predictions": {
            "total": stats["total_predictions"],
            "anomalies": stats["total_anomalies"],
            "anomaly_rate": stats["anomaly_rate"],
        },
        "errors": {
            "total": stats["total_errors"],
        },
        "performance": {
            "avg_inference_ms": stats["avg_inference_ms"],
        },
        "model_version": MODEL_VERSION,
    }


@router.get("/events")
def recent_events(limit: int = 20) -> dict[str, Any]:
    """
    Recent prediction and error events (newest first).

    Parameters
    ----------
    limit : int
        Maximum number of events to return (default 20, max 100).
    """
    limit = max(1, min(limit, 100))
    events = event_logger.get_recent(n=limit)
    return {
        "events": events,
        "count": len(events),
        "limit": limit,
    }


@router.get("/events/summary")
def events_summary() -> dict[str, Any]:
    """
    Summary of recent events for quick dashboard display.

    Returns the last 5 events plus aggregate stats.
    """
    stats = event_logger.get_stats()
    recent = event_logger.get_recent(n=5)

    # Count anomalies vs nominal in recent events
    recent_anomalies = sum(1 for e in recent if e.get("is_anomaly"))
    recent_nominal = len(recent) - recent_anomalies

    return {
        "recent_events": recent,
        "recent_anomalies": recent_anomalies,
        "recent_nominal": recent_nominal,
        "total_stats": stats,
        "model_version": MODEL_VERSION,
    }
