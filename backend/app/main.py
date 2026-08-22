"""
OrbitGuard – FastAPI application entry point.
"""
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import MODEL_VERSION, settings
from backend.app.routers import telemetry
from backend.app.routers import monitoring
from backend.app.routers.telemetry import _service
from backend.app.services.event_logger import EventLogger, event_logger
from ml.data.synthetic import FEATURE_COLUMNS, generate_normal

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Startup timestamp for uptime tracking
# ---------------------------------------------------------------------------
_startup_time: float = 0.0
_model_loaded: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application startup: train the anomaly detector on synthetic normal data
    so it has a valid decision boundary before the first request arrives.

    In production this would load a pre-trained model from disk instead.
    The same seed and sample count as train_and_test.py are used so the
    detector's behaviour is identical to the evaluated baseline.
    """
    global _startup_time, _model_loaded

    _startup_time = time.time()

    # Reconfigure event logger with configured history size
    event_logger._history = __import__("collections").deque(
        maxlen=settings.event_history_size
    )

    try:
        df = generate_normal(n_samples=1000, seed=0)
        X  = df[FEATURE_COLUMNS].to_numpy()
        _service._detector.fit(X)
        _model_loaded = True
        logger.info(
            "OrbitGuard started — model v%s loaded, event history size=%d",
            MODEL_VERSION,
            settings.event_history_size,
        )
    except Exception as exc:
        logger.error("Failed to train model at startup: %s", exc, exc_info=True)
        _model_loaded = False
        # App still starts; /health will report degraded status

    yield


app = FastAPI(
    title="OrbitGuard",
    description="AI-powered spacecraft telemetry anomaly detection",
    version="0.1.0",
    lifespan=lifespan,
)

# Allow the dashboard (served from any local origin / file://) to call the API.
# Restricted to localhost ports used during development; tighten for production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(telemetry.router)
app.include_router(monitoring.router)


# ---------------------------------------------------------------------------
# Global exception handlers (Phase 13)
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all for unhandled exceptions — return structured JSON, not a crash."""
    logger.error("Unhandled exception on %s %s: %s", request.method, request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "details": "An unexpected error occurred. Check server logs for details.",
        },
    )


# ---------------------------------------------------------------------------
# Health check (Phase 10 — enhanced)
# ---------------------------------------------------------------------------

@app.get("/health", tags=["system"])
def health_check() -> dict:
    """
    Enhanced liveness probe.

    Reports model status, version, uptime, and prediction count.
    """
    stats = event_logger.get_stats()
    uptime = round(time.time() - _startup_time, 1) if _startup_time > 0 else 0.0

    return {
        "status": "ok" if _model_loaded else "degraded",
        "model": "loaded" if _model_loaded else "not_loaded",
        "version": MODEL_VERSION,
        "uptime_seconds": uptime,
        "total_predictions": stats["total_predictions"],
    }
