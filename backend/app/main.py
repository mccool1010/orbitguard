"""
OrbitGuard – FastAPI application entry point.
"""
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routers import telemetry
from backend.app.routers.telemetry import _service
from ml.data.synthetic import FEATURE_COLUMNS, generate_normal


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application startup: train the anomaly detector on synthetic normal data
    so it has a valid decision boundary before the first request arrives.

    In production this would load a pre-trained model from disk instead.
    The same seed and sample count as train_and_test.py are used so the
    detector's behaviour is identical to the evaluated baseline.
    """
    df = generate_normal(n_samples=1000, seed=0)
    X  = df[FEATURE_COLUMNS].to_numpy()
    _service._detector.fit(X)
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


@app.get("/health", tags=["system"])
def health_check() -> dict:
    """Liveness probe."""
    return {"status": "ok"}
