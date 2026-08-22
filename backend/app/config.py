"""
Application configuration loaded from environment variables / .env file.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


# ---------------------------------------------------------------------------
# Model version — flows into prediction logs, health check, monitoring
# ---------------------------------------------------------------------------
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")


class Settings:
    """Central settings object.  Add fields here as the project grows."""

    # --- API ---
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"

    # --- Paths ---
    project_root: Path = Path(__file__).resolve().parents[2]
    model_dir: Path = project_root / "ml" / "models"
    data_dir: Path = project_root / "data"

    # --- ML ---
    anomaly_contamination: float = float(os.getenv("ANOMALY_CONTAMINATION", "0.05"))
    model_version: str = MODEL_VERSION

    # --- LLM (IBM watsonx.ai) ---
    # Set llm_enabled=True (via env var) to activate real LLM calls.
    # Leave False during development/testing to use MockLLMService instead.
    llm_enabled: bool = os.getenv("LLM_ENABLED", "false").lower() == "true"
    watsonx_api_key: str = os.getenv("WATSONX_API_KEY", "")
    watsonx_project_id: str = os.getenv("WATSONX_PROJECT_ID", "")
    watsonx_url: str = os.getenv("IBM_WATSONX_URL", os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"))
    watsonx_model_id: str = os.getenv("WATSONX_MODEL_ID", "ibm/granite-3-3-8b-instruct")

    # --- Monitoring ---
    event_history_size: int = int(os.getenv("EVENT_HISTORY_SIZE", "100"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
