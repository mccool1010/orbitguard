# OrbitGuard

AI-powered spacecraft telemetry anomaly detection — IBM AI Builders Challenge.

## Overview

OrbitGuard ingests real-time (or batched) spacecraft telemetry, runs an
Isolation Forest model to flag anomalous readings, and surfaces results through
a FastAPI REST interface.  A second phase will add an LLM-generated natural-
language explanation for every flagged event using IBM watsonx.ai.

## Project structure

```
orbitguard/
├── backend/
│   └── app/
│       ├── main.py          # FastAPI app + /health endpoint
│       ├── config.py        # Settings loaded from environment variables
│       ├── models/
│       │   └── telemetry.py # Pydantic schemas (TelemetryReading, AnomalyResult)
│       ├── routers/
│       │   └── telemetry.py # POST /telemetry/analyze
│       └── services/
│           └── anomaly_service.py  # Bridges API ↔ ML detector
├── ml/
│   ├── detector/
│   │   └── isolation_forest.py     # IsolationForestDetector (fit / predict / save / load)
│   ├── data/
│   │   └── synthetic.py            # Synthetic telemetry generator (dev/test)
│   └── scripts/
│       └── train_and_test.py       # Smoke-test script
├── data/
│   ├── raw/                 # (gitignored) raw telemetry CSVs
│   └── processed/           # (gitignored) feature-engineered datasets
├── docs/                    # Architecture diagrams, ADRs
├── frontend/                # Dashboard (Phase 2)
├── .env.example             # Environment variable template
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. Activate the virtual environment
.\\venv\\Scripts\\Activate.ps1          # Windows PowerShell

# 2. (Optional) copy env template
copy .env.example .env

# 3. Smoke-test the ML pipeline
python -m ml.scripts.train_and_test

# 4. Start the API server
uvicorn backend.app.main:app --reload

# 5. Open the interactive docs
#    http://127.0.0.1:8000/docs
```

## API

| Method | Path                  | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | `/health`             | Liveness probe                       |
| POST   | `/telemetry/analyze`  | Analyze one telemetry snapshot       |

### Example request

```json
POST /telemetry/analyze
{
  "spacecraft_id": "SC-001",
  "timestamp": "2025-01-15T10:30:00Z",
  "battery_voltage": 28.4,
  "temperature_c": 22.1,
  "attitude_error_deg": 0.05,
  "signal_strength_dbm": -85.0
}
```

### Example response

```json
{
  "spacecraft_id": "SC-001",
  "timestamp": "2025-01-15T10:30:00Z",
  "is_anomaly": false,
  "anomaly_score": 0.12,
  "flagged_channels": [],
  "explanation": null
}
```

## Telemetry channels

| Channel               | Unit  | Normal range      |
|-----------------------|-------|-------------------|
| `battery_voltage`     | V     | 27.9 – 29.1       |
| `temperature_c`       | °C    | 16 – 28           |
| `attitude_error_deg`  | deg   | 0.01 – 0.09       |
| `signal_strength_dbm` | dBm   | −94 – −76         |

## Roadmap

- **Phase 1 (current)** – ML anomaly detection + REST API
- **Phase 2** – IBM watsonx.ai LLM integration for anomaly explanation
- **Phase 3** – Real-time streaming ingestion + frontend dashboard

## Configuration

Copy `.env.example` to `.env` and adjust values as needed.

| Variable                  | Default    | Description                                  |
|---------------------------|------------|----------------------------------------------|
| `HOST`                    | `0.0.0.0`  | API bind address                             |
| `PORT`                    | `8000`     | API port                                     |
| `DEBUG`                   | `false`    | Enable FastAPI debug mode                    |
| `ANOMALY_CONTAMINATION`   | `0.05`     | Expected anomaly fraction in training data   |
