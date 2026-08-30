# 🛰️ OrbitGuard — AI-Powered Spacecraft Anomaly Detection

<div align="center">

**Real-time spacecraft telemetry monitoring with ML anomaly detection & IBM watsonx.ai diagnosis**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![IBM watsonx](https://img.shields.io/badge/IBM%20watsonx.ai-Granite-054ADA?logo=ibm&logoColor=white)](https://www.ibm.com/watsonx)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## 🎯 Overview

OrbitGuard is an end-to-end spacecraft health monitoring system built for the **IBM AI Builders Challenge**. It combines:

- **Isolation Forest ML** — Unsupervised anomaly detection on 4 telemetry channels
- **IBM watsonx.ai (Granite LLM)** — Natural-language diagnosis explaining detected anomalies
- **Mission Control Dashboard** — Real-time visualization with orbital tracking, sparkline charts, and live sensor feeds

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    FRONTEND (index.html)                    │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
│  │ Orbital   │  │ Telemetry│  │ AI       │  │ Live      │  │
│  │ Tracker   │  │ Charts   │  │ Diagnosis│  │ Sensor    │  │
│  │ (SVG)     │  │ (SVG)    │  │ Panel    │  │ Feed      │  │
│  └──────────┘  └──────────┘  └──────────┘  └───────────┘  │
│                         │ fetch()                          │
└─────────────────────────┼──────────────────────────────────┘
                          │
┌─────────────────────────┼──────────────────────────────────┐
│                   BACKEND (FastAPI)                         │
│                         ▼                                  │
│  ┌─────────────────────────────────────────┐               │
│  │         POST /telemetry/analyze         │               │
│  └───────┬─────────────────────┬───────────┘               │
│          │                     │                           │
│  ┌───────▼─────────┐  ┌───────▼───────────┐               │
│  │ Isolation Forest │  │ IBM watsonx.ai    │               │
│  │ (scikit-learn)   │  │ (Granite LLM)     │               │
│  │                  │  │                   │               │
│  │ • Anomaly score  │  │ • NL explanation  │               │
│  │ • Z-score stats  │  │ • Severity rating │               │
│  │ • Channel flags  │  │ • Action items    │               │
│  └──────────────────┘  └───────────────────┘               │
└────────────────────────────────────────────────────────────┘
```

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **ML Anomaly Detection** | Isolation Forest trained on synthetic telemetry data |
| 🧠 **LLM Diagnosis** | IBM Granite model generates natural-language anomaly explanations |
| 📊 **Real-time Charts** | SVG sparklines with axis labels, crosshair tooltip, and dynamic scaling |
| 🛰️ **Orbital Tracker** | Real satellite positions (ISS, Hubble, etc.) with accurate prograde orbits |
| 📡 **Live Sensor Feed** | Simulated real-time sensor data with anomaly injection for demo |
| ⌨️ **Keyboard Shortcuts** | N/F/L/1-4/E/? for rapid operations |
| 📋 **CSV Export** | Download telemetry history as CSV |
| 🌌 **Star Field** | Animated background with twinkling stars and shooting stars |
| 🔍 **HUD Scan Line** | Military-style CRT scan overlay |
| 🌍 **Rotating Earth** | CSS-animated Earth with continent hints |
| 🖥️ **Fullscreen Mode** | Distraction-free presentation mode |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip

### 1. Clone & Setup

```bash
git clone <your-repo-url>
cd orbitguard

# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1    # Windows
# source venv/bin/activate     # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
copy .env.example .env
# Edit .env with your IBM watsonx credentials (optional — app works without LLM)
```

### 3. Run

```bash
# Terminal 1: Backend API server
uvicorn backend.app.main:app --reload

# Terminal 2: Frontend dev server
python -m http.server 5500 --directory frontend
```

Open **http://localhost:5500** in your browser.

### 4. (Optional) Docker

```bash
docker build -t orbitguard .
docker run -p 8000:8000 --env-file .env orbitguard
```

## 🔑 Configuration

Copy `.env.example` → `.env` and configure:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_ENABLED` | `false` | Enable IBM watsonx.ai LLM calls |
| `WATSONX_API_KEY` | — | IBM Cloud API key |
| `WATSONX_PROJECT_ID` | — | watsonx.ai project ID |
| `WATSONX_URL` | `https://us-south.ml.cloud.ibm.com` | watsonx regional endpoint |
| `WATSONX_MODEL_ID` | `ibm/granite-3-3-8b-instruct` | Foundation model ID |
| `ANOMALY_CONTAMINATION` | `0.05` | Expected anomaly fraction (0.0–0.5) |
| `HOST` | `0.0.0.0` | API bind address |
| `PORT` | `8000` | API port |

> **Note**: The app works fully without watsonx credentials — it falls back to a deterministic anomaly diagnosis engine.

## 📡 API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness probe + model version |
| `POST` | `/telemetry/analyze` | Analyze telemetry snapshot |

### Example

```bash
curl -X POST http://localhost:8000/telemetry/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "spacecraft_id": "SC-001",
    "timestamp": "2026-08-30T12:00:00Z",
    "battery_voltage": 28.4,
    "temperature_c": 22.1,
    "attitude_error_deg": 0.05,
    "signal_strength_dbm": -85.0
  }'
```

## 📊 Telemetry Channels

| Channel | Unit | Nominal Range | Baseline |
|---------|------|---------------|----------|
| Battery Voltage | V | 27.9 – 29.1 | 28.5 |
| Temperature | °C | 16 – 28 | 22.0 |
| Signal Strength | dBm | −94 – −76 | −85.0 |
| Attitude Error | deg | 0.01 – 0.09 | 0.05 |

## 🗂️ Project Structure

```
orbitguard/
├── backend/
│   └── app/
│       ├── main.py                  # FastAPI entry point
│       ├── config.py                # Environment config
│       ├── models/telemetry.py      # Pydantic schemas
│       ├── routers/telemetry.py     # API endpoints
│       └── services/
│           ├── anomaly_service.py   # ML ↔ API bridge
│           └── llm_service.py       # watsonx.ai integration
├── ml/
│   ├── detector/isolation_forest.py # Isolation Forest model
│   ├── data/synthetic.py            # Synthetic data generator
│   └── scripts/train_and_test.py    # Training script
├── frontend/
│   └── index.html                   # Mission Control dashboard
├── tests/
│   ├── test_model.py                # ML model tests
│   └── test_validation.py           # Input validation tests
├── .env.example                     # Environment template
├── Dockerfile                       # Container build
├── requirements.txt                 # Python dependencies
└── README.md
```

## ⌨️ Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `N` | Send Normal telemetry |
| `F` | Send Fault telemetry |
| `L` | Toggle Live Feed |
| `1-4` | Select scenario |
| `E` | Export CSV |
| `?` | Show shortcuts |
| `F11` | Toggle fullscreen |

## 🏆 Built With

- **Backend**: Python, FastAPI, scikit-learn, IBM watsonx.ai SDK
- **Frontend**: Vanilla HTML/CSS/JS, SVG charts
- **ML**: Isolation Forest (unsupervised anomaly detection)
- **LLM**: IBM Granite via watsonx.ai

---

<div align="center">
Built for the <strong>IBM AI Builders Challenge</strong> 🚀
</div>
