# 🛰️ OrbitGuard — AI-Powered Spacecraft Anomaly Detection

<div align="center">

**Real-time spacecraft telemetry monitoring with ML anomaly detection & IBM watsonx.ai diagnosis**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![IBM watsonx](https://img.shields.io/badge/IBM%20watsonx.ai-Granite-054ADA?logo=ibm&logoColor=white)](https://www.ibm.com/watsonx)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*IBM AI Builders Challenge 2026*

</div>

---

## 📌 Problem Statement

Spacecraft in orbit generate continuous telemetry — battery voltage, thermal readings, signal strength, and attitude data. **Anomalies in these readings can indicate critical failures** (solar panel degradation, thermal runaway, communication loss, pointing errors), but:

- Manual monitoring doesn't scale as satellite constellations grow
- Traditional threshold-based alerts generate excessive false positives
- When anomalies are detected, engineers need hours to diagnose root causes

**OrbitGuard solves this by combining unsupervised ML anomaly detection with LLM-powered natural-language diagnosis**, turning raw telemetry into instant, actionable mission intelligence.

---

## 💡 Solution Description

OrbitGuard is a full-stack mission control system that:

1. **Ingests telemetry** from spacecraft subsystems (4 channels: power, thermal, comms, ADCS)
2. **Detects anomalies** using an Isolation Forest model trained on synthetic orbital data
3. **Diagnoses root causes** using IBM Granite LLM via watsonx.ai, producing natural-language explanations with severity ratings and recommended actions
4. **Visualizes everything** in a NASA-inspired mission control dashboard with real-time orbital tracking, sparkline charts, and live sensor feeds

### Key Capabilities

| Capability | Description |
|-----------|-------------|
| 🤖 **ML Anomaly Detection** | Isolation Forest (unsupervised) with z-score statistical analysis on 4 telemetry channels |
| 🧠 **LLM Diagnosis** | IBM Granite generates natural-language explanations, severity ratings, and corrective actions |
| 📊 **Real-time Dashboard** | SVG sparkline charts with crosshair tooltips, live sensor feed simulation, anomaly timeline |
| 🛰️ **Orbital Tracker** | Real satellite positions (ISS, Hubble, etc.) with accurate prograde orbital mechanics |
| 📡 **Live Feed Mode** | Continuous telemetry simulation with configurable anomaly injection for demos |
| ⌨️ **Rapid Operations** | Keyboard shortcuts, CSV export, fullscreen presentation mode |

---

## 🧠 AI Approach & Architecture

### ML Pipeline: Isolation Forest

OrbitGuard uses an **Isolation Forest** — an unsupervised anomaly detection algorithm ideal for spacecraft telemetry because:

- **No labeled anomaly data needed** — learns "normal" from historical telemetry
- **Handles multivariate correlations** — catches subtle cross-channel anomalies
- **Fast inference** — real-time scoring for streaming telemetry

The model is trained on synthetic telemetry data generated from realistic orbital parameters (LEO thermal cycling, solar panel degradation curves, ground station pass patterns).

### LLM Integration: IBM Granite via watsonx.ai

When the ML model flags an anomaly, OrbitGuard sends the telemetry + statistical evidence to **IBM Granite (granite-3-3-8b-instruct)** via watsonx.ai, which generates:

- **Root cause analysis** — what likely caused the anomaly
- **Severity assessment** — CRITICAL / WARNING / INFO
- **Recommended actions** — specific steps for the operations team
- **Affected subsystems** — which spacecraft components are impacted

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│              FRONTEND — Mission Control Dashboard               │
│                                                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────────┐  │
│  │ Orbital   │  │ Telemetry│  │ AI       │  │ Live Sensor   │  │
│  │ Tracker   │  │ Charts   │  │ Diagnosis│  │ Feed          │  │
│  │ (SVG)     │  │ (SVG)    │  │ Panel    │  │ Simulation    │  │
│  └──────────┘  └──────────┘  └──────────┘  └───────────────┘  │
│                         │ REST API (fetch)                      │
└─────────────────────────┼──────────────────────────────────────┘
                          │
┌─────────────────────────┼──────────────────────────────────────┐
│                   BACKEND — FastAPI + Python                    │
│                         ▼                                      │
│  ┌─────────────────────────────────────────────┐               │
│  │           POST /telemetry/analyze           │               │
│  └────────┬────────────────────────┬───────────┘               │
│           │                        │                           │
│  ┌────────▼──────────┐    ┌────────▼────────────┐              │
│  │  Isolation Forest  │    │  IBM watsonx.ai     │              │
│  │  (scikit-learn)    │    │  (Granite LLM)      │              │
│  │                    │    │                     │              │
│  │  • Anomaly score   │    │  • NL explanation   │              │
│  │  • Z-score per ch  │    │  • Severity rating  │              │
│  │  • Channel flags   │    │  • Action items     │              │
│  │  • Stat evidence   │    │  • Subsystem impact │              │
│  └────────────────────┘    └─────────────────────┘              │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Telemetry Input** → JSON payload with 4 sensor channels + spacecraft ID
2. **Feature Engineering** → Normalization, z-score computation per channel
3. **Isolation Forest** → Anomaly score + binary classification
4. **Statistical Evidence** → Per-channel z-scores, significance flags, baseline deviations
5. **LLM Diagnosis** → Prompt engineering with telemetry context → Granite generates explanation
6. **Dashboard Render** → Real-time visualization with charts, spacecraft status, and AI panel

---

## 🎯 Challenge Theme

**Theme: Sustainability & Space Technology**

OrbitGuard addresses the growing challenge of **space sustainability** by:

- **Extending satellite lifespans** through early fault detection and predictive maintenance
- **Reducing space debris** — catching failures before they cascade into uncontrollable satellites
- **Democratizing satellite operations** — making expert-level diagnosis accessible through AI, enabling smaller organizations to operate satellites safely
- **Scaling monitoring** — as mega-constellations grow to thousands of satellites, human-only monitoring becomes impossible

---

## 🔧 How IBM watsonx.ai (Bob) Was Used

IBM watsonx.ai is the **core intelligence layer** of OrbitGuard, used in these ways:

### 1. LLM-Powered Anomaly Diagnosis
- **Model**: IBM Granite (`granite-3-3-8b-instruct`) via watsonx.ai Foundation Model API
- **Purpose**: When the ML model detects an anomaly, Granite analyzes the telemetry evidence and generates a natural-language diagnosis
- **Integration**: Python SDK (`ibm-watsonx-ai`) → `ModelInference` API with structured prompt engineering
- **Output**: Severity classification, root cause analysis, recommended corrective actions

### 2. Prompt Engineering for Space Domain
- Custom system prompts designed for spacecraft operations context
- Telemetry data + statistical z-scores fed as structured context
- Response format enforced for consistent UI rendering (severity, explanation, actions)

### 3. watsonx.ai Platform Services
- **Watson Machine Learning (WML)** instance associated with project for compute
- **Project management** via watsonx.ai for API key and credential management
- **Model selection** — evaluated multiple Granite variants for best cost/quality tradeoff

### Code Reference
- Backend LLM service: [`backend/app/services/llm_service.py`](backend/app/services/llm_service.py)
- Configuration: [`backend/app/config.py`](backend/app/config.py)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 **ML Anomaly Detection** | Isolation Forest trained on synthetic telemetry data |
| 🧠 **LLM Diagnosis** | IBM Granite generates natural-language anomaly explanations |
| 📊 **Real-time Charts** | SVG sparklines with axis labels, crosshair tooltip, dynamic scaling |
| 🛰️ **Orbital Tracker** | Real satellite positions (ISS, Hubble) with prograde orbits |
| 📡 **Live Sensor Feed** | Simulated real-time sensor data with anomaly injection |
| ⌨️ **Keyboard Shortcuts** | N/F/L/1-4/E/? for rapid operations |
| 📋 **CSV Export** | Download telemetry history as CSV |
| 🌌 **Star Field** | Animated background with twinkling stars and shooting stars |
| 🔍 **HUD Scan Line** | Military-style CRT scan overlay |
| 🌍 **Rotating Earth** | SVG-animated Earth with continent hints |
| 🖥️ **Fullscreen Mode** | Distraction-free presentation mode |
| 📱 **PWA Support** | Installable as standalone app |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- pip

### 1. Clone & Setup

```bash
git clone https://github.com/mccool1010/orbitguard.git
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

---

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

> **Note**: The app works fully without watsonx credentials — it falls back to a deterministic anomaly diagnosis engine.

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness probe + model version |
| `POST` | `/telemetry/analyze` | Analyze telemetry snapshot |

### Example Request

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

---

## 📊 Telemetry Channels

| Channel | Unit | Nominal Range | Baseline |
|---------|------|---------------|----------|
| Battery Voltage | V | 27.9 – 29.1 | 28.5 |
| Temperature | °C | 16 – 28 | 22.0 |
| Signal Strength | dBm | −94 – −76 | −85.0 |
| Attitude Error | deg | 0.01 – 0.09 | 0.05 |

---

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
│           └── llm_service.py       # watsonx.ai LLM integration
├── ml/
│   ├── detector/isolation_forest.py # Isolation Forest model
│   ├── data/synthetic.py            # Synthetic data generator
│   └── scripts/train_and_test.py    # Training script
├── frontend/
│   ├── index.html                   # Mission Control dashboard
│   ├── manifest.json                # PWA manifest
│   └── sw.js                        # Service worker
├── tests/
│   ├── test_model.py                # ML model tests
│   └── test_validation.py           # Input validation tests
├── .env.example                     # Environment template (no secrets)
├── Dockerfile                       # Container build
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## 🏆 Built With

- **AI/ML**: IBM watsonx.ai (Granite LLM), scikit-learn (Isolation Forest)
- **Backend**: Python, FastAPI, Uvicorn
- **Frontend**: Vanilla HTML/CSS/JS, SVG charts, Canvas animations
- **DevOps**: Docker, GitHub

---

<div align="center">

Built for the **IBM AI Builders Challenge 2026** 🚀

</div>
