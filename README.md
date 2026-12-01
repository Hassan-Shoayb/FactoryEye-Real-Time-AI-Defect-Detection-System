# FactoryEye — Real-Time AI Defect Detection System

> End-to-end computer vision + MLOps system that detects manufacturing defects using YOLO26, served via FastAPI, tracked with MLflow, and containerised with Docker.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26-Ultralytics-00BFFF?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat&logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.13-0194E2?style=flat&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## What is FactoryEye?

FactoryEye is a steel-surface inspection application. It processes images or video frames with a fine-tuned YOLO detection checkpoint and reports bounding boxes, confidence scores, and inspection history.

**The project is not just about detecting defects.** It is about building the infrastructure that a real factory would need:

- Model versioning and promotion via MLflow Model Registry
- A REST API that any downstream system can call
- Containerised deployment so it runs identically in dev and production
- Automated alerts when defect confidence exceeds a threshold
- A simple web UI for human review

---

## Demo

Upload a steel surface image to the web UI → FactoryEye returns an annotated image with bounding boxes and a JSON defect report in under 100ms on CPU.

```
POST /predict
→ {"detections": [{"label": "scratches", "confidence": 0.91, "bbox": [120, 45, 310, 180]}],
   "defect_count": 1, "defect_detected": true, "inference_ms": 38.4}
```

---

## Documentation Hub

Comprehensive engineering guides are available in the [`docs/`](docs/) directory:

- 📐 [**Architecture Specification**](docs/ARCHITECTURE.md) — Enterprise ISA-95 mapping, subsystem data flows, and edge computing design.
- 📡 [**Complete API Reference**](docs/API_GUIDE.md) — Exhaustive guide for all 43 REST endpoints with request/response schemas and curl examples.
- 🚀 [**Production Deployment Guide**](docs/DEPLOYMENT.md) — Industrial Edge IPC sizing, Docker Compose, Kubernetes/K3s, and Prometheus monitoring.
- 🔧 [**Hardware Setup & Sensor Calibration**](docs/HARDWARE_SETUP.md) — Optical lighting angles, thermal sensor alignment, encoder mounting, and actuator wiring.
- 🔄 [**Industrial MLOps & Continuous Learning**](docs/MLOPS_GUIDE.md) — Closed-loop active learning, statistical drift monitoring (PSI/KS), automated retraining, and A/B canary governance.
- 🛠️ [**Edge Troubleshooting & Operations**](docs/TROUBLESHOOTING.md) — Field diagnostic procedures, MTU/GigE frame drops, NUC shutter drift, actuator jitter, and latency remediation.
- 💻 [**Developer & Contributor Guide**](docs/DEVELOPMENT.md) — Local development setup, test suite execution, Pydantic contracts, and extension workflows.
- 📋 [**Industrial Commissioning & SAT Manual**](docs/COMMISSIONING_GUIDE.md) — 4-stage commissioning gateway, Site Acceptance Testing (SAT), and handover protocols.
- 🛡️ [**Cybersecurity & Quality Compliance**](docs/SECURITY_COMPLIANCE.md) — IEC 62443 network zoning, Purdue model, SHA-256 Merkle ledger, and ISO 9001 certificates.
- ⚡ [**Edge Performance & Latency Benchmarks**](docs/PERFORMANCE_BENCHMARKS.md) — Sub-millisecond pipeline latency breakdowns, hardware tiers, and ONNX/TensorRT profiling.

---

## Table of Contents

- [Documentation Hub](#documentation-hub)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Stack](#stack)
- [Dataset](#dataset)
- [Setup](#setup)
- [Running the Project](#running-the-project)
- [API Reference](#api-reference)
  - [Core Defect Detection & Video Ingest](#post-predict)
  - [Active Learning & Continuous Retraining](#get-active-learningqueue)
  - [A/B Canary Model Governance](#get-canaryconfig--post-canaryconfig)
  - [Automated Root Cause Analysis (RCA) & Work Orders](#get-rcadiagnostics)
  - [Cryptographic Quality Audit Ledger](#get-ledgerstatus--get-ledgerverify)
  - [Coil Digital Twin & Flying Shear-Cut Optimization](#get-digital-twincoil-geometry--get-digital-twindefect-profile)
  - [Zero-Shot Edge Anomaly Detection & Novel Flaws](#zero-shot-edge-anomaly-detection--novel-flaw-discovery)
  - [Multi-Camera Synchronized Array & Panoramic Seam Stitching](#multi-camera-synchronized-array--panoramic-seam-stitching)
  - [Industrial Thermal & Radiometric IR Multimodal Fusion](#industrial-thermal--radiometric-ir-multimodal-fusion)
  - [Strip Encoder and Actuator Simulation](#strip-encoder-and-actuator-simulation)
- [MLflow Experiment Tracking](#mlflow-experiment-tracking)
- [Docker Deployment](#docker-deployment)
- [Running Tests](#running-tests)
- [Deploying to Production](#deploying-to-production)

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              FactoryEye Edge Architecture                              │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│   [Optical Cameras]           [Radiometric LWIR IR]         [Rotary Quadrature Pulse]  │
│   (GigE / RTSP array)         (FLIR A655sc / Pyrometer)     (1000 pulses/m Encoder)    │
│           │                               │                             │              │
│           ▼                               ▼                             │              │
│   ┌───────────────────────────────┬───────────────────────────────┐     │              │
│   │ Multi-Camera Seam Stitching   │ Radiometric Emissivity Comp   │     │              │
│   │ (api/multicam.py)             │ & Crown (api/thermal_fusion)  │     │              │
│   └───────────────┬───────────────┴───────────────┬───────────────┘     │              │
│                   │                               │                     │              │
│                   ▼                               ▼                     │              │
│   ┌───────────────────────────────────────────────────────────────┐     │              │
│   │               Multi-Backend Inference Engine                  │     │              │
│   │               (PyTorch .pt + ONNX Runtime .onnx)              │     │              │
│   │   • YOLO26 Real-Time Object Detection                         │     │              │
│   │   • Saliency Explainability Attention Overlays (/explain)     │     │              │
│   │   • Zero-Shot FFT Spectral Residual Anomaly (/anomaly)        │     │              │
│   │   • A/B Canary Traffic Router (api/canary.py)                 │     │              │
│   └───────────────────────────────┬───────────────────────────────┘     │              │
│                                   │                                     │              │
│                                   ▼                                     ▼              │
│   ┌──────────────────────────────────────────────────────────────────────────────┐     │
│   │      High-Speed Strip Encoder Synchronizer & Deterministic Actuator Sync     │◄────┘
│   │      (api/actuator_sync.py) — Valve-Lead Compensation & Tracking Queue       │     │
│   └──────┬──────────────────────┬───────────────────────┬─────────────────┬──────┘     │
│          │                      │                       │                 │            │
│          ▼                      ▼                       ▼                 ▼            │
│    [Paint Marker]         [UT Probe]             [Scrap Diverter]   [Flying Shear]     │
│       (L=4.5m)               (L=9.2m)                (L=14.8m)         (L=21.5m)       │
│                                                                                        │
│   ┌──────────────────────────────────────────────────────────────────────────────┐     │
│   │                      Operational Intelligence & QA MLOps                     │     │
│   │  • Coil Digital Twin 3D/2.5D Surface Topology & Shear Plan (api/digital_twin)│     │
│   │  • Cryptographic Quality Audit Ledger with Merkle Tree Proof (api/ledger.py) │     │
│   │  • Automated Root Cause Analysis (RCA) & CMMS Work Orders (api/rca.py)       │     │
│   │  • Continuous Retraining Orchestrator with SLA Regression Gates (api/retrain)│     │
│   │  • Prometheus Metrics Telemetry (/metrics) & Industrial MQTT Publisher       │     │
│   └──────────────────────────────────────────────────────────────────────────────┘     │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
defect-detection/
│
├── docs/
│   ├── ARCHITECTURE.md         # Enterprise ISA-95 architecture & subsystem data flows
│   ├── API_GUIDE.md            # Complete reference for all 43 REST endpoints & curl examples
│   ├── DEPLOYMENT.md           # Production edge IPC, Docker Compose & Kubernetes operations
│   ├── HARDWARE_SETUP.md       # Camera, lighting, encoder & actuator mechanical calibration
│   ├── MLOPS_GUIDE.md          # Continuous learning, drift, active learning, canary
│   ├── TROUBLESHOOTING.md      # Field diagnostic symptom trees and remediation
│   ├── DEVELOPMENT.md          # Local setup, testing, and contribution guide
│   ├── COMMISSIONING_GUIDE.md  # 4-stage commissioning protocol and SAT acceptance checklist
│   ├── SECURITY_COMPLIANCE.md  # IEC 62443 network zones, Merkle ledger & ISO compliance
│   └── PERFORMANCE_BENCHMARKS.md # Latency breakdowns across edge hardware tiers & backends
│
├── data/
│   ├── raw/                    # Original Roboflow download — never modified
│   ├── processed/              # Train/val/test split used by YOLO26
│   │   ├── images/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── labels/
│   │       ├── train/
│   │       ├── val/
│   │       └── test/
│   └── samples/                # Demo images and short test video
│
├── training/
│   ├── config.yaml             # Dataset paths + class names for YOLO26
│   ├── train.py                # Fine-tune YOLO26, log to MLflow, register model
│   ├── evaluate.py             # Validation metrics + per-class AP50
│   └── runs/                   # Auto-created by YOLO26 (gitignored)
│       └── train/weights/
│           ├── best.pt         # Weights used by the API
│           └── last.pt
│
├── api/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app — routes, WebSocket, CORS & UI mount
│   ├── inference.py            # Multi-backend engine (PyTorch .pt + ONNX Runtime)
│   ├── explainability.py       # Saliency attention heatmaps & jet colormap overlays (/explain)
│   ├── severity.py             # Defect severity grading & QA action recommendation engine
│   ├── certificate.py          # ISO Metallurgical quality inspection certificate generator (/audit/certificate)
│   ├── canary.py               # Production A/B Canary traffic router, live SLA comparative telemetry & promotion engine
│   ├── retrain.py              # Automated continuous retraining pipeline, SLA gate verification & canary deployment
│   ├── rca.py                  # Automated Root Cause Analysis (RCA), defect spatial clustering & maintenance dispatch
│   ├── ledger.py               # Cryptographic tamper-evident quality audit ledger, SHA-256 Merkle root engine & HMAC digital seal
│   ├── digital_twin.py         # Coil digital twin 3D/2.5D surface topology & automated flying shear-cut plan optimizer
│   ├── anomaly_detector.py     # Zero-shot edge anomaly detector, dual-domain FFT spectral residual & novel flaw discovery
│   ├── multicam.py             # Multi-camera synchronized array fusion, panoramic seam stitching & Seam-NMS
│   ├── thermal_fusion.py       # Industrial thermal & radiometric IR multimodal sensor fusion, crown analysis & emissivity compensation
│   ├── actuator_sync.py        # High-speed strip rotary encoder synchronizer, FIFO flaw tracking & deterministic actuator lead compensation
│   ├── schemas.py              # Pydantic v2 request/response contracts
│   ├── alerts.py               # Slack webhook alerting with debouncing
│   ├── metrics.py              # Prometheus latency histogram & defect metrics (/metrics)
│   ├── drift.py                # Rolling confidence drift monitor & Active Learning queue
│   ├── mqtt_publisher.py       # Industrial MQTT telemetry for PLC pneumatic reject arms
│   ├── database.py             # SQLite QA defect audit log, ROI crops, Pareto trends & multi-station telemetry (/audit/defects, /audit/defects/{id}/crop, /audit/stations)
│   ├── rtsp_stream.py          # Multi-threaded zero-lag RTSP camera ingestion worker
│   └── config.py               # Environment configuration & dynamic device resolver
│
├── scripts/
│   ├── model_gate.py           # Champion vs Challenger model governance & regression gating
│   ├── benchmark_export.py     # Edge latency benchmarker & ONNX optimization exporter
│   ├── batch_predict.py        # High-throughput offline batch folder inference CLI
│   ├── generate_synthetic.py   # Procedural synthetic metal defect generator
│   └── stream_simulator.py     # Industrial camera video stream simulator
│
├── .github/
│   └── workflows/
│       └── ci.yml              # Automated GitHub Actions CI & model validation
│
├── docker/
│   ├── Dockerfile              # Multi-stage build — builder + slim runtime
│   └── docker-compose.yml      # api (8000) + mlflow (5000) services
│
├── frontend/
│   └── index.html              # Modern dark-mode UI with Image, Stream & QA Audit tabs
│
├── tests/
│   └── test_api.py             # pytest suite — health, predict, metrics, drift & audit tests
│
├── Makefile                    # Developer task runner (run, test, benchmark, gate, batch)
├── .env.example                # All environment variables documented
├── .gitignore
├── requirements.txt            # Pinned production dependencies
└── README.md
```

---

## Stack

| Layer | Tool | Version | Why |
|---|---|---|---|
| Detection model | Ultralytics YOLO26 | 8.4.x | Latest YOLO release — NMS-free inference, 43% faster than prior versions on CPU |
| API framework | FastAPI | 0.115 | Async, automatic OpenAPI docs, native Pydantic v2 support |
| Experiment tracking | MLflow | 3.13 | Model registry, run comparison, artifact store — industry standard for MLOps |
| Image processing | OpenCV | 4.10 | Frame decoding, annotation drawing, video I/O |
| Schema validation | Pydantic v2 | 2.13 | Typed request/response contracts, automatic validation |
| Containerisation | Docker + Compose | — | Reproducible deployment, single command to start everything |
| Testing | pytest + httpx | — | Async-compatible, FastAPI TestClient integration |
| Linting | ruff | 0.9 | Replaces flake8 + black in a single tool |

---

## Dataset

**NEU Surface Defect Database** — steel surface images with 6 defect classes:

| Class | Description |
|---|---|
| `crazing` | Network of fine cracks across the surface |
| `inclusion` | Foreign material embedded in the surface |
| `patches` | Irregular surface patches with different texture |
| `pitted_surface` | Small pits or holes |
| `rolled-in_scale` | Scale pressed into the surface during rolling |
| `scratches` | Linear surface scratches |

**Download**: [Roboflow Universe — NEU Surface Defect](https://universe.roboflow.com/steel-surface-defects/neu-surface-defect-database)

Select **YOLO26 format** when downloading. Unzip into `data/processed/`.

---

## Setup

### Prerequisites

- Python 3.12+
- Docker Desktop (for containerised deployment)
- 4GB RAM minimum (8GB recommended for training)
- GPU optional — CPU inference works fine for demo purposes

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/FactoryEye-Real-Time-AI-Defect-Detection-System.git
cd FactoryEye-Real-Time-AI-Defect-Detection-System
```

### 2. Create and activate virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For development (adds linter, type checker, test tools):

```bash
pip install -r requirements-dev.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and set your values:

```env
MODEL_PATH=training/runs/train/weights/best.pt
MODEL_SHA256=
CONFIDENCE_THRESHOLD=0.50
DEVICE=cpu
FACTORYEYE_ADMIN_TOKEN=
FACTORYEYE_LEDGER_SECRET=

MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=defect-detection

SLACK_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/WEBHOOK/URL
ALERT_COOLDOWN_SECONDS=30

API_HOST=0.0.0.0
API_PORT=8000
```

> `SLACK_WEBHOOK_URL` is optional. Leave blank to disable alerts.

Point `MODEL_PATH` to a trusted local checkpoint with the six FactoryEye class IDs. Set `MODEL_SHA256` to the expected artifact hash to pin the deployment. Back up the generated ledger key next to the audit database, or configure a stable `FACTORYEYE_LEDGER_SECRET` across service instances.

Set a deployment-specific `FACTORYEYE_ADMIN_TOKEN` to enable model, calibration, ledger, and actuator administration. Send it as a bearer token over HTTPS in deployments. The dashboard prompts for it when an administrator action is requested.

---

## Running the Project

Follow these steps in order the first time. After the model is trained, you only need steps 3 and 4.

### Step 1 — Download and prepare the dataset

1. Go to [Roboflow Universe](https://universe.roboflow.com) and search for **NEU Surface Defect Database**
2. Export in **YOLO26 format** → Download zip to computer
3. Unzip into `data/processed/` so the structure matches:

```
data/processed/
  images/train/   images/val/   images/test/
  labels/train/   labels/val/   labels/test/
  data.yaml
```

4. Open `data.yaml` from the download and copy the `path`, `names`, and split fields into `training/config.yaml`

### Step 2 — Start MLflow tracking server

Open a dedicated terminal and run:

```bash
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri ./mlflow_tracking/mlruns \
  --default-artifact-root ./mlflow_tracking/artifacts
```

Keep this running. Open [http://localhost:5000](http://localhost:5000) — you should see an empty MLflow UI.

### Step 3 — Train the model

```bash
python training/train.py
```

This will:
- Fine-tune YOLO26n for 50 epochs on your dataset
- Log all hyperparameters and metrics to MLflow automatically
- Save best weights to `training/runs/train/weights/best.pt`
- Register the model in MLflow Model Registry if mAP50 ≥ 0.70

Expected output:
```
MLflow run ID: a3f2c9e1...
Epoch 1/50: loss=2.341, mAP50=0.142
...
Epoch 50/50: loss=0.612, mAP50=0.847
Model registered as version 1 (mAP50=0.847)
Training complete. Final mAP50: 0.8472
```

Training time: ~20 minutes on CPU, ~5 minutes with GPU.

### Step 4 — Evaluate the model

```bash
python training/evaluate.py --weights training/runs/train/weights/best.pt
```

Output example:
```
── Validation Results ──────────────────────────────
  mAP50:      0.8472
  mAP50-95:   0.6103
  Precision:  0.8891
  Recall:     0.8224

── Per-class AP50 ──────────────────────────────────
  Class 0 (crazing):         0.8821
  Class 1 (inclusion):       0.7934
  Class 2 (patches):         0.9012
  Class 3 (pitted_surface):  0.8445
  Class 4 (rolled-in_scale): 0.8109
  Class 5 (scratches):       0.9021
```

If mAP50 is below 0.70, try increasing epochs to 100 or switching to `yolov26s.pt` (small) instead of nano.

### Step 5 — Start the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Verify it is running:

```bash
curl --fail http://localhost:8000/ready
```

Swagger docs available at [http://localhost:8000/docs](http://localhost:8000/docs)

### Step 6 — Open the demo frontend

Open [http://localhost:8000](http://localhost:8000) and upload a steel-surface image. To include the inspection in a batch report, enter the batch ID before uploading or starting the camera.

---

## API Reference

### `GET /health`

Process liveness. Use `GET /ready` for inspection readiness. It returns `503` when the configured checkpoint is missing, incompatible, or fails to initialize. Successful predictions and audit records include the checkpoint SHA-256.

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "model_loaded": true, "version": "1.0.0"}
```

---

### `POST /predict`

Upload a single image. Returns detections and a base64-encoded annotated image.

```bash
curl -X POST 'http://localhost:8000/predict?batch_id=COIL-17&station_id=STATION_01' \
  -F "file=@data/samples/sample_scratches.jpg"
```

**Request:** `multipart/form-data` — field name `file`, accepts `image/jpeg` or `image/png`

**Response:**

```json
{
  "detections": [
    {
      "label": "scratches",
      "confidence": 0.9134,
      "bbox": [120, 45, 310, 180]
    }
  ],
  "defect_count": 1,
  "defect_detected": true,
  "inference_ms": 38.4,
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQ..."
}
```

**bbox** format: `[x1, y1, x2, y2]` in pixel coordinates.

---

### `POST /predict-video`

Upload an MP4 or AVI video. Processes every 5th frame and returns a per-frame summary.

```bash
curl -X POST http://localhost:8000/predict-video \
  -F "file=@data/samples/test_video.mp4"
```

**Response:**

```json
{
  "total_frames_processed": 120,
  "defect_frames": 14,
  "defect_rate": 0.117,
  "frame_results": [
    {"frame": 0, "defect_count": 0, "detections": []},
    {"frame": 5, "defect_count": 1, "detections": [{"label": "crazing", ...}]}
  ]
}
```

---

### `GET /active-learning/queue`

Fetches candidate ambiguous defect samples ($0.30 \le \text{confidence} \le 0.55$) automatically sequestered during live factory inspection.

```bash
curl http://localhost:8000/active-learning/queue?limit=50
```

**Response:**
```json
[
  {
    "filename": "sample_1788814279327_conf_48.jpg",
    "filepath": "/path/to/data/active_learning_queue/sample_1788814279327_conf_48.jpg",
    "confidence_estimate": 0.48,
    "timestamp_utc": 1788814279.327
  }
]
```

---

### `POST /active-learning/review`

Submits human verification decisions (`approve`, `relabel`, `discard`). Reviewed samples become eligible for training when they have a supported class and verified bounding-box coordinates in source-image pixels.

```bash
curl -X POST http://localhost:8000/active-learning/review \
  -H "Authorization: Bearer $FACTORYEYE_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"filename": "sample_1788814279327_conf_48.jpg", "action": "approve", "verified_class": "scratches", "verified_bbox": [12, 28, 144, 51]}'
```

**Response:**
```json
{
  "status": "success",
  "action": "approve",
  "filename": "sample_1788814279327_conf_48.jpg",
  "promoted_to": "data/curated_training_set/images/sample_1788814279327_conf_48.jpg",
  "verified_class": "scratches",
  "remaining_queue_size": 4
}
```

---

### `GET /canary/config` & `POST /canary/config`

Inspects or dynamically updates live A/B canary routing percentages and candidate challenger models without container restart:

```bash
# View active canary status
curl http://localhost:8000/canary/config

# Adjust the traffic split for a candidate that passed the retraining gate
curl -X POST http://localhost:8000/canary/config \
  -H "Authorization: Bearer $FACTORYEYE_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"enabled": true, "canary_percentage": 25.0}'
```

---

### `GET /canary/metrics`

Returns live side-by-side SLA comparative performance analytics between Champion and Canary models (request throughput, mean/P95 latency, defect discovery rate):

```bash
curl http://localhost:8000/canary/metrics
```

---

### `POST /canary/rollback` & `POST /canary/promote`

Both require the administrator bearer token. Promotion requires a candidate that passed the retraining gate.

- **`POST /canary/rollback`**: Emergency kill-switch. Instantly redirects 100% of factory traffic to primary Champion.
- **`POST /canary/promote`**: Zero-downtime model promotion. Sets candidate model as the new primary Champion and resets canary traffic to 0%.

---

### `GET /retrain/curated-summary`

Returns metrics and defect class breakdown of verified active learning samples ready for fine-tuning in `data/curated_training_set/`:

```bash
curl http://localhost:8000/retrain/curated-summary
```

**Response:**
```json
{
  "total_curated_images": 24,
  "total_curated_labels": 24,
  "class_distribution": {
    "crazing": 8,
    "scratches": 12,
    "patches": 4
  },
  "ready_for_retraining": true
}
```

---

### `POST /retrain/trigger`

Asynchronously launches background continuous retraining, preparing dataset YAML, running YOLO fine-tuning, benchmarking against SLA latency/accuracy gates, and auto-mounting verified candidate weights into the Canary router:

```bash
curl -X POST http://localhost:8000/retrain/trigger \
  -H "Authorization: Bearer $FACTORYEYE_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "epochs": 20,
    "batch_size": 16,
    "auto_mount_canary": true,
    "canary_split_percent": 20.0,
    "sla_max_latency_ms": 30.0,
    "dry_run": false
  }'
```

The gate measures accuracy, per-class recall, and P95 latency against the active champion on the same held-out split. Keep complete coils within one split and include labeled clean frames to measure false detections. Dry runs return no candidate or metrics and leave routing alone. An in-process promotion takes effect immediately. To use that checkpoint at the next startup, update `MODEL_PATH` and `MODEL_SHA256` in the deployment configuration.

### `GET /retrain/status/{job_id}` & `GET /retrain/jobs`

- **`GET /retrain/status/{job_id}`**: Real-time polling endpoint reporting job lifecycle phase (`PENDING`, `DATASET_PREP`, `TRAINING`, `GATE_EVALUATION`, `CANARY_MOUNT`, `COMPLETED`, `FAILED`), progress percentage, streaming logs, SLA verification status, and canary deployment state.
- **`GET /retrain/jobs`** lists jobs for the current process. Measured gate reports are saved under `training/runs/retrain/`.

---

### `GET /rca/diagnostics`

Returns real-time automated Root Cause Analysis (RCA) including cross-strip transverse lane distribution (Left Edge, Center Strip, Right Edge), roll eccentricity periodic pitch recurrence harmonics ($P = \pi \times D$), and diagnosed machine subsystem fault attribution:

```bash
curl http://localhost:8000/rca/diagnostics?limit=100
```

**Response:**
```json
{
  "analysis_timestamp_utc": 1788814299.12,
  "total_analyzed_defects": 84,
  "spatial_lanes": {
    "left_edge_count": 12,
    "center_count": 62,
    "right_edge_count": 10,
    "left_edge_percent": 14.3,
    "center_percent": 73.8,
    "right_edge_percent": 11.9,
    "dominant_lane": "CENTER"
  },
  "periodicity": {
    "pitch_detected": true,
    "dominant_pitch_mm": 314.2,
    "recurrence_confidence": 0.88,
    "suspect_roll_diameter_mm": 100.0,
    "explanation": "Harmonic periodicity detected: Repeating defect mark every 314.2 mm, matching a Ø100mm Work Roll circumference."
  },
  "primary_fault": {
    "fault_code": "WORK_ROLL_SURFACE_PITTING",
    "suspect_subsystem": "WORK_ROLL_STAND_02",
    "subsystem_label": "Work Roll Stand #2 (Top Roll)",
    "fault_probability": 92.0,
    "severity": "HIGH",
    "root_cause_explanation": "Periodic mechanical imprint of pitted_surface detected along strip length. Indicates roll thermal fatigue cracking or work roll surface pitting.",
    "corrective_action": "Schedule immediate roll grind or swap for Stand #2 Top Work Roll. Inspect cooling water nozzles for blockage."
  },
  "equipment_status": "ACTION_REQUIRED"
}
```

---

### `GET /rca/spatial-map`

Returns normalized 2D defect coordinates across transverse strip width (0.0 to 1.0) and longitudinal progression for visual spatial defect scatter heatmaps:

```bash
curl http://localhost:8000/rca/spatial-map?limit=100
```

---

### `POST /rca/work-orders` & `GET /rca/work-orders`

- **`POST /rca/work-orders`**: Generates and persists a structured corrective maintenance work order dispatched directly to the plant's CMMS / maintenance team.
- **`GET /rca/work-orders`**: Retrieves history of all active (`OPEN`, `ACKNOWLEDGED`, `RESOLVED`) maintenance work orders.

---

### `GET /ledger/status` & `GET /ledger/verify`

Provides tamper-evident verification of stored batch inspection snapshots:
- **`GET /ledger/status`**: Returns current blockchain height, genesis hash, latest block hash, and total sealed defect records.
- **`GET /ledger/verify`** checks block linkage, signatures, and the stored inspection evidence against each sealed snapshot.

```bash
curl http://localhost:8000/ledger/verify
```

```json
{
  "verified": true,
  "total_blocks_verified": 3,
  "chain_status": "CHAIN_IMMUTABLE_AND_VALID",
  "audit_timestamp_utc": 1789551300.0,
  "message": "✓ All 3 blocks in cryptographic chain verified successfully. Zero alterations detected.",
  "findings": []
}
```

---

### `POST /ledger/seal` & `GET /ledger/blocks`

- **`POST /ledger/seal`** seals a stored batch, optionally filtered by station, and returns `404` when the selected scope has no inspections.
- **`GET /ledger/blocks`** returns the persisted block history.
- **`GET /audit/certificate`** reports the selected batch and whether the matching snapshot is sealed and verified. Historical inspections remain queryable. Their crop endpoint returns `404` when no image evidence was captured.

```bash
curl -X POST http://localhost:8000/ledger/seal \
  -H "Authorization: Bearer $FACTORYEYE_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"batch_id": "COIL-17", "station_id": "STATION_01"}'
```

---

### `GET /digital-twin/coil-geometry` & `GET /digital-twin/defect-profile`

Provides 2.5D/3D physical coiler topology and longitudinal flaw density profiling:
- **`GET /digital-twin/coil-geometry`**: Computes Archimedean spiral winding dimensions (Outer Diameter $OD$, coil volume, total weight in tonnes, total wrap laps, and build-up ratio).
- **`GET /digital-twin/defect-profile`**: Discretizes the continuous strip into 10-meter segments and classifies each segment into `GRADE_A_PRIME`, `GRADE_B_COMMERCIAL`, or `SCRAP_REJECT`.

```bash
curl "http://localhost:8000/digital-twin/coil-geometry?strip_length_m=1200&strip_thickness_mm=1.2&inner_diameter_mm=508"
```

```json
{
  "strip_length_m": 1200.0,
  "strip_width_mm": 1250.0,
  "strip_thickness_mm": 1.2,
  "inner_diameter_mm": 508.0,
  "outer_diameter_mm": 1564.2,
  "coil_volume_m3": 1.8,
  "coil_weight_kg": 14130.0,
  "coil_weight_tonnes": 14.13,
  "total_wraps": 440,
  "coil_build_up_ratio": 3.08
}
```

---

### `POST /digital-twin/shear-cut-plan` & `GET /digital-twin/export-cqm`

- **`POST /digital-twin/shear-cut-plan`**: Optimizes flying shear cut coordinates along the continuous strip to excise defect clusters while maximizing continuous Prime Grade-A sections ($\ge L_{\text{min}}$).
- **`GET /digital-twin/export-cqm`**: Generates and downloads standardized Coil Quality Map (CQM) JSON for MES, ERP, and CNC flying shear PLCs.

```bash
curl -X POST http://localhost:8000/digital-twin/shear-cut-plan \
  -H "Content-Type: application/json" \
  -d '{"batch_id": "BATCH-2026-COIL-A", "min_prime_length_m": 200.0}'
```

---

### Zero-Shot Edge Anomaly Detection & Novel Flaw Discovery

Industrial metal rolling and casting processes frequently encounter unseen or rare defect morphologies that supervised object detectors like YOLO have never been trained on. FactoryEye integrates a dual-domain Zero-Shot Edge Anomaly Engine:
- **Dual-Domain Analysis**: Computes 2D Fast Fourier Transform (FFT) log-spectral residual saliency combined with spatial Sobel gradient variance in $< 20\text{ms}$ on CPU.
- **Novel Flaw Quarantine**: Irregularities exceeding sensitivity thresholds ($\tau \ge 0.45$) with Shannon spectral entropy spikes are automatically quarantined into `data/novel_flaw_candidates/`.
- **Human-in-the-Loop Triage**: Quality metallurgists can inspect isolated crops in the UI, assign new defect classes, and promote samples directly into the active learning retraining pipeline.

**Anomaly Endpoints:**
- **`POST /anomaly/detect`**: Multipart image inspection returning composite `anomaly_score`, `is_anomalous`, `spectral_entropy`, localized `anomaly_bboxes`, and Base64 Jet heatmap.
- **`GET /anomaly/stats`**: Real-time telemetry including rolling mean anomaly score, OOD event rate, and texture baseline stability.
- **`GET /anomaly/novel-flaws`**: Quarantined novel flaw candidate gallery.
- **`GET /anomaly/novel-flaws/{filename}/crop`**: High-resolution localized thumbnail crop of candidate anomaly.
- **`POST /anomaly/classify-novel`**: Triage action (`promote` to active retraining pool or `discard`).

```bash
# Scan surface for novel zero-shot anomalies
curl -X POST "http://localhost:8000/anomaly/detect?threshold=0.40&quarantine=true" \
  -F "file=@data/samples/sample_surface.jpg"

# View real-time surface texture stability
curl http://localhost:8000/anomaly/stats
```

---

### Multi-Camera Synchronized Array & Panoramic Seam Stitching

Continuous metallurgical processing lines require full-width optical coverage across $1,000\text{mm} - 2,200\text{mm}$ moving strips at sub-millimeter optical resolution. FactoryEye incorporates a synchronized multi-camera array and edge fusion engine:
- **Calibrated Panoramic Stitching**: Fast linear alpha-ramp feathering across adjacent camera views (e.g. `CAM_TOP_LEFT` + `CAM_TOP_RIGHT` with $50\text{mm}$ overlap) yielding a continuous, artifact-free full-strip panorama in $< 30\text{ms}$ on CPU.
- **Cross-Camera Seam-NMS Defect Fusion**: Detects flaws spanning across the optical boundary seam and merges split partial bounding boxes into unified global defect instances with true physical transverse millimeters ($x_{\text{mm}}$).
- **Dual-Surface Balance Analytics**: Quantifies upper surface vs lower surface defect disparity to isolate single-sided roll mechanical gouging from bulk steel melt inclusions.

**Multi-Camera Endpoints:**
- **`POST /multicam/inspect`**: Ingests multi-camera array images (`file_left`, `file_right`, optional bottom views), runs parallel detection, seam boundary fusion, and generates a Base64 annotated panoramic visualization.
- **`GET /multicam/rig-config`**: Retrieves camera array topology, FOV ranges ($mm$), and overlap width.
- **`POST /multicam/rig-config`**: Dynamically adjusts camera rig calibration (overlap pixels, vertical offsets, feather width).
- **`GET /multicam/status`**: Returns frame synchronization jitter ($ms$), optical alignment stability (`NOMINAL`, `CALIBRATION_REQUIRED`, `DEGRADED`), and composite throughput (FPS).

```bash
# Ingest synchronized dual-camera frames and generate fused panorama
curl -X POST "http://localhost:8000/multicam/inspect?conf=0.25&render_annotated=true" \
  -F "file_left=@data/samples/sample_inclusion.jpg" \
  -F "file_right=@data/samples/sample_scratches.jpg"

# View camera array synchronization telemetry
curl http://localhost:8000/multicam/status
```

---

### Industrial Thermal & Radiometric IR Multimodal Fusion

For high-temperature hot rolling and continuous casting lines ($400^\circ\text{C} - 1250^\circ\text{C}$), FactoryEye fuses optical RGB imagery with Long-Wave Infrared (LWIR) radiometric thermal matrices:

- **Stefan-Boltzmann Emissivity Compensation**: Accounts for surface emissivity variations ($\epsilon = 0.85$ standard hot steel preset) according to $T_{\text{corr}} = T \cdot \left(\frac{\epsilon_{\text{calibrated}}}{0.85}\right)^{0.25}$.
- **Spatial Thermal Gradient Calculation ($\|\nabla T\|$ in $^\circ\text{C/cm}$)**: Applies 2D spatial Sobel derivative operators to isolate true structural fissures from ambient heat dissipation.
- **Multimodal Defect Attribution**: Cross-correlates optical YOLO bounding boxes with localized thermal deltas. Differentiates critical structural hot tears and quench fissures ($\Delta T < -15^\circ\text{C}$ or $> +15^\circ\text{C}$) from superficial optical-only surface scuffs ($|\Delta T| < 5^\circ\text{C}$), preventing false emergency line stoppages.
- **Transverse Crown Profiling**: Computes continuous 5-point thermal distribution across strip width (Left Edge, Quarter Drive, Center Crown, Quarter Work, Right Edge) and flags parabolic crown differential anomalies ($\Delta T_{\text{crown}} = T_{\text{center}} - \frac{T_{\text{left}} + T_{\text{right}}}{2}$).
- **Radiometric Ironbow Visualization**: Renders false-color Ironbow/Inferno heatmaps with embedded isotherm contour lines ($850^\circ\text{C}, 900^\circ\text{C}, 950^\circ\text{C}$) and localized defect temperature tags in Base64 JPEG.

**Thermal Endpoints:**
- **`POST /thermal/inspect`**: Runs synchronized multimodal optical + LWIR thermal analysis, thermal gradient extraction, and isotherm colormap rendering.
- **`GET /thermal/profile`**: Computes 5-point transverse strip thermal distribution and edge-to-center crown differential.
- **`GET /thermal/status`**: Returns radiometric sensor calibration, emissivity factor ($\epsilon$), and inspection frame rate.
- **`POST /thermal/calibrate`**: Dynamically adjusts emissivity, target processing temperature, and crown alarm thresholds.

```bash
# Execute synchronized optical + thermal inspection
curl -X POST "http://localhost:8000/thermal/inspect?conf=0.25&render_annotated=true" \
  -F "file=@data/samples/sample_inclusion.jpg"

# Fetch transverse crown temperature profile
curl http://localhost:8000/thermal/profile?strip_width_mm=1250.0

# Calibrate steel emissivity
curl -X POST "http://localhost:8000/thermal/calibrate" \
  -H "Content-Type: application/json" \
  -d '{"emissivity": 0.88, "crown_tolerance_c": 35.0}'
```

---

### Strip Encoder and Actuator Simulation

On high-speed strip processing lines ($600 - 1500\text{ m/min}$ or $10 - 25\text{ m/s}$), defects detected at Station 0 ($x = 0\text{m}$) must be mechanically or visually tagged at physical actuator stations downstream (e.g. edge paint sprayers at $4.5\text{m}$, ultrasonic validation probes at $9.2\text{m}$, pneumatic scrap diverters at $14.8\text{m}$, and flying shears at $21.5\text{m}$).

FactoryEye accepts encoder pulse counts or displacement and tracks flaws in software. It uses the configured station distance and valve latency to calculate the position where a trigger would be due.

$$s_{\text{trigger}} = s_{\text{flaw}} + L_{\text{station}} - (v_{\text{line}} \cdot t_{\text{valve\_lead}})$$

The repository implements software tracking and simulation. A device driver and hardware acknowledgements would be required for physical firing. Live tracking calculations report `NOT_DISPATCHED`, and isolated simulations report `SIMULATED`.

Set `FACTORYEYE_ADMIN_TOKEN` on the server to enable live control mutations. Send the same value as a bearer token for flaw registration, encoder ticks, and station updates.

- `GET /actuators/status` reports the tracked position, speed, and calculated trigger count. Measured positional accuracy and timing jitter are `null` without hardware measurements.
- `GET /actuators/queue` lists tracked flaws and their evaluated stations.
- `POST /actuators/register-flaw` enqueues a flaw at the current strip position.
- `POST /actuators/encoder-tick` advances the tracked position and returns due trigger calculations.
- `GET /actuators/stations` lists station distances and valve response parameters.
- `POST /actuators/stations/{id}` updates the live station configuration.
- `POST /actuators/simulate-transit` uses a copy of the station configuration and a fresh queue and encoder position.

```bash
# Check encoder tracking and actuator stations status
curl http://localhost:8000/actuators/status

# Register a defect into the downstream actuator tracking queue
curl -X POST "http://localhost:8000/actuators/register-flaw" \
  -H "Authorization: Bearer ${FACTORYEYE_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"defect_class": "crack", "confidence": 0.92, "severity_grade": "CRITICAL", "transverse_mm": 540.0}'

# Advance the tracked strip by 5 meters and return calculated triggers
curl -X POST "http://localhost:8000/actuators/encoder-tick" \
  -H "Authorization: Bearer ${FACTORYEYE_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"delta_meters": 5.0, "current_speed_mpm": 600.0}'

# Run multi-meter transit simulation with 3 injected defects
curl -X POST "http://localhost:8000/actuators/simulate-transit" \
  -H "Content-Type: application/json" \
  -d '{"transit_distance_m": 35.0, "nominal_speed_mpm": 600.0, "inject_flaw_count": 3}'
```

---

## MLflow Experiment Tracking

Every training run is automatically logged. To compare runs:

1. Open [http://localhost:5000](http://localhost:5000)
2. Select the `defect-detection` experiment
3. Click **Compare** to view metrics side by side across runs
4. Under **Models**, view registered versions and their promotion status

**What gets logged per run:**

| Category | Values |
|---|---|
| Parameters | base_model, epochs, image_size, batch_size, learning_rate |
| Metrics | mAP50, mAP50-95, precision, recall |
| Artifacts | best.pt weights, training charts |
| Tags | Auto-tagged if model is promoted to registry |

**Model promotion logic** (in `training/train.py`):

The model is only registered in the MLflow Model Registry if `mAP50 ≥ 0.70`. This prevents accidentally deploying a degraded model. In production you would extend this to compare against the currently deployed version before promoting.

---

## Docker Deployment

Builds and starts both services with one command:

```bash
cd docker
docker compose up --build
```

Services:
- **API** → [http://localhost:8000](http://localhost:8000)
- **MLflow UI** → [http://localhost:5000](http://localhost:5000)

Compose mounts `training/runs/` for checkpoints and retraining outputs. The API container health check uses `/ready`.

To stop:

```bash
docker compose down
```

To rebuild after code changes:

```bash
docker compose up --build --force-recreate
```

---

## Running Tests

```bash
make test
# Or: python3 -m pytest -q
```

The API suite uses labeled fixtures and temporary audit databases. To measure checkpoint accuracy and latency on the intended edge device, run the release gate with a local candidate and a labeled held-out dataset.

```bash
make gate CANDIDATE=/path/to/candidate.pt GATE_DATA=/path/to/data.yaml
```

---

## Deploying to Production

### Option A — Railway (recommended for demos)

1. Push your code to GitHub
2. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub
3. Select your repo → Railway auto-detects the Dockerfile
4. Set environment variables in the Railway dashboard (copy from `.env`)
5. Deploy — you get a live URL in ~2 minutes

### Option B — Docker Hub + any cloud

```bash
# Build and push image
docker build -f docker/Dockerfile -t yourdockerhubname/factoryeye:latest .
docker push yourdockerhubname/factoryeye:latest

# Pull and run on any server
docker pull yourdockerhubname/factoryeye:latest
docker run -p 8000:8000 --env-file .env yourdockerhubname/factoryeye:latest
```

---

## Roadmap

- [x] Automated retraining dataset promotion & Active Learning human-in-the-loop curation queue
- [x] Prometheus metrics endpoint (`/metrics`) for production monitoring
- [x] CI/CD pipeline with GitHub Actions (`.github/workflows/ci.yml`)
- [x] Multi-station yield analytics, Pareto charts & flaw thumbnail crop service
- [x] Saliency attention explainability heatmaps (`/explain`)
- [x] ISO Metallurgical Quality Compliance Certificate generator (`/audit/certificate`)
- [x] Champion vs Challenger SLA model regression gating (`scripts/model_gate.py`)
- [x] Support for RTSP camera streams (`api/rtsp_stream.py`)
- [x] A/B canary testing between model versions in production traffic (`api/canary.py`)
- [x] Zero-shot edge anomaly detection & out-of-distribution novel flaw discovery engine (`api/anomaly_detector.py`)
- [x] Multi-camera synchronized array fusion & panoramic seam stitching engine (`api/multicam.py`)
- [x] Industrial Thermal & Radiometric IR Multimodal Sensor Fusion Engine (`api/thermal_fusion.py`)
- [x] Strip encoder tracking and isolated actuator simulation (`api/actuator_sync.py`)
- [ ] S3 artifact backend for MLflow (replacing local filesystem)

---

## License

MIT License — see `LICENSE` for details.

---
