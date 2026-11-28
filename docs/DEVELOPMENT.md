# FactoryEye — Developer & Contributor Guide

This document outlines local environment setup, architecture guidelines, test execution, schema contracts, and extension workflows for engineers contributing to FactoryEye.

---

## 1. Local Development Setup

### 1.1 Prerequisites
- Python 3.10, 3.11, or 3.12
- Git, Make, Docker (optional for containerized runs)
- Node.js (optional, only if bundling custom frontends)

### 1.2 Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/FactoryEye-Real-Time-AI-Defect-Detection-System.git
cd FactoryEye-Real-Time-AI-Defect-Detection-System

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install core and testing dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install pytest httpx
```

### 1.3 Running Development Servers
```bash
# Run FastAPI Backend with Hot Reloading
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Serve Frontend Dashboard (Python HTTP Server)
python3 -m http.server 3000 --directory frontend
```
Navigate to:
- **Web Dashboard**: `http://localhost:3000`
- **Swagger API Docs**: `http://localhost:8000/docs`
- **ReDoc Schema**: `http://localhost:8000/redoc`

---

## 2. Running Test Suites

FactoryEye maintains a comprehensive test suite covering all 43 REST endpoints, edge subsystems, and mock hardware interfaces.

```bash
# Run full automated test suite with verbose logging
python3 -u tests/test_api.py

# Alternatively, run via pytest
pytest tests/ -v
```

### 2.1 Test Coverage Focus Areas
- `test_health_endpoint`: Health and readiness checks.
- `test_system_hardware_info_endpoint`: Edge hardware profiling.
- `test_predict_image_success` / `test_predict_rejects_*`: Input validation & inference.
- `test_explainability_heatmap_endpoint`: Grad-CAM / Eigen-CAM generation.
- `test_active_learning_*`: Queue curation, promotion, and discarding.
- `test_canary_*`: Traffic splitting, side-by-side metric tracking, rollback, and promotion.
- `test_retrain_*`: Retraining triggers, SLA gating, and weight persistence.
- `test_rca_*`: Pitch harmonics, roll diameter matching, and CMMS work order generation.
- `test_ledger_*`: SHA-256 Merkle chain construction and full tamper verification.
- `test_digital_twin_*`: 3D Archimedean coil projection and flying shear optimization.
- `test_anomaly_*`: 2D FFT spectral residual detection and novel flaw quarantine.
- `test_multicam_*`: Alpha-feathered panoramic stitching and seam-NMS deduplication.
- `test_thermal_*`: Emissivity compensation, thermal gradient operators, and crown profiling.
- `test_actuator_*`: Encoder pulse integration, valve lead compensation, and transit simulation.

---

## 3. Architecture & Code Structure

```
├── api/                        # FastAPI Enterprise Edge Backend
│   ├── main.py                 # FastAPI application, routing, lifespan handlers
│   ├── schemas.py              # Pydantic v2 data models & request/response contracts
│   ├── inference.py            # Multi-backend model inference engine (PyTorch/ONNX)
│   ├── config.py               # Pydantic BaseSettings & environment variables
│   ├── database.py             # SQLite audit trail & defect persistence
│   ├── metrics.py              # Prometheus metric counters, gauges, histograms
│   ├── mqtt_publisher.py       # Industrial MQTT event publisher
│   ├── severity.py             # ISO severity classification & scrap grading
│   ├── explainability.py       # Grad-CAM / Eigen-CAM visual saliency heatmaps
│   ├── drift.py                # PSI & Kolmogorov-Smirnov statistical drift engine
│   ├── canary.py               # A/B Canary traffic routing & SLA benchmarking
│   ├── retrain.py              # Active learning orchestrator & fine-tuning worker
│   ├── rca.py                  # Pitch harmonic autocorrelation & CMMS work orders
│   ├── ledger.py               # SHA-256 Merkle hash-chain & tamper audit engine
│   ├── certificate.py          # ISO 9001 / EN 10204 cryptographic certificate engine
│   ├── digital_twin.py         # 3D Archimedean coil digital twin & shear optimizer
│   ├── anomaly_detector.py     # 2D FFT spectral residual zero-shot anomaly detector
│   ├── multicam.py             # Panoramic seam alpha-blending & seam-NMS fusion
│   ├── thermal_fusion.py       # Radiometric LWIR infrared & optical multimodal fusion
│   └── actuator_sync.py        # Line encoder synchronizer & deterministic actuator dispatch
├── frontend/                   # Real-time Web Operator Dashboard
│   ├── index.html              # Single-page dashboard UI (10 enterprise modules)
│   ├── app.js                  # Frontend state management & live API client
│   └── style.css               # Industrial dark-theme design system
├── tests/                      # Automated Test Suite
│   └── test_api.py             # Exhaustive test suite covering all 43 endpoints
├── docs/                       # Enterprise Documentation Hub
│   ├── ARCHITECTURE.md         # Full ISA-95 architectural specification
│   ├── API_GUIDE.md            # Exhaustive 43-endpoint REST API reference
│   ├── DEPLOYMENT.md           # Docker, Kubernetes, Edge IPC deployment guide
│   ├── HARDWARE_SETUP.md       # Optical, thermal, encoder, actuator wiring manual
│   ├── MLOPS_GUIDE.md          # Continuous learning, drift, active learning, canary
│   ├── TROUBLESHOOTING.md      # Field diagnostic symptom trees and remediation
│   └── DEVELOPMENT.md          # Local setup, testing, and contribution guide
└── docker/                     # Container Definitions
    ├── Dockerfile.api          # Multi-stage production API image
    └── docker-compose.yml      # Multi-container orchestration (API, MLflow, Mosquitto)
```

---

## 4. Schema Contracts & Pydantic Conventions

All API interfaces are strictly typed using **Pydantic v2**:
- Requests and responses must define clear `Field(..., description=...)` annotations.
- Bounding boxes are normalized or integer pixel coordinates structured as `[x1, y1, x2, y2]`.
- Timestamps must follow ISO-8601 formatting (`YYYY-MM-DDTHH:MM:SS.ffffffZ`).
- Error responses return standardized JSON schemas with descriptive error details.

---

## 5. Adding New Extensions

### 5.1 Adding a New Defect Classification Category
1. Update `api/schemas.py`: Add the defect label to `DefectClass` enum or documentation.
2. Update `api/severity.py`: Define severity weights (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) and scrap downgrade rules.
3. Update `api/rca.py`: Add causal failure modes and machine attribution rules.
4. Update `tests/test_api.py`: Add unit test verifying the new defect category is parsed and classified properly.

### 5.2 Adding a New Physical Actuator Station
1. Define station properties in `api/actuator_sync.py` or register dynamically via `POST /actuators/stations/{station_id}`:
   - `station_name`: Descriptive display name.
   - `actuator_type`: Pneumatic diverter, laser marker, or flying shear.
   - `downstream_distance_m`: Physical distance from optical camera inspection line (in meters).
   - `transverse_coverage_mm`: Usable width range across strip.
   - `valve_response_time_ms`: Solenoid lead time compensation in milliseconds.
2. Verify via `POST /actuators/simulate-transit` in the test suite.
