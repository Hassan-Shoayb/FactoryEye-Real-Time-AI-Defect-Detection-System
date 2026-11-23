# FactoryEye — Complete REST API & Integration Reference

The FactoryEye REST API provides 43 enterprise endpoints organized into 12 functional modules.

Interactive OpenAPI documentation is available at `http://localhost:8000/docs` (Swagger UI) and `http://localhost:8000/redoc` (ReDoc).

---

## Table of Contents

1. [System Health & Core Inference](#1-system-health--core-inference)
2. [MLOps & Active Learning](#2-mlops--active-learning)
3. [A/B Canary Model Governance](#3-ab-canary-model-governance)
4. [Continuous Retraining Pipeline](#4-continuous-retraining-pipeline)
5. [Automated Root Cause Analysis (RCA)](#5-automated-root-cause-analysis-rca)
6. [Cryptographic Quality Audit Ledger](#6-cryptographic-quality-audit-ledger)
7. [Coil Digital Twin & Flying Shear Optimization](#7-coil-digital-twin--flying-shear-optimization)
8. [Zero-Shot Edge Anomaly Detection](#8-zero-shot-edge-anomaly-detection)
9. [Multi-Camera Synchronized Array Fusion](#9-multi-camera-synchronized-array-fusion)
10. [Industrial Thermal & Radiometric IR Fusion](#10-industrial-thermal--radiometric-ir-fusion)
11. [Strip Encoder & Actuator Synchronization](#11-strip-encoder--actuator-synchronization)
12. [QA Audit Trail & Quality Certificates](#12-qa-audit-trail--quality-certificates)

---

## 1. System Health & Core Inference

### `GET /health`
Liveness and readiness check. Returns model status, active backend, and version.

```bash
curl http://localhost:8000/health
```

**Response (200 OK):**
```json
{
  "status": "ok",
  "model_loaded": true,
  "model_path": "training/runs/train/weights/best.pt",
  "version": "1.0.0"
}
```

---

### `GET /system/info`
Returns host hardware acceleration, device (`cpu`, `cuda`, `mps`), memory, and backend (`PyTorch`, `ONNXRuntime`).

```bash
curl http://localhost:8000/system/info
```

---

### `POST /predict`
Upload a single image. Runs object detection, severity assessment, and returns bounding boxes, defect classifications, confidence scores, and optional Base64 annotated image.

```bash
curl -X POST "http://localhost:8000/predict?conf=0.35&render_annotated=true" \
  -F "file=@data/samples/sample_surface.jpg"
```

**Query Parameters:**
- `conf` (float, default `0.35`): Confidence threshold.
- `render_annotated` (bool, default `true`): Include Base64 JPEG with drawn bounding boxes.

**Response (200 OK):**
```json
{
  "detections": [
    {
      "label": "scratches",
      "confidence": 0.913,
      "bbox": [120, 45, 310, 180]
    }
  ],
  "defect_count": 1,
  "defect_detected": true,
  "inference_ms": 28.4,
  "annotated_image": "data:image/jpeg;base64,/9j/4AAQ..."
}
```

---

### `POST /predict-video`
Processes uploaded MP4/AVI video files at a configurable frame stride and returns a chronological defect summary.

```bash
curl -X POST "http://localhost:8000/predict-video?conf=0.30&frame_stride=5" \
  -F "file=@data/samples/test_video.mp4"
```

---

### `POST /explain`
Computes saliency attention heatmaps using backpropagated gradient activations. Superimposes Jet colormap to visualize what features triggered the AI prediction.

```bash
curl -X POST "http://localhost:8000/explain?conf=0.25" \
  -F "file=@data/samples/sample_surface.jpg"
```

---

## 2. MLOps & Active Learning

### `GET /drift/stats`
Returns rolling average detection confidence, prediction drift alerts, and active learning queue depth.

```bash
curl http://localhost:8000/drift/stats
```

---

### `GET /active-learning/queue`
Lists candidate ambiguous defect samples ($0.30 \le \text{confidence} \le 0.55$) sequestered during live factory inspection for metallurgist verification.

```bash
curl "http://localhost:8000/active-learning/queue?limit=50"
```

---

### `GET /active-learning/sample/{filename}`
Retrieves raw image bytes of an active learning sample for high-resolution human inspection.

```bash
curl "http://localhost:8000/active-learning/sample/sample_1788814279327_conf_48.jpg" -o sample.jpg
```

---

### `POST /active-learning/review`
Submits human triage decision (`approve`, `relabel`, `discard`). Approved and relabeled samples are automatically promoted to `data/curated_training_set/` for next-generation fine-tuning.

```bash
curl -X POST http://localhost:8000/active-learning/review \
  -H "Content-Type: application/json" \
  -d '{"filename": "sample_1788814279327_conf_48.jpg", "action": "approve", "verified_class": "scratches"}'
```

---

## 3. A/B Canary Model Governance

### `GET /canary/config` & `POST /canary/config`
Inspects or dynamically updates live A/B canary routing split percentages and candidate challenger models without container restart.

```bash
# Get config
curl http://localhost:8000/canary/config

# Update split: route 30% traffic to candidate weights
curl -X POST http://localhost:8000/canary/config \
  -H "Content-Type: application/json" \
  -d '{"enabled": true, "canary_percentage": 30.0, "canary_path": "training/runs/train/weights/best.pt"}'
```

---

### `GET /canary/metrics`
Returns side-by-side SLA comparative performance analytics between Champion and Canary models.

```bash
curl http://localhost:8000/canary/metrics
```

---

### `POST /canary/rollback` & `POST /canary/promote`
- `POST /canary/rollback`: Emergency kill-switch. Instantly redirects 100% of factory traffic to primary Champion.
- `POST /canary/promote`: Zero-downtime model promotion. Promotes candidate model as new Champion and resets canary traffic to 0%.

---

## 4. Continuous Retraining Pipeline

### `GET /retrain/curated-summary`
Returns counts and class breakdown of verified active learning samples ready for fine-tuning in `data/curated_training_set/`.

```bash
curl http://localhost:8000/retrain/curated-summary
```

---

### `POST /retrain/trigger`
Asynchronously launches background continuous retraining with automatic SLA gating.

```bash
curl -X POST http://localhost:8000/retrain/trigger \
  -H "Content-Type: application/json" \
  -d '{
    "epochs": 20,
    "batch_size": 16,
    "auto_mount_canary": true,
    "canary_split_percent": 25.0,
    "sla_max_latency_ms": 30.0,
    "dry_run": false
  }'
```

---

### `GET /retrain/status/{job_id}` & `GET /retrain/jobs`
- `GET /retrain/status/{job_id}`: Real-time progress reporting, streaming logs, SLA verification status, and canary deployment state.
- `GET /retrain/jobs`: Returns chronological audit history of all retraining runs executed on the cluster.

---

## 5. Automated Root Cause Analysis (RCA)

### `GET /rca/diagnostics`
Analyzes spatial defect clustering across Left Edge ($0 - 30\%$), Center Strip ($30 - 70\%$), and Right Edge ($70 - 100\%$) lanes, calculates roll periodic pitch recurrence harmonics ($P = \pi \times D$), and attributes machine subsystem faults.

```bash
curl "http://localhost:8000/rca/diagnostics?limit=100"
```

---

### `GET /rca/spatial-map`
Returns normalized 2D defect coordinates across transverse strip width (0.0 to 1.0) and longitudinal progression for visual spatial defect scatter heatmaps.

```bash
curl "http://localhost:8000/rca/spatial-map?limit=100"
```

---

### `POST /rca/work-orders` & `GET /rca/work-orders`
- `POST /rca/work-orders`: Generates and persists a structured corrective maintenance work order dispatched directly to the plant CMMS.
- `GET /rca/work-orders`: Retrieves history of all active maintenance work orders.

---

## 6. Cryptographic Quality Audit Ledger

### `GET /ledger/status` & `GET /ledger/verify`
- `GET /ledger/status`: Returns current blockchain height, genesis hash, latest block hash, and total sealed defect records.
- `GET /ledger/verify`: Traverses the cryptographic hash-chain, recomputing block SHA-256 digests and validating HMAC digital signatures.

```bash
curl http://localhost:8000/ledger/verify
```

---

### `POST /ledger/seal` & `GET /ledger/blocks`
- `POST /ledger/seal`: Cryptographically seals an inspection batch into an immutable block with a SHA-256 Merkle tree root and HMAC digital signature.
- `GET /ledger/blocks`: Chronological block explorer returning all sealed blocks in the immutable chain.

```bash
curl -X POST http://localhost:8000/ledger/seal \
  -H "Content-Type: application/json" \
  -d '{"batch_id": "BATCH-2026-COIL-A", "notes": "Production cold-rolled coil certified."}'
```

---

## 7. Coil Digital Twin & Flying Shear Optimization

### `GET /digital-twin/coil-geometry`
Computes Archimedean spiral winding dimensions (Outer Diameter $OD$, coil volume, total weight in tonnes, total wrap laps, and build-up ratio).

```bash
curl "http://localhost:8000/digital-twin/coil-geometry?strip_length_m=1200&strip_thickness_mm=1.2&inner_diameter_mm=508"
```

---

### `GET /digital-twin/defect-profile`
Discretizes the continuous strip into 10-meter segments and classifies each segment into `GRADE_A_PRIME`, `GRADE_B_COMMERCIAL`, or `SCRAP_REJECT`.

```bash
curl "http://localhost:8000/digital-twin/defect-profile?batch_id=BATCH-2026-COIL-A&strip_length_m=1200"
```

---

### `POST /digital-twin/shear-cut-plan` & `GET /digital-twin/export-cqm`
- `POST /digital-twin/shear-cut-plan`: Optimizes flying shear cut coordinates along the continuous strip to excise defect clusters while maximizing continuous Prime Grade-A sections ($\ge L_{\text{min}}$).
- `GET /digital-twin/export-cqm`: Generates and downloads standardized Coil Quality Map (CQM) JSON for MES, ERP, and CNC flying shear PLCs.

```bash
curl -X POST http://localhost:8000/digital-twin/shear-cut-plan \
  -H "Content-Type: application/json" \
  -d '{"batch_id": "BATCH-2026-COIL-A", "min_prime_length_m": 200.0}'
```

---

## 8. Zero-Shot Edge Anomaly Detection

### `POST /anomaly/detect`
Performs dual-domain 2D FFT spectral residual and Sobel gradient variance analysis to discover novel defects beyond trained supervised classes.

```bash
curl -X POST "http://localhost:8000/anomaly/detect?threshold=0.40&quarantine=true" \
  -F "file=@data/samples/sample_surface.jpg"
```

---

### `GET /anomaly/stats`, `GET /anomaly/novel-flaws`, & `POST /anomaly/classify-novel`
- `GET /anomaly/stats`: Real-time telemetry including rolling mean anomaly score, OOD event rate, and texture baseline stability.
- `GET /anomaly/novel-flaws`: Quarantined novel flaw candidate gallery.
- `POST /anomaly/classify-novel`: Triage action (`promote` to active retraining pool or `discard`).

---

## 9. Multi-Camera Synchronized Array Fusion

### `POST /multicam/inspect`
Ingests multi-camera array images (`file_left`, `file_right`), runs parallel detection, executes seam boundary fusion, and generates a Base64 annotated panoramic visualization.

```bash
curl -X POST "http://localhost:8000/multicam/inspect?conf=0.25&render_annotated=true" \
  -F "file_left=@data/samples/sample_inclusion.jpg" \
  -F "file_right=@data/samples/sample_scratches.jpg"
```

---

### `GET /multicam/rig-config`, `POST /multicam/rig-config`, & `GET /multicam/status`
- `GET /multicam/rig-config`: Retrieves camera array topology, FOV ranges ($mm$), and overlap width.
- `POST /multicam/rig-config`: Dynamically adjusts camera rig calibration (overlap pixels, vertical offsets, feather width).
- `GET /multicam/status`: Returns frame synchronization jitter ($ms$), optical alignment stability, and composite throughput (FPS).

---

## 10. Industrial Thermal & Radiometric IR Fusion

### `POST /thermal/inspect`
Ingests optical RGB image and optional radiometric LWIR thermal matrix. Cross-correlates optical defects with thermal gradients, verifying structural hot tears/quench cracks vs superficial marks.

```bash
curl -X POST "http://localhost:8000/thermal/inspect?conf=0.25&render_annotated=true" \
  -F "file=@data/samples/sample_inclusion.jpg"
```

---

### `GET /thermal/profile`, `GET /thermal/status`, & `POST /thermal/calibrate`
- `GET /thermal/profile`: Computes 5-point transverse strip thermal distribution and edge-to-center crown differential ($\Delta T_{\text{crown}}$).
- `GET /thermal/status`: Returns radiometric sensor calibration, emissivity factor ($\epsilon$), and inspection frame rate.
- `POST /thermal/calibrate`: Dynamically adjusts emissivity, target processing temperature, and crown alarm thresholds.

---

## 11. Strip Encoder & Actuator Synchronization

### `GET /actuators/status`
Returns rotary quadrature encoder position, line velocity ($m/s, m/min$), tracked flaw count in transit, firing accuracy ($\pm\text{mm}$), and timing jitter ($\text{ms}$).

```bash
curl http://localhost:8000/actuators/status
```

---

### `GET /actuators/queue` & `POST /actuators/register-flaw`
- `GET /actuators/queue`: Returns active FIFO queue of flaws traveling along downstream conveyor.
- `POST /actuators/register-flaw`: Enqueues detected defects for downstream actuator firing.

```bash
curl -X POST "http://localhost:8000/actuators/register-flaw" \
  -H "Content-Type: application/json" \
  -d '{"defect_class": "crack", "confidence": 0.92, "severity_grade": "CRITICAL", "transverse_mm": 540.0}'
```

---

### `POST /actuators/encoder-tick`
Advances line displacement via encoder pulses or delta meters, evaluates valve lead compensation, and fires digital output trigger events.

```bash
curl -X POST "http://localhost:8000/actuators/encoder-tick" \
  -H "Content-Type: application/json" \
  -d '{"delta_meters": 5.0, "current_speed_mpm": 600.0}'
```

---

### `GET /actuators/stations`, `POST /actuators/stations/{id}`, & `POST /actuators/simulate-transit`
- `GET /actuators/stations`: Lists physical actuator stations, downstream distances ($m$), and valve latency parameters.
- `POST /actuators/stations/{id}`: Dynamically calibrates station distance, lead latency, and channel assignment.
- `POST /actuators/simulate-transit`: Runs an end-to-end multi-meter transit simulation across all downstream stations with injected defects.

```bash
curl -X POST "http://localhost:8000/actuators/simulate-transit" \
  -H "Content-Type: application/json" \
  -d '{"transit_distance_m": 35.0, "nominal_speed_mpm": 600.0, "inject_flaw_count": 3}'
```

---

## 12. QA Audit Trail & Quality Certificates

### `GET /audit/defects` & `GET /audit/defects/{id}/crop`
- `GET /audit/defects`: Paginated historical defect query filtered by station ID, defect class, and confidence.
- `GET /audit/defects/{id}/crop`: High-resolution localized thumbnail crop of historical defect instance.

---

### `GET /audit/stats/summary` & `GET /audit/stats/trends`
- `GET /audit/stats/summary`: Real-time inspection counts, defect discovery rate, quality yield percentage, and mean latency.
- `GET /audit/stats/trends`: Time-series trend analytics and Pareto defect class breakdown.

---

### `GET /audit/certificate` & `GET /audit/export`
- `GET /audit/certificate`: Renders interactive ISO 9001 / EN 10204 3.1 Metallurgical Inspection Certificate with Merkle root digest and QR code.
- `GET /audit/export`: Exports complete defect audit log as a downloadable CSV.

---

### `GET /metrics`
Prometheus metrics endpoint exporting request latency histograms, total images processed, defect classification counters, and canary traffic distribution.

```bash
curl http://localhost:8000/metrics
```
