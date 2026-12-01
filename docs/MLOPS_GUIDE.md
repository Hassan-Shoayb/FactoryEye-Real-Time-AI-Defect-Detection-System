# FactoryEye — Industrial MLOps & Continuous Learning Guide

This guide details the closed-loop MLOps architecture of **FactoryEye**, covering continuous data drift monitoring, active learning curation, automated model retraining, SLA validation gating, A/B canary routing, and model explainability.

---

## 1. MLOps Architecture & Closed-Loop Lifecycle

FactoryEye is designed for zero-downtime continuous learning on edge processing lines:

```
                  ┌────────────────────────────────────────┐
                  │        High-Speed Optical Video         │
                  │       & Radiometric Thermal Feeds      │
                  └───────────────────┬────────────────────┘
                                      │
                                      ▼
                        ┌───────────────────────────┐
                        │   Champion Edge Model     │
                        │    (ONNX Runtime / PT)    │
                        └─────────────┬─────────────┘
                                      │
                 ┌────────────────────┴────────────────────┐
                 │                                         │
                 ▼                                         ▼
   ┌───────────────────────────┐             ┌───────────────────────────┐
   │ High-Confidence Detections│             │ Low-Confidence / Novel    │
   │    (Pneumatic Actuation   │             │ Anomaly Irregularities    │
   │    & Ledger Logging)      │             │ (Conf < 0.35 or FFT OOD)  │
   └───────────────────────────┘             └─────────────┬─────────────┘
                                                           │
                                                           ▼
                                             ┌───────────────────────────┐
                                             │ Active Learning Queue &   │
                                             │ Novel Flaw Isolation Pool │
                                             └─────────────┬─────────────┘
                                                           │
                                                           ▼
                                             ┌───────────────────────────┐
                                             │ Quality Metallurgist      │
                                             │ Human-in-the-Loop Review  │
                                             │ (Promote / Discard / Class│
                                             └─────────────┬─────────────┘
                                                           │
                                                           ▼
                                             ┌───────────────────────────┐
                                             │ Automated Retraining Job  │
                                             │ (MLflow Run + Weights)    │
                                             └─────────────┬─────────────┘
                                                           │
                                                           ▼
                                             ┌───────────────────────────┐
                                             │ SLA & Regression Gate     │
                                             │ (mAP Drop < 2%, Lat <35ms)│
                                             └─────────────┬─────────────┘
                                                           │ Pass
                                                           ▼
                                             ┌───────────────────────────┐
                                             │ A/B Canary Traffic Split  │
                                             │ (10% -> 25% -> 50% -> 100%)│
                                             └───────────────────────────┘
```

---

## 2. Confidence Monitoring

FactoryEye compares a rolling mean of detection confidences to a configured threshold. Ambiguous detections contribute frames to the active learning queue. Use labeled inspections from representative coils to assess actual model recall and false rejects.

```bash
curl http://localhost:8000/drift/stats
```

## 3. Review Training Samples

Review queued images and submit a verified FactoryEye class and a bounding box in image pixels `[x1, y1, x2, y2]`. The API writes normalized YOLO box annotations into the curated training set. Class-only approvals are saved as drafts. Finish drafts in an annotation tool by replacing the comment in the matching `labels/*.txt` file with YOLO detection rows. The anomaly quarantine retains experimental labels until they fit the configured class taxonomy.

```bash
curl 'http://localhost:8000/active-learning/queue?limit=20'

curl -X POST http://localhost:8000/active-learning/review \
  -H "Authorization: Bearer ${FACTORYEYE_ADMIN_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{
    "filename": "sample_1788814279327_conf_48.jpg",
    "action": "approve",
    "verified_class": "scratches",
    "verified_bbox": [60, 80, 100, 140]
  }'
```

## 4. Retraining and Release Evaluation

### Dataset

Set `FACTORYEYE_RETRAIN_DATA` to a local YOLO dataset YAML. The default is `data/processed/data.yaml`. Use the six class IDs from `training/config.yaml`; split related frames by coil before generating the dataset. Keep a coil entirely in one split, including duplicate camera views and crops from that coil. Reserve test coils for comparisons after training and threshold selection.

For a YAML file next to `images/` and `labels/`, use:

```yaml
path: .
train: images/train
val: images/val
test: images/test
names: [crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches]
```

The split paths are relative to `path`, and a relative `path` resolves from the YAML directory. Each split can name an image directory or a text manifest of image paths. Put annotations under the matching `labels/` tree. Provide at least one labeled example for every class in the held-out test split. Give reviewed clean frames an empty label file so the gate can measure the clean-frame detection rate. The gate checks for byte-identical overlap between test and the training or validation splits. Coil IDs and capture provenance are needed to catch related frames with different encodings.

### Training

A real job adds reviewed detection samples to the training split, fine-tunes a local checkpoint, and saves a separate candidate under `training/runs/retrain/<job_id>/fit/weights/best.pt`. Use `FACTORYEYE_RETRAIN_BASE_MODEL` to configure an alternate trusted local PyTorch checkpoint, such as when the active champion serves ONNX. Set `FACTORYEYE_RETRAIN_DEVICE` to override the training device. Evaluation uses the serving device. The job writes checkpoint digests, metrics, and the gate decision to `gate-report.json` beside the training run. The standalone training CLI integrates with MLflow.

```bash
curl -X POST http://localhost:8000/retrain/trigger \
  -H "Authorization: Bearer ${FACTORYEYE_ADMIN_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{
    "epochs": 30,
    "batch_size": 16,
    "sla_max_latency_ms": 30,
    "auto_mount_canary": true,
    "canary_split_percent": 10,
    "dry_run": false
  }'
```

Poll `GET /retrain/status/{job_id}` for progress and measured results. Set `dry_run` to `true` to check submission and polling without a training run. This returns empty measurement and candidate fields.

### Release Gate

The gate runs the champion and candidate on the same held-out images. Its default criteria are:

- Candidate mAP50 of at least 0.70.
- A drop of at most two percentage points in mAP50–95 and in recall for each class. Recall uses the configured inference confidence and IoU 0.50.
- An increase of at most two percentage points in the detection rate on labeled clean frames, when available.
- Candidate batch-one P95 latency at or below the configured budget on the evaluation device.

Use the CLI for a reproducible comparison between two explicit checkpoints.

```bash
python scripts/model_gate.py \
  --champion training/runs/train/weights/best.pt \
  --challenger /path/to/candidate.pt \
  --data data/processed/data.yaml \
  --device cpu --confidence 0.50 --max-latency 30
```

A rejected comparison or missing input returns a nonzero exit status. For GitHub Actions, configure a self-hosted runner labeled `factoryeye-validation` with the project dependencies and the two checkpoints and dataset available locally. In the repository’s `model-validation` environment set `FACTORYEYE_GATE_CHAMPION`, `FACTORYEYE_GATE_CANDIDATE`, and `FACTORYEYE_GATE_DATA`. Set `FACTORYEYE_GATE_DEVICE`, `FACTORYEYE_GATE_CONFIDENCE`, and `FACTORYEYE_GATE_MAX_LATENCY` to match your service. Dispatch **FactoryEye CI & Model Governance** from `main` with `run_model_gate` selected.

## 5. Canary Model Governance

An evaluated candidate can enter canary traffic when the retraining job requests `auto_mount_canary`. Inspect `GET /canary/metrics` and review detections against ground truth before increasing traffic or promoting. Candidate deployment and promotion use the administrator token.

```bash
curl -X POST http://localhost:8000/canary/config \
  -H "Authorization: Bearer ${FACTORYEYE_ADMIN_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"enabled": true, "canary_percentage": 20}'

curl -X POST http://localhost:8000/canary/promote \
  -H "Authorization: Bearer ${FACTORYEYE_ADMIN_TOKEN}"

curl -X POST http://localhost:8000/canary/rollback \
  -H "Authorization: Bearer ${FACTORYEYE_ADMIN_TOKEN}"
```

## 6. Model Explainability Engine (Eigen-CAM / Grad-CAM)

To satisfy ISO 9001 quality auditability, metallurgists can inspect visual activation heatmaps to verify that neural network attention corresponds to physical metallurgical fissures rather than surface oil patterns or water droplets:

```bash
curl -X POST "http://localhost:8000/explain?conf=0.25" \
  -F "file=@data/samples/sample_surface.jpg"
```

The response includes:
- Layer activation heatmap overlays (Base64 JPEG).
- Peak activation coordinates.
- Signal-to-noise ratio of visual attention.
