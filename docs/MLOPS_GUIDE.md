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

## 2. Statistical Data Drift Detection

Industrial rolling conditions change over time due to roll wear, emulsion temperature shifts, surface oxidation, and alloy grade transitions. FactoryEye monitors two complementary statistical drift metrics:

### 2.1 Population Stability Index (PSI)
Used to detect distribution drift in confidence scores:
$$PSI = \sum_{i=1}^{k} (P_i - Q_i) \times \ln\left(\frac{P_i}{Q_i}\right)$$
Where:
- $P_i$: Empirical frequency of detections falling into confidence bin $i$ in current evaluation window.
- $Q_i$: Baseline frequency in the original validation dataset.

**Drift Interpretation Rules:**
- $PSI < 0.10$: Stable distribution (No action needed).
- $0.10 \le PSI < 0.25$: Moderate drift (Warning logged; flag for active learning review).
- $PSI \ge 0.25$: Significant distribution shift (Triggers automated retraining workflow).

### 2.2 Kolmogorov-Smirnov (KS) Test
Used for continuous spatial distributions (longitudinal and transverse coordinate centroids):
$$D = \sup_x |F_{\text{curr}}(x) - F_{\text{base}}(x)|$$
Where $F(x)$ represents the empirical cumulative distribution function (eCDF). A $p\text{-value} < 0.05$ flags non-random spatial clustering (e.g. roll mechanical gouge).

**Querying Drift Telemetry via REST:**
```bash
curl http://localhost:8000/drift/stats
```

---

## 3. Active Learning & Zero-Shot Anomaly Isolation

FactoryEye captures edge cases without disrupting the primary high-speed rejection path.

### 3.1 Novel Flaw Quarantine Flow
1. Detections with confidence below the nominal threshold ($\text{conf} < 0.35$) or flagged by the 2D FFT Spectral Residual Engine are stored in `data/novel_flaw_candidates/`.
2. Image crops, bounding coordinates, spectral entropy, and thermal gradients are bundled with each candidate.
3. Quality metallurgists review candidates through the FactoryEye Web UI:
   - **Promote**: Adds image and ground truth annotations into `data/retrain_dataset/images/` and `labels/`.
   - **Discard**: Purges false triggers (e.g. ambient condensation drips).

### 3.2 Active Learning API Interaction
```bash
# 1. Fetch pending candidate review queue
curl http://localhost:8000/active-learning/queue?limit=20

# 2. Inspect candidate ROI crop
curl -O http://localhost:8000/active-learning/sample/novel_flaw_20261129_001.jpg

# 3. Promote reviewed candidate into retraining dataset
curl -X POST http://localhost:8000/active-learning/review \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "novel_flaw_20261129_001.jpg",
    "action": "promote",
    "verified_label": "chill_cracks",
    "bbox": [140, 220, 260, 340]
  }'
```

---

## 4. Automated Retraining Pipeline & MLflow Tracking

When retraining is triggered (manually via API or automatically by drift/sample thresholds):

### 4.1 Retraining Execution Flow (`api/retrain.py`)
1. **Dataset Snapshotting**: Retraining samples are aggregated with baseline training data to prevent catastrophic forgetting.
2. **Fine-Tuning**: Executes transfer learning on YOLOv8 object detection backbone using pre-configured hyperparameters:
   - Epochs: 25–50
   - Batch size: 16
   - Image size: $640 \times 640$
   - Optimizer: AdamW / SGD with cosine learning rate scheduling
3. **MLflow Run Logging**: Logs loss curves, validation precision, recall, mAP@50, mAP@50-95, and weight checkpoints under experiment `defect-detection`.

### 4.2 Automated Quality SLA Gating
Before any newly trained weights can be deployed to production, the candidate model must pass three automated safety gates:
1. **mAP Regression Gate**: Candidate model mAP@50 must not regress by more than $2.0\%$ compared to current production champion:
   $$\text{mAP}_{\text{challenger}} \ge \text{mAP}_{\text{champion}} - 0.02$$
2. **Latency SLA Gate**: P95 batch-1 inference latency on the target edge execution provider must be strictly under the real-time threshold:
   $$\text{Latency}_{\text{P95}} \le 35.0\text{ ms}$$
3. **Severe Flaw Recall Gate**: Recall on critical safety classes (`crazing`, `cracks`, `chill_cracks`) must be $\ge 95.0\%$.

### 4.3 Triggering a Retraining Job
```bash
curl -X POST http://localhost:8000/retrain/trigger \
  -H "Content-Type: application/json" \
  -d '{
    "epochs": 30,
    "batch_size": 16,
    "learning_rate": 0.001,
    "force_retrain": false
  }'
```

---

## 5. A/B Canary Model Governance

FactoryEye provides live factory traffic routing to validate candidate models under real-world optical noise, scale variation, and lighting conditions before full cutover.

### 5.1 Architecture & Traffic Routing (`api/canary.py`)
- **Champion Model**: Current production model handling $100 - X\%$ of live inference requests.
- **Challenger Model**: Candidate model receiving $X\%$ of live inspection frames (typically $10\% \to 25\% \to 50\%$).
- **Fail-Safe Actuation Guarantee**: Actuator drop gates and paint sprayers always defer to the Champion model during canary evaluation unless explicitly configured.

```bash
# Configure 20% traffic split to Challenger
curl -X POST http://localhost:8000/canary/config \
  -H "Content-Type: application/json" \
  -d '{
    "enabled": true,
    "challenger_traffic_percent": 20.0,
    "challenger_model_path": "training/runs/train/candidate_v2/weights/best.pt"
  }'

# Query side-by-side performance telemetry
curl http://localhost:8000/canary/metrics
```

### 5.2 Zero-Downtime Cutover & Automated Rollback
- **Promote Challenger**: Swaps Challenger weights to Champion without dropping a single camera frame:
  ```bash
  curl -X POST http://localhost:8000/canary/promote
  ```
- **Emergency Rollback**: If Challenger latency exceeds SLA or error rate exceeds $0.5\%$, the circuit breaker automatically sets traffic split to $0.0\%$:
  ```bash
  curl -X POST http://localhost:8000/canary/rollback
  ```

---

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
