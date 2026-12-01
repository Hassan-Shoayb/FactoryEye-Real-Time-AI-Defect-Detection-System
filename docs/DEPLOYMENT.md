# FactoryEye — Production Deployment & Operations Guide

This guide covers production deployment of FactoryEye on industrial edge compute infrastructure, containerized edge clusters, and on-premise factory servers.

---

## 1. Edge Hardware Sizing & Recommended Platforms

FactoryEye is optimized for both CPU-only and GPU-accelerated industrial edge compute platforms:

| Tier | Recommended Hardware | Compute Specs | Target Workload | Latency SLA |
|---|---|---|---|---|
| **Tier 1 (Edge Micro)** | Advantech MIC-770 / Siemens IPC547J | Intel Core i7 13th Gen, 32GB RAM | Single camera line, 600 mpm, CPU inference | $< 35\text{ms}$ |
| **Tier 2 (GPU Edge)** | NVIDIA Jetson AGX Orin (64GB) | 275 TOPS, Ampere GPU, 64GB LPDDR5 | Multi-Camera Array (2-4 views) + Thermal IR | $< 18\text{ms}$ |
| **Tier 3 (Plant Cluster)** | Dell PowerEdge XR12 / Supermicro Edge | 2× NVIDIA RTX 4090 / L4, 128GB RAM | Full mill line (4+ cameras, real-time retraining) | $< 10\text{ms}$ |

---

## 2. Docker & Containerized Deployment

FactoryEye ships with multi-stage production Dockerfiles designed for minimal footprint and high security.

### 2.1 Starting Services with Docker Compose

```bash
# Clone and enter directory
git clone https://github.com/yourusername/FactoryEye-Real-Time-AI-Defect-Detection-System.git
cd FactoryEye-Real-Time-AI-Defect-Detection-System

# Copy and configure environment variables
cp .env.example .env

# Build and start containers in detached mode
docker compose -f docker/docker-compose.yml up --build -d
```

### 2.2 Verifying Service Health

```bash
# Check running containers
docker compose -f docker/docker-compose.yml ps

# Inspect API logs
docker compose -f docker/docker-compose.yml logs -f api

# Query health probe
curl --fail http://localhost:8000/ready
```

---

## 3. Environment Configuration (`.env`)

Production environment variables with descriptions and default values:

```env
# ── Core Inference & Hardware ──────────────────────────────────────────────
MODEL_PATH=training/runs/train/weights/best.pt
BACKEND=onnxruntime           # 'onnxruntime' (recommended for CPU/Jetson) or 'pytorch'
DEVICE=cpu                     # 'cpu', 'cuda:0', or 'mps'
CONFIDENCE_THRESHOLD=0.35      # Nominal object detection threshold

# ── API Server Configuration ───────────────────────────────────────────────
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4                  # Recommended: min(4, CPU cores)

# ── MLflow Tracking & Registry ─────────────────────────────────────────────
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=defect-detection

# ── Industrial Fieldbus & Actuator Synchronizer ────────────────────────────
ENCODER_RESOLUTION_PULSES_PER_M=1000
NOMINAL_LINE_SPEED_MPM=600.0
MQTT_BROKER_HOST=localhost
MQTT_BROKER_PORT=1883
MQTT_TOPIC=factory/line1/defects

# ── Multi-Camera Rig Calibration ───────────────────────────────────────────
MULTICAM_OVERLAP_PIXELS=50
MULTICAM_OVERLAP_WIDTH_MM=50.0
MULTICAM_FEATHER_PIXELS=20

# ── Thermal Sensor Radiometric Calibration ─────────────────────────────────
THERMAL_EMISSIVITY=0.85        # Carbon steel ~0.85, Stainless ~0.40, Oxidized ~0.90
THERMAL_TARGET_TEMP_C=920.0
THERMAL_CROWN_TOLERANCE_C=35.0

# ── Alerting & Notifications ───────────────────────────────────────────────
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/WEBHOOK/URL
ALERT_COOLDOWN_SECONDS=30
```

---

## 4. Kubernetes & K3s Edge Cluster Deployment

For multi-station industrial plants deploying via Kubernetes or lightweight edge K3s:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: factoryeye-api
  namespace: factory-vision
  labels:
    app: factoryeye-api
spec:
  replicas: 2
  selector:
    matchLabels:
      app: factoryeye-api
  template:
    metadata:
      labels:
        app: factoryeye-api
    spec:
      containers:
      - name: api
        image: yourregistry.azurecr.io/factoryeye:latest
        imagePullPolicy: IfNotPresent
        ports:
        - containerPort: 8000
          name: http
        resources:
          requests:
            cpu: "2"
            memory: "4Gi"
          limits:
            cpu: "4"
            memory: "8Gi"
        envFrom:
        - configMapRef:
            name: factoryeye-config
        readinessProbe:
          httpGet:
            path: /ready
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 15
          periodSeconds: 10
        volumeMounts:
        - name: model-weights
          mountPath: /app/training/runs
          readOnly: true
      volumes:
      - name: model-weights
        persistentVolumeClaim:
          claimName: factoryeye-weights-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: factoryeye-service
  namespace: factory-vision
spec:
  type: ClusterIP
  selector:
    app: factoryeye-api
  ports:
  - port: 8000
    targetPort: 8000
```

---

## 5. Prometheus Metrics & Grafana Dashboard

FactoryEye exports standard Prometheus metrics at `GET /metrics`.

### Prometheus Scrape Configuration (`prometheus.yml`):
```yaml
scrape_configs:
  - job_name: 'factoryeye-edge'
    scrape_interval: 5s
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: /metrics
```

### Key Production Alerts:
- `FactoryEyeHighDefectRate`: Triggered when defect rate exceeds $8.0\%$ over a 5-minute rolling window.
- `FactoryEyeHighLatency`: Triggered when P95 inference latency exceeds $45\text{ms}$.
- `FactoryEyeEncoderJitterHigh`: Triggered when actuator timing jitter exceeds $2.0\text{ms}$.
- `FactoryEyeThermalCrownAnomaly`: Triggered when edge-to-center crown $\Delta T_{\text{crown}} > 35^\circ\text{C}$.
