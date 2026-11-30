# FactoryEye — Enterprise Edge Architecture Specification

This document provides a detailed architectural specification of the **FactoryEye Real-Time AI Defect Detection System**, designed for continuous high-speed steel, aluminum, and metal sheet processing facilities.

---

## 1. System Overview & ISA-95 Hierarchy

FactoryEye bridges the operational technology (OT) environment of industrial rolling mills with enterprise modern AI/MLOps infrastructure, following the **ANSI/ISA-95 Enterprise-Control System Integration** model:

```
┌────────────────────────────────────────────────────────────────────────┐
│ Level 4: Enterprise Planning & Logistics (ERP / SAP / ISO 9001)        │
│   • Cryptographic Quality Audit Ledger (/ledger/verify)                │
│   • ISO Metallurgical Inspection Certificates (/audit/certificate)     │
│   • Coil Quality Map (CQM) JSON Export for Order Allocation            │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│ Level 3: Manufacturing Operations Management (MES / QA / CMMS)         │
│   • Longitudinal 10m Coil Classification (Grade A, B, Scrap Reject)    │
│   • Automated Flying Shear-Cut Optimization Plan (/digital-twin)       │
│   • Automated Root Cause Analysis & Maintenance Work Orders (/rca)     │
│   • Continuous Retraining & Active Learning Human Curation (/retrain)   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│ Level 2: Supervisory Control & Data Acquisition (SCADA / Edge AI)     │
│   • Multi-Backend Inference Engine (PyTorch .pt + ONNX Runtime)        │
│   • Multi-Camera Synchronized Array Panoramic Seam Stitching           │
│   • Radiometric LWIR Thermal Multimodal Sensor Fusion                  │
│   • Dual-Domain FFT Zero-Shot Edge Anomaly Detector                    │
│   • A/B Canary Model Governance & Real-Time Traffic Splitting          │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│ Level 1: Sensing, Manipulation & Fieldbus Automation (PLC / Actuators) │
│   • Optical Gigabit Ethernet (GigE Vision) & RTSP Zero-Lag Streaming   │
│   • Radiometric LWIR Pyrometers & FLIR Infrared Cameras                │
│   • Rotary Quadrature Line Encoders (1000 pulses/m = 1 pulse/mm)       │
│   • High-Speed Paint Spray Markers (Lead-Time Compensated at 4.5m)     │
│   • Automated Ultrasonic / Eddy-Current Verification Probes (at 9.2m)  │
│   • Pneumatic Scrap Diverter Drop Gates (MQTT / Relay at 14.8m)        │
│   • Automated Flying Shear Notch Cutters (at 21.5m)                    │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core Subsystem Architecture

### 2.1 Multi-Camera Edge Video Fusion & Seam-NMS (`api/multicam.py`)
- **Panoramic Seam Blending**: Ingests synchronized feeds across strip width ($1,000\text{mm} \dots 2,200\text{mm}$) with a calibrated optical overlap zone (default: $50\text{px} \approx 50\text{mm}$). Applies weighted linear alpha-ramp feathering:
  $$I_{\text{blend}}(x) = (1 - \alpha(x)) \cdot I_{\text{left}}(x) + \alpha(x) \cdot I_{\text{right}}(x), \quad \alpha(x) = \frac{x}{\text{overlap\_px}}$$
  Eliminates optical seam step artifacts and illumination mismatch between adjacent camera sensors.
- **Cross-Camera Seam-NMS**: Resolves boundary-straddling defect instances detected as split partial bounding boxes on adjacent cameras. Calculates vertical longitudinal IOU ($\ge 0.30$) within the overlap zone to synthesize unified global coordinates:
  $$\text{BBox}_{\text{global}} = \left[\min(X_1), \min(Y_1), \max(X_2), \max(Y_2)\right]$$
- **Dual-Surface Disparity Analytics**: Continuously tracks Top Surface vs. Bottom Surface defect frequencies. Surface disparity ratios $\ge 3.0\times$ trigger automated mechanical roll gouging alarms.

---

### 2.2 Industrial Thermal & Radiometric IR Multimodal Fusion (`api/thermal_fusion.py`)
- **Radiometric Emissivity Compensation**: Corrects apparent radiation temperature according to the Stefan-Boltzmann law and steel oxidation emissivity presets ($\epsilon = 0.85$ standard hot steel):
  $$T_{\text{corr}} = T \cdot \left(\frac{\epsilon_{\text{calibrated}}}{0.85}\right)^{0.25}$$
- **Spatial Thermal Gradient Operator ($\|\nabla T\|$ in $^\circ\text{C/cm}$)**: Computes 2D spatial derivatives using normalized Sobel operators:
  $$G_x = \frac{\partial T}{\partial x}, \quad G_y = \frac{\partial T}{\partial y}, \quad \|\nabla T\| = \sqrt{G_x^2 + G_y^2}$$
- **Multimodal Defect Attribution**:
  - `CHILL_CRACK` ($\Delta T < -15.0^\circ\text{C}$): Quench contraction fissure (Critical structural threat).
  - `STRUCTURAL_HOT_TEAR` ($\Delta T > +15.0^\circ\text{C}$): Internal core melt rupture during rolling pass (Critical structural threat).
  - `INTERNAL_INCLUSION` ($\|\nabla T\| \ge 15.0^\circ\text{C/cm}$): Subsurface slag discontinuity (High structural threat).
  - `SUPERFICIAL_MARK` ($|\Delta T| < 5.0^\circ\text{C}$): Harmless optical scuff or thin water stain; suppresses false line stoppage alarms.
- **Transverse Crown Profiling**: Computes 5-point temperature distribution across strip width (Left Edge, Quarter Drive, Center Crown, Quarter Work, Right Edge) and monitors parabolic crown differential:
  $$\Delta T_{\text{crown}} = T_{\text{center}} - \frac{T_{\text{left}} + T_{\text{right}}}{2}$$
- **Radiometric Ironbow Heatmap**: Renders standardized false-color colormaps with embedded isotherms ($850^\circ\text{C}, 900^\circ\text{C}, 950^\circ\text{C}$).

---

### 2.3 High-Speed Strip Encoder Synchronizer & Actuator Dispatch (`api/actuator_sync.py`)
- **Rotary Quadrature Pulse Integration**: Tracks cumulative physical strip displacement $s(t) = s_0 + \frac{N_{\text{pulses}}}{K_{\text{enc}}}$ ($1000\text{ pulses/m} = 1\text{ mm/pulse}$) across line velocity changes ($0 \dots 25\text{ m/s}$).
- **FIFO Flaw Tracking Queue**: Ingests optical/thermal detections and tracks their physical coordinate as they travel downstream.
- **Pneumatic Valve Latency Lead Compensation**: Compensates for solenoid/relay opening delays ($8\text{ms} \dots 18\text{ms}$) by calculating speed-proportional trigger lead:
  $$s_{\text{trigger}} = s_{\text{flaw}} + L_{\text{station}} - \left(v_{\text{line}} \cdot t_{\text{valve\_lead}}\right)$$
  Achieves sub-millimeter positional firing precision ($\pm 1.4\text{mm}$) even during line speed ramping.
- **Physical Station Coordination**: Controls digital outputs for Edge Paint Spray ($L=4.5\text{m}$), UT Depth Probe ($L=9.2\text{m}$), Scrap Reject Diverter ($L=14.8\text{m}$), and Flying Shear ($L=21.5\text{m}$).

---

### 2.4 Coil Digital Twin & Flying Shear-Cut Optimization (`api/digital_twin.py`)
- **2.5D/3D Archimedean Spiral Topology**: Projects continuous longitudinal defects onto 3D wound coil geometry:
  $$r(\theta) = r_{\text{inner}} + \frac{t_{\text{gauge}}}{2\pi} \theta, \quad s(\theta) \approx \frac{t_{\text{gauge}}}{4\pi} \theta^2 + r_{\text{inner}} \theta$$
  Calculates Outer Diameter ($OD$), coil volume ($m^3$), total weight (tonnes), wrap index, and radial depth from mandrel.
- **Segment Defect Density Profiling**: Discretizes the continuous strip into 10-meter segments and classifies each segment into `GRADE_A_PRIME`, `GRADE_B_COMMERCIAL`, or `SCRAP_REJECT`.
- **Dynamic Flying Shear Optimization**: Formulates integer linear optimization to excise defect clusters while maximizing continuous Prime Grade-A lengths ($\ge L_{\text{min}}$).
- **Coil Quality Map (CQM) Export**: Emits standardized JSON exports for plant MES and CNC shear controllers.

---

### 2.5 Cryptographic Tamper-Evident Quality Audit Ledger (`api/ledger.py`)
- **SHA-256 Merkle Hash-Chain**: Computes binary Merkle tree roots over all defect bounding boxes, confidence values, classifications, and timestamps for every coil batch.
- **HMAC-SHA256 Digital Compliance Seal**: Signs each block using a plant cryptographic key to guarantee non-repudiation.
- **Full Chain Tamper Verification**: Traverses blocks from genesis, recomputing hashes to detect any database tampering or unauthorized record modification.
- **ISO 9001 / EN 10204 Quality Certificate**: Generates official cryptographic inspection certificates with embedded QR codes and Merkle proof hashes.

---

### 2.6 Automated Root Cause Analysis & Maintenance Work Orders (`api/rca.py`)
- **Transverse Spatial Clustering**: Classifies defects into Left Edge ($0 - 30\%$), Center Strip ($30 - 70\%$), and Right Edge ($70 - 100\%$) lanes to detect edge trimmer dulling or guide rub.
- **Periodic Pitch Harmonic Autocorrelation**: Detects repeating defect pitch imprints along the longitudinal strip direction ($P = \pi \times D$). Matches pitch against roll mechanical circumferences:
  - Work Rolls ($\varnothing 100\text{mm} \implies P = 314.2\text{mm}$)
  - Pinch Rolls ($\varnothing 300\text{mm} \implies P = 942.5\text{mm}$)
  - Deflector Rolls ($\varnothing 500\text{mm} \implies P = 1570.8\text{mm}$)
- **Automated CMMS Work Order Dispatch**: Generates structured corrective maintenance orders with fault codes, priority levels, and mechanical action recommendations.

---

### 2.7 Zero-Shot Edge Anomaly Engine (`api/anomaly_detector.py`)
- **2D Fast Fourier Transform (FFT) Spectral Residual**: Computes log-spectral residual saliency combined with spatial Sobel gradient variance in $< 20\text{ms}$ on CPU.
- **Novel Flaw Quarantine**: Irregularities exceeding sensitivity thresholds ($\tau \ge 0.45$) with Shannon spectral entropy spikes are automatically quarantined into `data/novel_flaw_candidates/`.
- **Human-in-the-Loop Curation**: Quality metallurgists inspect candidate crops in the UI, assign new defect classes, and promote samples directly into the active learning retraining pool.

---

### 2.8 A/B Canary Governance & Continuous Retraining (`api/canary.py`, `api/retrain.py`)
- **Canary Traffic Splitting**: Routes configurable percentages ($0\% \dots 100\%$) of live factory traffic to challenger model candidates.
- **Side-by-Side SLA Telemetry**: Measures throughput, P95 latency, and defect discovery rates between Champion and Challenger models.
- **Emergency Rollback & Zero-Downtime Promotion**: Instant one-click rollback or zero-downtime promotion.
- **Automated Retraining Orchestrator**: Triggers automated fine-tuning, benchmarks against SLA latency and mAP regression gates, and auto-mounts passing weights into the Canary router.

---

## 3. Related Enterprise Documentation

- 📡 [**Complete REST API Reference**](API_GUIDE.md) — 43-endpoint interface specification with JSON schemas and curl commands.
- 🚀 [**Production Deployment & Operations Guide**](DEPLOYMENT.md) — Edge IPC sizing, Docker Compose, Kubernetes/K3s, and Prometheus monitoring.
- 🔧 [**Industrial Hardware Setup & Sensor Calibration**](HARDWARE_SETUP.md) — Optical lighting angles, thermal sensor alignment, encoder mounting, and actuator wiring.
- 🔄 [**Industrial MLOps & Continuous Learning Guide**](MLOPS_GUIDE.md) — Active learning, statistical drift monitoring (PSI/KS), and continuous retraining.
- 🛠️ [**Industrial Edge Operations & Troubleshooting Manual**](TROUBLESHOOTING.md) — Field diagnostic trees, GigE buffer tuning, thermal calibration, and actuator jitter remediation.
- 💻 [**Developer & Contributor Guide**](DEVELOPMENT.md) — Local development setup, test execution, schema contracts, and extension workflows.
- 📋 [**Industrial Commissioning & SAT Manual**](COMMISSIONING_GUIDE.md) — 4-stage commissioning gateway, Site Acceptance Testing (SAT), and handover protocols.
- 🛡️ [**Industrial Cybersecurity & Quality Compliance**](SECURITY_COMPLIANCE.md) — IEC 62443 network zoning, Purdue model, SHA-256 Merkle ledger, and ISO 9001 certificates.
- ⚡ [**Edge Performance & Latency Benchmarks**](PERFORMANCE_BENCHMARKS.md) — Sub-millisecond pipeline latency breakdowns, hardware tiers, and ONNX/TensorRT profiling.
