# FactoryEye — Industrial Edge Operations & Troubleshooting Manual

This manual provides field diagnostic procedures, symptom trees, root causes, and remediation steps for operators and systems engineers running FactoryEye on industrial edge compute platforms.

---

## 1. Quick Diagnostic Checklist

| Check | Command / Procedure | Expected Value | If Failed, See Section |
|---|---|---|---|
| API Health | `curl http://localhost:8000/health` | `status: "ok"`, `model_loaded: true` | [Section 5.1](#51-api-service-unresponsive-or-model-not-loading) |
| System Hardware | `curl http://localhost:8000/system/info` | GPU/MPS recognized, $<85\%$ RAM | [Section 5.2](#52-inference-latency-spikes--real-time-deadline-misses) |
| Actuator Sync | `curl http://localhost:8000/actuators/status` | `line_speed_mpm > 0`, `jitter < 5ms` | [Section 4.1](#41-actuator-firing-jitter--positional-offset) |
| Thermal Sensor | `curl http://localhost:8000/thermal/profile` | `crown_delta_c < 35.0` | [Section 3.1](#31-thermal-radiometric-sensor-drift--nuc-clicking) |
| Multi-Camera Rig | `curl http://localhost:8000/multicam/health` | Both cameras `CONNECTED`, sync drift $<2\text{ms}$ | [Section 2.1](#21-gige-vision-packet-loss--frame-drops) |
| Audit Ledger | `curl http://localhost:8000/ledger/verify` | `tamper_free: true`, unbroken chain | [Section 6.1](#61-ledger-tamper-verification-failure) |

---

## 2. Optical Vision & Multi-Camera Array Issues

### 2.1 GigE Vision Packet Loss & Frame Drops
- **Symptom**: Intermittent missing frames, tearing artifacts, or `GVSP_PACKET_RESEND_EXCEEDED` errors in camera logs.
- **Root Cause**: Linux network stack socket receive buffer (`rmem_max`) too small for high-speed uncompressed GigE Vision frames, or MTU size mismatch.
- **Diagnostic Commands**:
  ```bash
  # Check interface packet drops
  ip -s link show eth1
  
  # Check MTU configuration
  ip link show eth1 | grep mtu
  ```
- **Remediation**:
  1. Enable Jumbo Frames ($9000\text{ bytes}$) on edge network card and switch:
     ```bash
     sudo ip link set dev eth1 mtu 9000
     ```
  2. Increase kernel socket receive buffer limits:
     ```bash
     sudo sysctl -w net.core.rmem_max=67108864
     sudo sysctl -w net.core.rmem_default=33554432
     ```
  3. Set network card ring buffer to maximum:
     ```bash
     sudo ethtool -G eth1 rx 4096
     ```

### 2.2 Image Motion Blur at High Strip Speeds ($> 600\text{ m/min}$)
- **Symptom**: Smearing of surface fissures along the longitudinal strip direction.
- **Root Cause**: Camera exposure time is too long relative to line velocity.
- **Physics Calculation**:
  $$\Delta x = v_{\text{line}} \times t_{\text{exposure}}$$
  At $v = 1500\text{ m/min} = 25\text{ mm/ms}$, an exposure time of $1.0\text{ms}$ causes $25\text{mm}$ of motion blur (unacceptable for micro-cracks).
- **Remediation**:
  - Reduce exposure time to $\le 10\mu s \dots 25\mu s$.
  - Increase strobe pulse LED intensity proportionally to maintain high dynamic range.
  - Verify that camera operates in Global Shutter mode (Rolling Shutter introduces non-linear geometric distortion).

### 2.3 Multi-Camera Overlap Stitching Misalignment
- **Symptom**: Double vision or split bounding boxes in the overlap zone between Camera Left and Camera Right.
- **Root Cause**: Mechanical gantry vibration or optical overlap parameter mismatch.
- **Remediation**:
  1. Inspect physical overlap alignment grid on deflector roll.
  2. Re-calibrate overlap width via API:
     ```bash
     curl -X POST http://localhost:8000/multicam/rig-config \
       -H "Content-Type: application/json" \
       -d '{"overlap_pixels": 50, "overlap_width_mm": 50.0, "blend_feather_px": 20}'
     ```

---

## 3. Industrial Thermal & Radiometric Sensor Issues

### 3.1 Thermal Radiometric Sensor Drift & NUC Clicking
- **Symptom**: Apparent steel strip temperature drifts by $> 20^\circ\text{C}$ over an 8-hour shift, or camera periodically pauses for $200\text{ms}$ (audible mechanical click).
- **Root Cause**: Non-Uniformity Correction (NUC) shutter calibration cycle interrupting live streaming, or steel surface oxidation changing emissivity ($\epsilon$).
- **Remediation**:
  1. Configure thermal camera to **external trigger NUC mode**, performing shutter recalibration only between coil changes (during strip standstill or tail-out).
  2. Recalibrate surface emissivity via API based on actual alloy pyrometer measurements:
     ```bash
     curl -X POST http://localhost:8000/thermal/calibrate \
       -H "Content-Type: application/json" \
       -d '{"emissivity": 0.88, "ambient_temp_c": 32.5}'
     ```
  3. Ensure air purge collar is clean and positive air pressure ($0.2\text{ bar}$) is maintained to prevent rolling vapor or scale dust accumulation on germanium lens.

---

## 4. Line Encoder & Actuator Synchronization Issues

### 4.1 Actuator Firing Jitter & Positional Offset
- **Symptom**: Paint marker spray or scrap diverter triggers $\pm 50\text{mm}$ away from physical defect location.
- **Root Cause**: Inaccurate encoder pulses-per-meter setting, pneumatic solenoid delay drift, or line velocity acceleration latency.
- **Diagnostic Procedure**:
  1. Query active actuator transit tracking telemetry:
     ```bash
     curl http://localhost:8000/actuators/status
     ```
  2. Inspect mean positional error (`displacement_error_mm`) and timing jitter (`timing_jitter_ms`).
- **Remediation**:
  1. If offset is constant across all line speeds, calibrate downstream station distance:
     ```bash
     curl -X POST http://localhost:8000/actuators/stations/MARKER_PAINT_01 \
       -H "Content-Type: application/json" \
       -d '{"downstream_distance_m": 4.52}'
     ```
  2. If offset scales linearly with strip speed, adjust pneumatic valve response lead compensation:
     ```bash
     curl -X POST http://localhost:8000/actuators/stations/MARKER_PAINT_01 \
       -H "Content-Type: application/json" \
       -d '{"valve_response_time_ms": 14.2}'
     ```

### 4.2 Encoder Pulse Loss / Quadrature Noise
- **Symptom**: Strip position counter drifts or freezes during mill motor speed ramping.
- **Root Cause**: Electrical interference from AC variable frequency drive (VFD) cables coupling into unshielded encoder lines.
- **Remediation**:
  - Use twisted-pair shielded cabling with shield grounded only at the edge controller chassis.
  - Verify line driver differential signals ($A, \bar{A}, B, \bar{B}$) using an oscilloscope.
  - Verify encoder wheel mechanical contact force to eliminate strip slippage.

---

## 5. Compute Engine & Model Runtime Issues

### 5.1 API Service Unresponsive or Model Not Loading
- **Symptom**: `curl http://localhost:8000/health` returns connection refused or HTTP 500.
- **Diagnostic Procedure**:
  ```bash
  # Check process or container logs
  docker compose -f docker/docker-compose.yml logs -n 100 api
  ```
- **Common Fixes**:
  - Missing weights file: Verify that `training/runs/train/weights/best.pt` exists or copy baseline weights:
    ```bash
    cp yolov8n.pt training/runs/train/weights/best.pt
    ```
  - Port conflict: Check if port 8000 is occupied:
    ```bash
    lsof -i :8000
    ```

### 5.2 Inference Latency Spikes & Real-Time Deadline Misses
- **Symptom**: Inference latency exceeds $35\text{ms}$ SLA, dropping frames during line operations.
- **Root Cause**: CPU core contention, unoptimized PyTorch eager mode, or GPU thermal throttling.
- **Remediation**:
  1. Switch to ONNX Runtime backend in `.env`:
     ```env
     BACKEND=onnxruntime
     ```
  2. Pin thread count to prevent OpenMP core thrashing:
     ```bash
     export OMP_NUM_THREADS=4
     ```
  3. On NVIDIA Jetson / Orin, lock compute clocks to maximum performance mode:
     ```bash
     sudo nvpmodel -m 0
     sudo jetson_clocks
     ```

---

## 6. Ledger & Database Issues

### 6.1 Ledger Tamper Verification Failure
- **Symptom**: `GET /ledger/verify` reports `tamper_free: false` or broken block hash.
- **Root Cause**: Database record manual modification, disk corruption, or inconsistent transaction write.
- **Diagnostic Procedure**:
  ```bash
  curl http://localhost:8000/ledger/verify
  ```
  The response will pinpoint the exact block index where hash mismatch occurred:
  ```json
  {
    "tamper_free": false,
    "failed_at_block": 42,
    "expected_hash": "a1b2c3...",
    "computed_hash": "d4e5f6..."
  }
  ```
- **Remediation**:
  1. Inspect change history in audit logs.
  2. Restore SQLite audit database from verified backup:
     ```bash
     cp data/backups/factoryeye_ledger_snapshot.db data/factoryeye.db
     ```
