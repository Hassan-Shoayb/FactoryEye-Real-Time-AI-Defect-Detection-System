# FactoryEye — Industrial Commissioning & Site Acceptance Testing (SAT) Manual

This manual provides the step-by-step commissioning protocol, Factory Acceptance Testing (FAT), and Site Acceptance Testing (SAT) verification procedures for installing and validating **FactoryEye** in high-speed steel, aluminum, and sheet rolling facilities.

---

## 1. Commissioning Overview & Gate Milestones

Commissioning follows a rigorous 4-stage industrial gateway procedure:

```
┌─────────────────────────┐     ┌─────────────────────────┐     ┌─────────────────────────┐     ┌─────────────────────────┐
│        Stage 1          │     │        Stage 2          │     │        Stage 3          │     │        Stage 4          │
│ Mechanical & Sensor Rig │────▶│  Electrical & Fieldbus  │────▶│ Cold & Hot Dry Runs     │────▶│ Production Acceptance   │
│ Optical / Gantry Setup  │     │  Trigger / I/O Tuning   │     │ Simulation & Calibration│     │ 72h Continuous SAT Run  │
└─────────────────────────┘     └─────────────────────────┘     └─────────────────────────┘     └─────────────────────────┘
```

---

## 2. Stage 1: Mechanical & Sensor Rig Installation

### 2.1 Gantry Rigid Mounting & Vibration Isolation
1. **Bridge Gantry**: Mount a rigid carbon-steel or structural aluminum extrusion gantry across the strip deflector roll. The deflector roll acts as the physical focal datum to ensure constant optical distance.
2. **Vibration Dampening**: Install elastomeric or pneumatic vibration isolation pads between gantry footings and mill civil flooring. Peak gantry acceleration must remain below $\le 0.05\text{g}$ RMS across line operating speeds ($0 \dots 1500\text{ m/min}$).
3. **Optical Focal Alignment**:
   - Calibrate working distance ($WD = 1200\text{mm} \pm 2\text{mm}$).
   - Set optical axis perpendicular ($\theta = 90^\circ \pm 0.2^\circ$) to the pass-line planar sheet surface.

### 2.2 Multi-Camera Seam Alignment
For 2-camera or 3-camera setups:
1. Align adjacent cameras so their Fields of View (FOV) overlap by exactly $50\text{mm} \pm 2\text{mm}$ ($50\text{px}$ nominal at $1.0\text{mm/px}$).
2. Affix an optical calibration grid (high-contrast dot target or Ronchi ruling) across the deflector roll.
3. Validate seam overlap via the rig configuration endpoint:
   ```bash
   curl -X POST http://localhost:8000/multicam/rig-config \
     -H "Content-Type: application/json" \
     -d '{"overlap_pixels": 50, "overlap_width_mm": 50.0, "blend_feather_px": 20}'
   ```

### 2.3 Rotary Quadrature Encoder Coupling
1. Direct-mount the incremental optical quadrature encoder ($1000\text{ pulses/m} = 1\text{ pulse/mm}$) to a precision-ground, non-driven tracking wheel riding on the strip underside.
2. Spring-load the tracking wheel with a downward normal force of $45\text{N} \pm 5\text{N}$ to eliminate wheel slippage during mill acceleration ($a_{\text{max}} = 2.5\text{ m/s}^2$).

---

## 3. Stage 2: Electrical, Network & Fieldbus Integration

### 3.1 Network Stack & GigE Vision Verification
1. Connect GigE cameras directly to dedicated Intel I210/I350 PCI-e NIC ports on the Edge IPC (avoid unmanaged enterprise switches).
2. Configure network parameters:
   ```bash
   # Enable Jumbo Frames (9000 bytes)
   sudo ip link set dev eth1 mtu 9000
   
   # Allocate kernel receive buffers
   sudo sysctl -w net.core.rmem_max=67108864
   sudo sysctl -w net.core.rmem_default=33554432
   ```
3. Verify frame delivery with zero dropped packets over 100,000 continuous test frames:
   ```bash
   ethtool -S eth1 | grep -E "drop|error|fifo"
   ```

### 3.2 Opto-Isolated Strobe & Actuator Wiring
1. Connect camera TTL strobe output to LED driver external trigger inputs. Strobe pulse width should match camera exposure ($\tau_{\text{strobe}} = 15\mu s$).
2. Connect edge digital outputs ($24\text{V DC}$) to downstream station solenoid drivers:
   - **Station 1 (Paint Marker)**: Output Channel 1 ($L = 4.5\text{m}$)
   - **Station 2 (UT Depth Probe)**: Output Channel 2 ($L = 9.2\text{m}$)
   - **Station 3 (Scrap Diverter)**: Output Channel 3 ($L = 14.8\text{m}$)
   - **Station 4 (Flying Shear)**: Output Channel 4 ($L = 21.5\text{m}$)
3. Test physical continuity and relay actuation with manual digital I/O overrides.

---

## 4. Stage 3: Cold & Hot Dry Runs

### 4.1 Downstream Actuator Lead-Time Calibration

Use the transit simulation to inspect planned trigger events and estimated displacement error. Measure physical valve response and timing jitter separately during site acceptance testing with approved equipment.

```bash
# Execute simulated transit test at 600 m/min (10 m/s)
curl -X POST http://localhost:8000/actuators/simulate-transit \
  -H "Content-Type: application/json" \
  -d '{"nominal_speed_mpm": 600.0, "transit_distance_m": 40.0}'
```

The response labels every event `SIMULATED`. The live status reports `null` for measured positional accuracy and timing jitter until hardware measurements are available.

Use an administrator token when updating the software station configuration.
```bash
# Tune valve lead compensation parameter
curl -X POST http://localhost:8000/actuators/stations/MARKER_PAINT_01 \
  -H "Authorization: Bearer ${FACTORYEYE_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"valve_response_time_ms": 13.5}'
```

### 4.2 Thermal Radiometric Pyrometer Calibration
1. Align FLIR LWIR camera co-axially with optical FOV.
2. Measure hot steel slab temperature using a contact thermocouple probe ($T_{\text{ref}}$).
3. Adjust software emissivity parameter until radiometric reading matches reference:
   ```bash
   curl -X POST http://localhost:8000/thermal/calibrate \
     -H "Content-Type: application/json" \
     -d '{"emissivity": 0.86, "ambient_temp_c": 28.0}'
   ```

---

## 5. Stage 4: Production Site Acceptance Protocol (SAT)

To achieve formal plant sign-off and transfer to mill production operations, the system must undergo a **72-hour continuous uninterrupted SAT trial**.

### 5.1 SAT Verification Checklist

| Test Item | Verification Method | Acceptance Criteria | Pass/Fail |
|---|---|---|---|
| **Defect Detection mAP** | 500 pre-labeled test panels | $\text{mAP}@50 \ge 90.0\%$ | [ ] |
| **P95 Edge Latency** | Prometheus `/metrics` telemetry | $\text{Latency}_{\text{P95}} \le 35.0\text{ms}$ | [ ] |
| **Pneumatic Reject Accuracy** | High-speed tracking camera | Paint dot hit within $\pm 10\text{mm}$ of flaw | [ ] |
| **Multi-Camera Stitching** | Longitudinal seam scan test | Zero double-bounding box artifacts | [ ] |
| **Zero-Shot Anomaly Engine** | Novel uncatalogued test flaw | Successfully routed to quarantine pool | [ ] |
| **Audit Ledger Non-Repudiation**| `GET /ledger/verify` | 100% unbroken SHA-256 Merkle chain | [ ] |
| **Fail-Safe E-Stop Reaction** | Emergency line halt simulation | Immediate actuator lockout within $<10\text{ms}$ | [ ] |
| **Continuous Availability** | 72-hour uninterrupted line run | $99.99\%$ uptime, 0 unhandled exceptions | [ ] |

### 5.2 Handover Sign-Off Form
Upon successful completion of all criteria, the Plant Automation Lead, Quality Assurance Director, and FactoryEye Systems Commissioning Engineer execute the formal SAT Handover Certificate.
