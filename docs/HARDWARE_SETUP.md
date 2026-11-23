# FactoryEye — Industrial Hardware Setup & Sensor Calibration Manual

This manual provides electrical and mechanical guidelines for integrating industrial optical sensors, thermal pyrometers, quadrature line encoders, and physical actuators with FactoryEye.

---

## 1. Vision Sensor & Optical Lighting Setup

### 1.1 Camera Selection & Resolution Sizing
For continuous strip processing lines with width $W = 1250\text{mm}$ running at speeds up to $v = 1500\text{ m/min}$ ($25\text{ m/s}$):
- **Optical Resolution Target**: $\le 0.25\text{ mm/pixel}$ across strip width.
- **Sensor Configuration**:
  - **Single Camera Setup**: Basler ace 2 GigE or FLIR Blackfly S ($4096 \times 3000\text{ px}$).
  - **Dual-Camera Synchronized Array**: 2× $2048 \times 1536\text{ px}$ cameras with $50\text{mm}$ optical overlap zone.

### 1.2 Illumination Engineering
Metal surfaces exhibit high specular reflectivity. FactoryEye relies on directional lighting to accentuate topological surface fissures:
- **Brightfield Lighting (Angle of incidence $\theta = 0^\circ \dots 15^\circ$)**: Best for detecting dark inclusions, scale patches, and rust spots.
- **Darkfield Lighting (Glancing angle $\theta = 70^\circ \dots 85^\circ$)**: Best for detecting scratches, micro-crazing cracks, and rolling roll chatter marks.
- **Light Source**: High-intensity linear LED strobe bars with liquid cooling, synchronized with camera exposure triggers via opto-isolated TTL strobe outputs.

---

## 2. Multi-Camera Array Alignment & Calibration

When deploying adjacent cameras across wide strips ($> 1000\text{mm}$):
1. Mount cameras on a rigid, vibration-isolated aluminum extrusion gantry above the strip deflector roll.
2. Space cameras such that adjacent Fields of View (FOV) overlap by $50\text{mm} \pm 5\text{mm}$.
3. Calibrate pixel overlap parameter via `POST /multicam/rig-config`:
   ```bash
   curl -X POST http://localhost:8000/multicam/rig-config \
     -H "Content-Type: application/json" \
     -d '{"overlap_pixels": 50, "overlap_width_mm": 50.0, "blend_feather_px": 20}'
   ```

---

## 3. Radiometric LWIR Thermal Sensor Alignment

For hot strip rolling ($400^\circ\text{C} \dots 1250^\circ\text{C}$):
- **Thermal Camera Model**: FLIR A655sc or A35 LWIR ($7.5 \dots 14\mu m$).
- **Co-Axial Optical Alignment**: Mount the thermal camera adjacent to the primary optical camera, angled to capture identical longitudinal strip coordinates.
- **Emissivity Calibration**: Set the emissivity preset according to steel alloy and surface oxidation state:
  - Hot carbon steel with rolling scale: $\epsilon = 0.85$
  - Heavily oxidized slab: $\epsilon = 0.90 \dots 0.92$
  - Cold-rolled bright stainless steel: $\epsilon = 0.35 \dots 0.45$
  - Calibrate via `POST /thermal/calibrate`.

---

## 4. Quadrature Rotary Line Encoder Mounting

To enable sub-millimeter deterministic actuator synchronization:
- **Encoder Specification**: Industrial incremental optical rotary quadrature encoder (e.g. Sick DFS60 or Kübler Sendix), $1024\text{ pulses/revolution}$.
- **Mechanical Coupling**: Direct-mount to non-driven deflector roll or spring-loaded measuring wheel riding on the underside of the steel strip.
- **Resolution Calculation**:
  $$\text{Resolution} = \frac{\text{Pulses per Revolution}}{\pi \times D_{\text{wheel}}} \quad \left[\frac{\text{pulses}}{\text{meter}}\right]$$
  For a measuring wheel with $\varnothing 200\text{mm}$ circumference ($628.3\text{mm}$), $1024\text{ pulses} \implies 1630\text{ pulses/meter}$.
- Connect Channel A and Channel B quadrature lines to edge compute PCI counter card or industrial PLC high-speed counter (HSC) module.

---

## 5. Downstream Actuator Installation & Wiring

```
[Camera Station 0.0m] ───> [Paint Marker 4.5m] ───> [UT Probe 9.2m] ───> [Scrap Gate 14.8m] ───> [Flying Shear 21.5m]
```

### 5.1 Actuator Physical Station Guidelines:
1. **Station 1: High-Speed Paint Spray Marker ($L = 4.5\text{m}$)**:
   - Mount high-speed pneumatic inkjet nozzle targeting the outer strip edge ($0 \dots 50\text{mm}$).
   - Set valve lead compensation: $t_{\text{lead}} \approx 12.0\text{ms}$.
2. **Station 2: Automated Ultrasonic / Eddy-Current Verification Probe ($L = 9.2\text{m}$)**:
   - Linear servo actuator lowering non-destructive probe to strip surface.
   - Set valve lead compensation: $t_{\text{lead}} \approx 8.0\text{ms}$.
3. **Station 3: Pneumatic Scrap Diverter Drop Gate ($L = 14.8\text{m}$)**:
   - High-flow solenoid air valve ($24\text{V DC}$) actuating diverter plate to drop severed scrap segments into the scrap collection pit.
   - Set valve lead compensation: $t_{\text{lead}} \approx 18.0\text{ms}$.
4. **Station 4: Automated Flying Shear Notch Cutter ($L = 21.5\text{m}$)**:
   - High-speed hydraulic / servo flying shear cutting Prime Grade-A vs Scrap sections.
   - Set valve lead compensation: $t_{\text{lead}} \approx 15.0\text{ms}$.

Configure stations dynamically at runtime via `POST /actuators/stations/{station_id}`.
