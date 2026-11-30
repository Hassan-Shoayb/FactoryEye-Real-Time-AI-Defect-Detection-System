# FactoryEye — Industrial Cybersecurity & Quality Compliance Manual

This manual specifies the enterprise cybersecurity hardening, network zoning, and metallurgical quality compliance architectures implemented in **FactoryEye**, aligned with **IEC 62443** (Security for Industrial Automation and Control Systems) and **ISO 9001:2015 / EN 10204 3.1** (Inspection Documents for Metallic Products).

---

## 1. IEC 62443 Network Zoning & Defense-in-Depth

FactoryEye isolates Operational Technology (OT) fieldbuses from enterprise networks using the **Purdue Enterprise Reference Architecture (PERA)**:

```
┌────────────────────────────────────────────────────────────────────────┐
│ Level 4: Enterprise Network (ERP, SAP, Corporate IT)                  │
│   • Read-only HTTPS inspection certificate retrieval                   │
│   • Encrypted TLS 1.3 / mTLS API authentication                        │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Firewall (DMZ Gateway)
┌───────────────────────────────────▼────────────────────────────────────┐
│ Level 3: Manufacturing Operations (MES, CMMS, Plant Historian)         │
│   • Coil Quality Map (CQM) JSON ingestion                              │
│   • CMMS automated maintenance work order dispatch                     │
│   • Prometheus telemetry scraping (/metrics)                           │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Industrial Edge Firewall
┌───────────────────────────────────▼────────────────────────────────────┐
│ Level 2: Supervisory & Edge Computing (FactoryEye Edge IPC)            │
│   • Multi-Backend Inference (PyTorch / ONNX Runtime)                   │
│   • SHA-256 Merkle Audit Ledger & 3D Digital Twin Engine               │
│   • A/B Canary Router & Anomaly Detection                              │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Isolated OT VLAN (No Internet)
┌───────────────────────────────────▼────────────────────────────────────┐
│ Level 1: Basic Control & Field Instrumentation (PLC & Actuators)       │
│   • GigE Vision optical cameras (Basler / FLIR)                        │
│   • Radiometric LWIR thermal cameras                                   │
│   • Rotary quadrature pulse line encoders                              │
│   • 24V DC opto-isolated solenoid drop gates and paint sprayers        │
└────────────────────────────────────────────────────────────────────────┘
```

### 1.1 Network Security Policies:
- **Level 1 Fieldbus Isolation**: Optical and thermal camera networks run on dedicated, non-routable physical NIC interfaces. Absolutely zero external inbound or outbound WAN routing.
- **Level 2 Edge DMZ**: FactoryEye API listens only on secured internal plant interfaces.
- **Mutual TLS (mTLS)**: Cloud/MES communication enforces TLS 1.3 with client certificates for non-repudiation.
- **Rate Limiting & DoS Protection**: Edge API limits unauthenticated requests to prevent starvation of real-time inspection endpoints.

---

## 2. Cryptographic Audit Trail & Non-Repudiation (`api/ledger.py`)

To ensure metallurgical inspection records cannot be modified, deleted, or backdated after coil production, FactoryEye embeds a **SHA-256 Merkle Hash-Chain Ledger**.

### 2.1 Cryptographic Block Construction
Each batch inspection block $B_k$ is linked to the prior block $B_{k-1}$ via cryptographic chaining:
$$H_k = \text{SHA-256}\Big(\text{BlockIndex}_k \;\|\; H_{k-1} \;\|\; \text{BatchID}_k \;\|\; \text{MerkleRoot}_k \;\|\; \text{Timestamp}_k\Big)$$

Where $\text{MerkleRoot}_k$ is the binary Merkle tree root computed across all defect bounding boxes, confidence values, classifications, and longitudinal coordinates recorded for batch $k$:

```
                    Root Hash (MR_k)
                       /        \
                     H_12       H_34
                    /    \     /    \
                   H1    H2   H3    H4
                   │     │    │     │
                  D_1   D_2  D_3   D_4
            (Defect Bounding Boxes & Confidence Scores)
```

### 2.2 Tamper Verification Protocol
Any unauthorized alteration to an existing defect record invalidates downstream Merkle roots and block hashes. The plant QA director or automated audit job verifies the chain:

```bash
curl http://localhost:8000/ledger/verify
```

**Verification Response (Tamper-Free):**
```json
{
  "tamper_free": true,
  "verified_blocks": 142,
  "last_block_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "verification_timestamp": "2026-11-30T08:26:00Z"
}
```

---

## 3. ISO 9001:2015 & EN 10204 3.1 Digital Certificates (`api/certificate.py`)

FactoryEye issues ISO-compliant digital inspection certificates for metallic strip coils:

```bash
curl "http://localhost:8000/audit/certificate?batch_id=COIL-BATCH-2026-X88"
```

### 3.1 Certificate Specifications:
- **Traceability**: Unique Certificate UUID and QR verification code pointing to the immutable ledger record.
- **Product Identification**: Steel grade, coil dimensions (gauge $t$, width $W$, length $L$, outer diameter $OD$), and heat number.
- **Quality Classification**: Grade A Prime percentage ($\ge 98.5\%$), total scrap length excised, and defect density distribution.
- **Cryptographic Seal**: HMAC-SHA256 signature generated using plant master key stored in edge TPM 2.0 / HSM.

---

## 4. Container & Operating System Hardening

When deploying FactoryEye on edge IPCs (Advantech, Siemens, Jetson):

### 4.1 Linux Host Hardening
1. **Disable Unnecessary Services**: Disable Avahi, Bluetooth, cups, and unused wireless interfaces.
2. **Read-Only Root Filesystem**: Configure container root filesystem as `read_only: true` with ephemeral `/tmp` tmpfs mounts.
3. **Non-Root Execution**: Run all application processes under non-privileged service user (`uid=10001`, `gid=10001`).
4. **Kernel Parameters**:
   ```bash
   # Restrict dmesg access
   sudo sysctl -w kernel.dmesg_restrict=1
   
   # Enable ASLR (Address Space Layout Randomization)
   sudo sysctl -w kernel.randomize_va_space=2
   ```

### 4.2 Secrets & Credential Management
- API tokens, MQTT passwords, and HMAC sealing keys must be injected via environment variables or Docker secrets.
- Never commit private keys, passwords, or `.env` files into source control repositories.
