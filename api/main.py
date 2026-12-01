import os
import io
import asyncio
import tempfile
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional, Dict

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, UploadFile, Query, Request, WebSocket, WebSocketDisconnect, HTTPException, Response, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, PlainTextResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from api.config import API_VERSION, CONFIDENCE_THRESHOLD
from api.auth import require_admin
from api.schemas import (
    PredictResponse, VideoPredictResponse, VideoFrameResult, HealthResponse, Detection,
    AuditQueryResponse, DefectStatsSummary, ActiveLearningSample, ActiveLearningReviewRequest,
    CanaryConfig, CanaryConfigUpdate, CanaryMetricsResponse, CanaryActionResponse,
    CuratedDatasetSummary, RetrainTriggerRequest, RetrainJobStatus, RetrainJobListResponse,
    RCADiagnosticsResponse, SpatialMapResponse, CreateWorkOrderRequest,
    MaintenanceWorkOrder, WorkOrderListResponse,
    LedgerBlock, LedgerStatusResponse, SealBatchRequest,
    LedgerVerifyResponse, LedgerBlockListResponse,
    CoilParameters, CoilGeometryResponse, LongitudinalDefectProfileResponse,
    ShearCutRequest, ShearCutPlanResponse, CoilQualityMapExport,
    AnomalyDetectResponse, NovelFlawListResponse, NovelFlawClassifyRequest, AnomalyStatsSummary,
    CameraRigConfig, CameraRigConfigUpdate, FusedDefect, MultiCamInspectResponse, MultiCamStatusResponse,
    ThermalCalibrationConfig, ThermalCalibrationUpdate, ThermalCorrelatedDefect, ThermalProfileResponse, ThermalInspectResponse, ThermalStatusResponse,
    ActuatorStationConfig, ActuatorStationUpdate, TrackedFlawItem, ActuatorTriggerEvent, EncoderTickRequest, RegisterFlawRequest, ActuatorSyncStatusResponse, ActuatorSimulationRequest, ActuatorSimulationResponse
)
from api.inference import engine, ModelUnavailableError
from api.canary import canary_router
from api.retrain import RetrainingBusyError, retraining_orchestrator
from api.rca import rca_engine
from api.ledger import BatchNotFoundError, LedgerIntegrityError, ledger_engine
from api.digital_twin import digital_twin_engine
from api.anomaly_detector import anomaly_detector
from api.multicam import multicam_engine
from api.thermal_fusion import thermal_engine
from api.actuator_sync import actuator_sync_engine
from api.alerts import alert_manager
from api.metrics import metrics_collector
from api.drift import drift_monitor
from api.mqtt_publisher import mqtt_publisher
from api.database import audit_db
from api.explainability import explainability_engine
from api.severity import severity_engine
from api.certificate import certificate_generator
from api.rtsp_stream import RTSPCameraWorker, active_rtsp_workers

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("factoryeye.api")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 FactoryEye Defect Detection API initializing...")
    if not engine.model_loaded:
        await asyncio.to_thread(engine.load_model)
    logger.info("Inspection readiness on startup: %s", engine.model_loaded)
    yield
    for worker in list(active_rtsp_workers.values()):
        worker.stop()
    logger.info("🛑 FactoryEye API shutting down...")

app = FastAPI(
    title="FactoryEye — Real-Time AI Defect Detection API",
    description="Enterprise REST, WebSocket & RTSP Computer Vision platform with Prometheus telemetry, explainability heatmaps, defect severity grading & QA audit logging.",
    version=API_VERSION,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 1. Health Probe ─────────────────────────────────────────────────────────
def model_health(status: str) -> HealthResponse:
    champion = canary_router.get_champion()
    return HealthResponse(
        status=status,
        model_loaded=champion.model_loaded,
        model_path=str(champion.model_path),
        version=API_VERSION,
        device=f"{champion.device} ({champion.backend_type})",
        model_sha256=champion.model_sha256,
    )

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    return model_health("ok")

@app.get("/ready", response_model=HealthResponse, responses={503: {"model": HealthResponse}}, tags=["Health"])
async def readiness_check(response: Response):
    health = model_health("ready")
    if not health.model_loaded:
        health.status = "unavailable"
        response.status_code = 503
    return health

@app.exception_handler(ModelUnavailableError)
async def handle_model_unavailable(_request: Request, exc: ModelUnavailableError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})

# ── 2. Prometheus Metrics & Hardware Telemetry ──────────────────────────────
@app.get("/metrics", response_class=PlainTextResponse, tags=["Observability"])
async def prometheus_metrics():
    return Response(
        content=metrics_collector.generate_prometheus_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8"
    )

@app.get("/system/info", tags=["Observability"])
async def get_system_hardware_info():
    """Returns runtime edge hardware metrics (CPU cores, RAM usage, MPS/CUDA acceleration)."""
    import platform
    import psutil
    import torch

    mem = psutil.virtual_memory()
    champion = canary_router.get_champion()
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_used_gb": round(mem.used / (1024**3), 2),
        "ram_percent": mem.percent,
        "cuda_available": torch.cuda.is_available() if hasattr(torch, "cuda") else False,
        "mps_available": getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available(),
        "inference_device": str(champion.device),
        "backend_type": champion.backend_type,
        "model_loaded": champion.model_loaded,
        "model_path": str(champion.model_path)
    }

# ── 3. Data Drift & MLOps Stats ─────────────────────────────────────────────
@app.get("/drift/stats", tags=["MLOps"])
async def drift_statistics():
    return drift_monitor.get_stats()

@app.get("/active-learning/queue", response_model=List[ActiveLearningSample], tags=["MLOps"])
async def get_active_learning_queue(limit: int = Query(50, ge=1, le=200)):
    """Lists ambiguous defect candidate samples awaiting human verification."""
    return drift_monitor.get_queued_samples(limit=limit)

@app.get("/active-learning/sample/{filename}", tags=["MLOps"])
async def get_active_learning_sample_image(filename: str):
    """Serves the raw image of an active learning sample for human inspection."""
    contents = await asyncio.to_thread(drift_monitor.read_queued_sample, filename)
    if contents is None:
        raise HTTPException(status_code=404, detail="Sample image not found in active learning queue.")
    media_type = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
    return Response(content=contents, media_type=media_type)

@app.post("/active-learning/review", dependencies=[Depends(require_admin)], tags=["MLOps"])
async def review_active_learning_sample(req: ActiveLearningReviewRequest):
    """Submits human verification action ('approve', 'relabel', 'discard') for continuous retraining."""
    result = drift_monitor.review_sample(req.filename, req.action, req.verified_class, req.verified_bbox)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("message"))
    return result

# ── 3b. A/B Canary Model Governance & Traffic Splitting ──────────────────────
@app.get("/canary/config", response_model=CanaryConfig, tags=["Canary & Governance"])
async def get_canary_configuration():
    """Returns current A/B canary routing state, model variants, and traffic split percentage."""
    return canary_router.get_config()

@app.post("/canary/config", response_model=CanaryConfig, dependencies=[Depends(require_admin)], tags=["Canary & Governance"])
async def update_canary_configuration(update: CanaryConfigUpdate):
    """Dynamically updates canary percentage, toggles canary routing, or loads a new candidate model."""
    try:
        return await asyncio.to_thread(canary_router.update_config, **update.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/canary/metrics", response_model=CanaryMetricsResponse, tags=["Canary & Governance"])
async def get_canary_comparative_metrics():
    """Returns side-by-side comparative SLA analytics (latency, throughput, defect rate) between Champion and Canary."""
    return canary_router.get_comparative_metrics()

@app.post("/canary/promote", response_model=CanaryActionResponse, dependencies=[Depends(require_admin)], tags=["Canary & Governance"])
async def promote_canary_challenger():
    """Promotes the challenger model to primary Champion with zero downtime. Resets canary traffic to 0%."""
    result = canary_router.promote_challenger()
    if result["status"] == "error":
        raise HTTPException(status_code=400, detail=result["message"])
    return CanaryActionResponse(
        status=result["status"],
        message=result["message"],
        config=result["config"]
    )

@app.post("/canary/rollback", response_model=CanaryActionResponse, dependencies=[Depends(require_admin)], tags=["Canary & Governance"])
async def rollback_canary_traffic():
    """Emergency kill-switch: Immediately redirects 100% of factory traffic to primary Champion."""
    result = canary_router.rollback()
    return CanaryActionResponse(
        status=result["status"],
        message=result["message"],
        config=result["config"]
    )

# ── 3c. Continuous Retraining & Lifecycle Pipeline ──────────────────────────
@app.get("/retrain/curated-summary", response_model=CuratedDatasetSummary, tags=["Continuous Retraining"])
async def get_curated_dataset_summary():
    """Returns summary and class breakdown of verified active learning defect samples ready for retraining."""
    return retraining_orchestrator.get_curated_summary()

@app.post("/retrain/trigger", response_model=RetrainJobStatus, dependencies=[Depends(require_admin)], tags=["Continuous Retraining"])
async def trigger_retraining(req: RetrainTriggerRequest):
    """Triggers an asynchronous background fine-tuning pipeline on the augmented curated dataset."""
    try:
        job_id = retraining_orchestrator.trigger_retraining_job(**req.model_dump())
    except RetrainingBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    status = retraining_orchestrator.get_job_status(job_id)
    return status

@app.get("/retrain/status/{job_id}", response_model=RetrainJobStatus, tags=["Continuous Retraining"])
async def get_retraining_job_status(job_id: str):
    """Polls real-time progress, logs, metrics, and canary deployment status of a retraining job."""
    status = retraining_orchestrator.get_job_status(job_id)
    if not status:
        raise HTTPException(status_code=404, detail=f"Retraining job {job_id} not found.")
    return status

@app.get("/retrain/jobs", response_model=RetrainJobListResponse, tags=["Continuous Retraining"])
async def list_retraining_jobs():
    """Lists history of all background model fine-tuning runs and their SLA gate outcomes."""
    jobs = retraining_orchestrator.list_jobs()
    return RetrainJobListResponse(total_jobs=len(jobs), jobs=jobs)

# ── 3d. Root Cause Analysis & Maintenance Dispatch ─────────────────────────
@app.get("/rca/diagnostics", response_model=RCADiagnosticsResponse, tags=["Root Cause Analysis & Maintenance"])
async def get_rca_diagnostics(limit: int = Query(100, ge=1, le=500, description="Number of recent defects to analyze")):
    """
    Computes cross-strip transverse lane distribution, rolling pitch recurrence (roll eccentricity),
    and attributes machine subsystem root cause faults.
    """
    return rca_engine.run_diagnostics(limit=limit)

@app.get("/rca/spatial-map", response_model=SpatialMapResponse, tags=["Root Cause Analysis & Maintenance"])
async def get_spatial_flaw_map(limit: int = Query(100, ge=1, le=500, description="Number of recent defects to map")):
    """Returns 2D transverse and longitudinal normalized defect coordinates for strip scatter visualization."""
    return rca_engine.get_spatial_map(limit=limit)

@app.post("/rca/work-orders", response_model=MaintenanceWorkOrder, tags=["Root Cause Analysis & Maintenance"])
async def create_maintenance_work_order(req: CreateWorkOrderRequest):
    """Dispatches and persists a new predictive corrective maintenance work order."""
    return rca_engine.create_work_order(req)

@app.get("/rca/work-orders", response_model=WorkOrderListResponse, tags=["Root Cause Analysis & Maintenance"])
async def list_maintenance_work_orders():
    """Lists all active and historical maintenance work orders."""
    orders = rca_engine.list_work_orders()
    return WorkOrderListResponse(total_orders=len(orders), orders=orders)

# ── 3e. Cryptographic Quality Audit Ledger & Compliance ───────────────
@app.get("/ledger/status", response_model=LedgerStatusResponse, tags=["Cryptographic Quality Ledger"])
async def get_ledger_status():
    """Returns current blockchain ledger block height, genesis hash, and chain status."""
    return await asyncio.to_thread(ledger_engine.get_status)

@app.get("/ledger/verify", response_model=LedgerVerifyResponse, tags=["Cryptographic Quality Ledger"])
async def verify_ledger_integrity():
    """
    Performs end-to-end cryptographic audit verifying all blocks, Merkle roots,
    and HMAC digital signatures against raw database inspection records.
    """
    return await asyncio.to_thread(ledger_engine.verify_chain)

@app.post("/ledger/seal", response_model=LedgerBlock, dependencies=[Depends(require_admin)], tags=["Cryptographic Quality Ledger"])
async def seal_batch_into_ledger(req: SealBatchRequest):
    """Cryptographically seals an inspection batch and its defect records into an immutable block."""
    try:
        return await asyncio.to_thread(ledger_engine.seal_batch, req)
    except BatchNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except LedgerIntegrityError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

@app.get("/ledger/blocks", response_model=LedgerBlockListResponse, tags=["Cryptographic Quality Ledger"])
async def list_ledger_blocks():
    """Lists all cryptographically sealed blocks in the immutable chain."""
    blocks = await asyncio.to_thread(ledger_engine.list_blocks)
    return LedgerBlockListResponse(total_blocks=len(blocks), blocks=blocks)

# ── 3f. Coil Digital Twin 3D/2.5D Surface Topology & Shear-Cut ───────
@app.get("/digital-twin/coil-geometry", response_model=CoilGeometryResponse, tags=["Coil Digital Twin"])
async def get_coil_geometry(
    strip_length_m: float = Query(1200.0, gt=0),
    strip_width_mm: float = Query(1250.0, gt=0),
    strip_thickness_mm: float = Query(1.2, gt=0),
    inner_diameter_mm: float = Query(508.0, gt=0),
    line_speed_mpm: float = Query(120.0, gt=0),
    steel_density_kg_m3: float = Query(7850.0, gt=0)
):
    """Computes analytical coiler physics: outer diameter expansion, weight, and wrap layer count."""
    params = CoilParameters(
        strip_length_m=strip_length_m,
        strip_width_mm=strip_width_mm,
        strip_thickness_mm=strip_thickness_mm,
        inner_diameter_mm=inner_diameter_mm,
        line_speed_mpm=line_speed_mpm,
        steel_density_kg_m3=steel_density_kg_m3
    )
    return digital_twin_engine.compute_coil_geometry(params)

@app.get("/digital-twin/defect-profile", response_model=LongitudinalDefectProfileResponse, tags=["Coil Digital Twin"])
async def get_longitudinal_defect_profile(
    batch_id: str = Query("BATCH-2026-COIL-A", description="Inspection batch identifier"),
    strip_length_m: float = Query(1200.0, gt=0),
    strip_width_mm: float = Query(1250.0, gt=0),
    strip_thickness_mm: float = Query(1.2, gt=0),
    inner_diameter_mm: float = Query(508.0, gt=0)
):
    """Produces longitudinal flaw density profile and 10m segment quality classification."""
    params = CoilParameters(
        strip_length_m=strip_length_m,
        strip_width_mm=strip_width_mm,
        strip_thickness_mm=strip_thickness_mm,
        inner_diameter_mm=inner_diameter_mm
    )
    return digital_twin_engine.get_longitudinal_profile(batch_id, params)

@app.post("/digital-twin/shear-cut-plan", response_model=ShearCutPlanResponse, tags=["Coil Digital Twin"])
async def optimize_shear_cut_plan(req: ShearCutRequest):
    """Optimizes flying shear cut points to maximize continuous prime yield and excise defect clusters."""
    return digital_twin_engine.compute_shear_cut_plan(req)

@app.get("/digital-twin/export-cqm", response_model=CoilQualityMapExport, tags=["Coil Digital Twin"])
async def export_coil_quality_map(
    batch_id: str = Query("BATCH-2026-COIL-A", description="Inspection batch identifier")
):
    """Exports standardized Coil Quality Map (CQM) JSON for MES, ERP, and flying shear CNC controllers."""
    return digital_twin_engine.export_coil_quality_map(batch_id)

# ── 3g. Zero-Shot Edge Anomaly & Novel Flaw Discovery ────────────────
@app.post("/anomaly/detect", response_model=AnomalyDetectResponse, tags=["Zero-Shot Anomaly Detection"])
async def detect_surface_anomaly(
    file: UploadFile = File(..., description="Surface image to inspect for novel anomalies"),
    threshold: Optional[float] = Query(0.45, ge=0.0, le=1.0, description="Sensitivity threshold for anomaly classification"),
    quarantine: bool = Query(False, description="Whether to quarantine frame if anomaly score exceeds threshold"),
    station_id: str = Query("STATION_01", description="Originating line or station ID")
):
    """
    Performs spatial-frequency dual-domain zero-shot anomaly detection to identify
    out-of-distribution defects beyond known supervised YOLO classes.
    """
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Invalid image file format.")
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    return anomaly_detector.analyze_frame(
        img_bgr=img_bgr,
        threshold=threshold,
        quarantine_if_anomalous=quarantine,
        station_id=station_id
    )

@app.get("/anomaly/stats", response_model=AnomalyStatsSummary, tags=["Zero-Shot Anomaly Detection"])
async def get_anomaly_stats():
    """Returns rolling statistics on surface anomaly frequency, texture stability, and quarantined candidates."""
    return anomaly_detector.get_stats()

@app.get("/anomaly/novel-flaws", response_model=NovelFlawListResponse, tags=["Zero-Shot Anomaly Detection"])
async def list_quarantined_novel_flaws():
    """Lists quarantined out-of-distribution candidate flaws awaiting expert metallurgical classification."""
    return anomaly_detector.list_novel_flaws()

@app.get("/anomaly/novel-flaws/{filename}/crop", tags=["Zero-Shot Anomaly Detection"])
async def get_quarantined_novel_crop(filename: str):
    """Serves the JPEG image for a quarantined novel flaw candidate."""
    target_path = anomaly_detector.quarantine_dir / filename
    if not target_path.exists():
        raise HTTPException(status_code=404, detail="Novel flaw candidate image not found.")
    return FileResponse(str(target_path), media_type="image/jpeg")

@app.post("/anomaly/classify-novel", dependencies=[Depends(require_admin)], tags=["Zero-Shot Anomaly Detection"])
async def classify_and_promote_novel_flaw(req: NovelFlawClassifyRequest):
    """
    Promotes a quarantined novel defect into the curated dataset for automated continuous retraining,
    or discards it from quarantine.
    """
    result = anomaly_detector.classify_and_promote(req)
    if result.get("status") == "error":
        raise HTTPException(status_code=400, detail=result.get("message", "Classification failed."))
    return result

# ── 3h. Multi-Camera Synchronized Array & Panoramic Stitching ────────────────
@app.post("/multicam/inspect", response_model=MultiCamInspectResponse, tags=["Multi-Camera Array"])
async def inspect_multicam_array(
    file_left: UploadFile = File(..., description="Left camera view (e.g. CAM_TOP_LEFT)"),
    file_right: UploadFile = File(..., description="Right camera view (e.g. CAM_TOP_RIGHT)"),
    file_bottom_left: Optional[UploadFile] = File(None, description="Optional Bottom-Left camera view"),
    file_bottom_right: Optional[UploadFile] = File(None, description="Optional Bottom-Right camera view"),
    conf: float = Query(0.35, ge=0.0, le=1.0, description="Confidence threshold for defect detection"),
    render_annotated: bool = Query(True, description="Render Base64 annotated panoramic visualization")
):
    """
    Synchronously ingests adjacent multi-camera array views, stitches a seamless
    panoramic strip image with linear alpha-ramp feathering, and executes cross-camera
    Seam-NMS to merge boundary-straddling defect halves into unified global detections.
    """
    def decode_upload(file_bytes: bytes) -> np.ndarray:
        arr = np.frombuffer(file_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode one of the uploaded images.")
        return img

    left_bytes = await file_left.read()
    right_bytes = await file_right.read()
    if not left_bytes or not right_bytes:
        raise HTTPException(status_code=400, detail="Empty image file uploaded for left or right camera.")

    img_l = decode_upload(left_bytes)
    img_r = decode_upload(right_bytes)

    img_bl = None
    img_br = None
    if file_bottom_left is not None and file_bottom_right is not None:
        bl_bytes = await file_bottom_left.read()
        br_bytes = await file_bottom_right.read()
        if bl_bytes and br_bytes:
            img_bl = decode_upload(bl_bytes)
            img_br = decode_upload(br_bytes)

    return await asyncio.to_thread(
        multicam_engine.inspect_array,
        img_left=img_l,
        img_right=img_r,
        img_bottom_left=img_bl,
        img_bottom_right=img_br,
        conf_threshold=conf,
        render_annotated=render_annotated,
        inference_engine=canary_router.get_champion(),
    )

@app.get("/multicam/rig-config", response_model=CameraRigConfig, tags=["Multi-Camera Array"])
async def get_multicam_rig_config():
    """Retrieves current camera rig calibration, optical overlap geometry, and channel topology."""
    return multicam_engine.get_config()

@app.post("/multicam/rig-config", response_model=CameraRigConfig, dependencies=[Depends(require_admin)], tags=["Multi-Camera Array"])
async def update_multicam_rig_config(update: CameraRigConfigUpdate):
    """Updates camera rig calibration parameters (overlap pixels, strip width, vertical offset, feathering)."""
    return multicam_engine.update_config(update)

@app.get("/multicam/status", response_model=MultiCamStatusResponse, tags=["Multi-Camera Array"])
async def get_multicam_status():
    """Returns real-time multi-camera array synchronization telemetry, optical alignment stability, and throughput."""
    return multicam_engine.get_status()

# ── 3i. Industrial Thermal & Radiometric IR Multimodal Fusion ───────────────
@app.post("/thermal/inspect", response_model=ThermalInspectResponse, tags=["Thermal IR Fusion"])
async def inspect_thermal_multimodal(
    file_optical: Optional[UploadFile] = File(None, description="Surface optical RGB image"),
    file: Optional[UploadFile] = File(None, description="Surface optical RGB image alias"),
    file_thermal: Optional[UploadFile] = File(None, description="Optional raw radiometric thermal image/data"),
    conf: float = Query(0.35, ge=0.0, le=1.0, description="Optical confidence threshold"),
    render_annotated: bool = Query(True, description="Render Base64 Ironbow heatmap with isotherms")
):
    """
    Performs synchronized optical RGB and radiometric LWIR thermal inspection to correlate
    optical defects with subsurface thermal gradients, verifying hot tears and quench fissures.
    """
    target_upload = file_optical or file
    if target_upload is None:
        raise HTTPException(status_code=400, detail="Missing optical image file ('file_optical' or 'file').")

    opt_bytes = await target_upload.read()
    if not opt_bytes:
        raise HTTPException(status_code=400, detail="Empty optical image file uploaded.")
    
    arr_opt = np.frombuffer(opt_bytes, np.uint8)
    img_bgr = cv2.imdecode(arr_opt, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode optical image.")

    thermal_mat = None
    if file_thermal is not None:
        th_bytes = await file_thermal.read()
        if th_bytes:
            arr_th = np.frombuffer(th_bytes, np.uint8)
            img_th = cv2.imdecode(arr_th, cv2.IMREAD_UNCHANGED)
            if img_th is not None:
                if len(img_th.shape) == 3:
                    img_th = cv2.cvtColor(img_th, cv2.COLOR_BGR2GRAY)
                if img_th.dtype == np.uint8:
                    thermal_mat = 400.0 + (img_th.astype(np.float32) / 255.0) * 800.0
                else:
                    thermal_mat = img_th.astype(np.float32)

    return await asyncio.to_thread(
        thermal_engine.inspect_multimodal,
        img_bgr=img_bgr,
        thermal_matrix=thermal_mat,
        conf_threshold=conf,
        render_annotated=render_annotated,
        inference_engine=canary_router.get_champion(),
    )

@app.get("/thermal/profile", response_model=ThermalProfileResponse, tags=["Thermal IR Fusion"])
async def get_thermal_profile(
    strip_width_mm: float = Query(1250.0, description="Strip width in millimeters")
):
    """Returns transverse thermal distribution and edge-to-center crown differential."""
    sample_mat = thermal_engine.synthesize_radiometric_matrix(480, 640)
    return thermal_engine.compute_transverse_profile(sample_mat, strip_width_mm=strip_width_mm)

@app.get("/thermal/status", response_model=ThermalStatusResponse, tags=["Thermal IR Fusion"])
async def get_thermal_status():
    """Returns real-time thermal sensor calibration, emissivity factor, and inspection throughput."""
    return thermal_engine.get_status()

@app.post("/thermal/calibrate", response_model=ThermalCalibrationConfig, dependencies=[Depends(require_admin)], tags=["Thermal IR Fusion"])
async def calibrate_thermal_sensor(update: ThermalCalibrationUpdate):
    """Updates steel emissivity, nominal target temperature, and thermal gradient alarm thresholds."""
    return thermal_engine.update_config(update)

# ── 3j. High-Speed Strip Encoder Synchronizer & Deterministic Actuators ───────
@app.get("/actuators/status", response_model=ActuatorSyncStatusResponse, tags=["Actuator Synchronization"])
async def get_actuator_sync_status():
    """Returns real-time rotary encoder strip displacement, velocity, and physical actuator telemetry."""
    return actuator_sync_engine.get_status()

@app.get("/actuators/queue", response_model=List[TrackedFlawItem], tags=["Actuator Synchronization"])
async def get_in_transit_flaw_queue():
    """Returns the real-time FIFO tracking queue of flaws in flight along the downstream conveyor."""
    return actuator_sync_engine.get_queue()

@app.post("/actuators/register-flaw", response_model=TrackedFlawItem, dependencies=[Depends(require_admin)], tags=["Actuator Synchronization"])
async def register_flaw_for_actuation(flaw: RegisterFlawRequest):
    """Registers a detected defect into the deterministic tracking queue for downstream actuator firing."""
    return actuator_sync_engine.register_flaw(
        defect_class=flaw.defect_class,
        confidence=flaw.confidence,
        severity_grade=flaw.severity_grade,
        transverse_mm=flaw.transverse_mm,
        target_stations=flaw.target_stations
    )

@app.post("/actuators/encoder-tick", response_model=List[ActuatorTriggerEvent], dependencies=[Depends(require_admin)], tags=["Actuator Synchronization"])
async def advance_encoder_tick(tick: EncoderTickRequest):
    """
    Advances strip distance via encoder pulse count or delta meters, updates line velocity,
    and returns any deterministic valve-lead compensated triggers fired during this tick.
    """
    return actuator_sync_engine.advance_encoder(
        delta_pulses=tick.delta_pulses,
        delta_meters=tick.delta_meters,
        current_speed_mpm=tick.current_speed_mpm
    )

@app.get("/actuators/stations", response_model=List[ActuatorStationConfig], tags=["Actuator Synchronization"])
async def list_actuator_stations():
    """Returns all registered physical actuator stations (paint markers, scrap diverters, flying shears)."""
    return actuator_sync_engine.get_stations()

@app.post("/actuators/stations/{station_id}", response_model=ActuatorStationConfig, dependencies=[Depends(require_admin)], tags=["Actuator Synchronization"])
async def update_actuator_station(station_id: str, update: ActuatorStationUpdate):
    """Configures physical downstream offset, valve response latency compensation, or activation state."""
    try:
        return actuator_sync_engine.update_station(station_id, update)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

@app.post("/actuators/simulate-transit", response_model=ActuatorSimulationResponse, tags=["Actuator Synchronization"])
async def simulate_actuator_transit(req: ActuatorSimulationRequest):
    """
    Simulates a multi-meter continuous strip transit at high velocity with injected defect detections,
    demonstrating millisecond valve-lead compensated actuator triggers.
    """
    return await asyncio.to_thread(
        actuator_sync_engine.simulate_transit,
        transit_distance_m=req.transit_distance_m,
        nominal_speed_mpm=req.nominal_speed_mpm,
        inject_flaw_count=req.inject_flaw_count
    )

# ── 4. QA Defect Audit Log & Analytics ──────────────────────────────────────
@app.get("/audit/defects", response_model=AuditQueryResponse, tags=["Audit & QA"])
async def get_audit_defects(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    defect_class: str = Query(None, description="Filter by defect class"),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    station_id: Optional[str] = Query(None, description="Filter by inspection station ID"),
    batch_id: Optional[str] = Query(None, description="Filter by inspection batch ID"),
):
    records, total = audit_db.query_defects(limit, offset, defect_class, min_confidence, station_id, batch_id=batch_id)
    return AuditQueryResponse(
        total=total,
        limit=limit,
        offset=offset,
        records=records
    )

@app.get("/audit/defects/{defect_id}/crop", tags=["Audit & QA"])
async def get_defect_roi_crop(defect_id: int):
    """Return the stored image evidence for this defect."""
    crop = await asyncio.to_thread(audit_db.get_defect_crop, defect_id)
    if crop is None:
        raise HTTPException(status_code=404, detail="Image evidence is unavailable for this defect.")
    return Response(content=crop, media_type="image/jpeg")

@app.get("/audit/stats/summary", response_model=DefectStatsSummary, tags=["Audit & QA"])
async def get_audit_stats_summary(batch_id: Optional[str] = None, station_id: Optional[str] = None):
    return await asyncio.to_thread(audit_db.get_summary_stats, batch_id=batch_id, station_id=station_id)

@app.get("/audit/stations", tags=["Audit & QA"])
async def get_station_statistics():
    """Returns manufacturing line quality breakdown aggregated per inspection station."""
    return audit_db.get_station_stats()

@app.get("/audit/stats/trends", tags=["Audit & QA"])
async def get_audit_defect_trends():
    """Returns Pareto defect distribution and hourly velocity analytics for yield loss analysis."""
    return audit_db.get_defect_trends()

@app.get("/audit/export", tags=["Audit & QA"])
async def export_audit_records():
    csv_data = audit_db.export_csv()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=factoryeye_defect_audit_report.csv"}
    )

@app.get("/audit/certificate", response_class=HTMLResponse, tags=["Audit & QA"])
async def generate_quality_certificate(batch_id: str = Query("BATCH-2026-NEU-01", min_length=1, max_length=128),
                                       station_id: Optional[str] = Query(None, min_length=1, max_length=128)):
    """Generate a printable quality report using only the requested batch and station."""
    stats, seal = await asyncio.to_thread(ledger_engine.get_certificate_report, batch_id, station_id)
    html_content = certificate_generator.generate_html_certificate(stats, batch_id=batch_id, station_id=station_id, seal=seal)
    return HTMLResponse(content=html_content)

# ── 5. AI Explainability Heatmap ────────────────────────────────────────────
@app.post("/explain", response_model=PredictResponse, tags=["Explainability"])
async def explain_defect_image(
    file: UploadFile = File(..., description="Steel surface image file"),
    conf: float = Query(CONFIDENCE_THRESHOLD, ge=0.05, le=1.0)
):
    contents = await file.read()
    frame = engine.decode_image_bytes(contents)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    champion = canary_router.get_champion()
    _, detections, inference_ms = await asyncio.to_thread(champion.run_inference, frame, conf, False)

    _, heatmap_b64 = await asyncio.to_thread(
        explainability_engine.generate_saliency_heatmap, frame, detections
    )

    severity_info = severity_engine.evaluate_severity(frame.shape, detections)

    return PredictResponse(
        detections=detections,
        defect_count=len(detections),
        defect_detected=len(detections) > 0,
        severity_grade=severity_info["severity_grade"],
        severity_score=severity_info["severity_score"],
        defect_coverage_percent=severity_info["defect_coverage_percent"],
        action_recommendation=severity_info["action_recommendation"],
        inference_ms=inference_ms,
        annotated_image=heatmap_b64,
        model_sha256=champion.model_sha256,
    )

# ── 6. REST Single Image Inference ──────────────────────────────────────────
def record_inspection(frame, detections, inference_ms, source, station_id, batch_id,
                      model_variant, model_sha256):
    audit_db.log_inspection(len(detections), detections, inference_ms, source=source,
                            station_id=station_id, model_variant=model_variant, batch_id=batch_id,
                            frame=frame, model_sha256=model_sha256)
    metrics_collector.record_inference(inference_ms, detections, model_variant=model_variant)
    drift_monitor.analyze_predictions(frame, detections)

@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict_image(
    file: UploadFile = File(..., description="Steel surface image file (JPEG/PNG)"),
    conf: float = Query(CONFIDENCE_THRESHOLD, ge=0.05, le=1.0, description="Confidence threshold"),
    return_annotated: bool = Query(True, description="Include base64 annotated image"),
    station_id: str = Query("STATION_01", min_length=1, max_length=128, description="Inspection station identifier"),
    batch_id: Optional[str] = Query(None, min_length=1, max_length=128, description="Production coil or inspection batch"),
    x_factoryeye_model: Optional[str] = Header(None, alias="X-FactoryEye-Model", description="Force model variant: champion or canary")
):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a valid image (JPEG/PNG).")

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    frame = engine.decode_image_bytes(contents)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image. Corrupted file.")

    annotated, detections, inference_ms, model_variant, model_name, model_sha256 = await asyncio.to_thread(
        canary_router.route_inference, frame, conf, return_annotated, x_factoryeye_model
    )

    defect_count = len(detections)
    severity_info = severity_engine.evaluate_severity(frame.shape, detections)

    await asyncio.to_thread(record_inspection, frame, detections, inference_ms, f"Image: {file.filename}",
                            station_id, batch_id, model_variant, model_sha256)

    if defect_count > 0:
        asyncio.create_task(alert_manager.send_defect_alert(
            defect_count=defect_count,
            detections=[d.model_dump() for d in detections],
            source=f"Image: {file.filename}"
        ))
        mqtt_publisher.publish_defect_event(
            defect_count=defect_count,
            detections=[d.model_dump() for d in detections],
            source=f"REST: {file.filename}"
        )

    annotated_b64 = engine.encode_frame_to_base64(annotated) if return_annotated else None

    return PredictResponse(
        detections=detections,
        defect_count=defect_count,
        defect_detected=defect_count > 0,
        severity_grade=severity_info["severity_grade"],
        severity_score=severity_info["severity_score"],
        defect_coverage_percent=severity_info["defect_coverage_percent"],
        action_recommendation=severity_info["action_recommendation"],
        inference_ms=inference_ms,
        annotated_image=annotated_b64,
        model_variant=model_variant,
        model_name=model_name,
        model_sha256=model_sha256,
    )

# ── 7. REST Video Clip Inspection ───────────────────────────────────────────
@app.post("/predict-video", response_model=VideoPredictResponse, tags=["Inference"])
async def predict_video(
    file: UploadFile = File(..., description="Video clip (MP4, AVI, MOV)"),
    frame_stride: int = Query(5, ge=1, le=30, description="Sample every N-th frame"),
    conf: float = Query(CONFIDENCE_THRESHOLD, ge=0.05, le=1.0, description="Confidence threshold"),
    station_id: str = Query("VIDEO_LINE_01", min_length=1, max_length=128),
    batch_id: Optional[str] = Query(None, min_length=1, max_length=128),
):
    champion = canary_router.get_champion()
    if not champion.model_loaded:
        raise ModelUnavailableError("Inspection model is unavailable")
    suffix = Path(file.filename or "video.mp4").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    try:
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0
        processed_count = 0
        defect_frames_count = 0
        frame_results = []
        t0 = asyncio.get_event_loop().time()

        while True:
            ret, frame = await asyncio.to_thread(cap.read)
            if not ret:
                break

            if frame_idx % frame_stride == 0:
                _, detections, inf_ms = await asyncio.to_thread(champion.run_inference, frame, conf, False)
                processed_count += 1
                if len(detections) > 0:
                    defect_frames_count += 1

                await asyncio.to_thread(record_inspection, frame, detections, inf_ms, "Video Clip",
                                        station_id, batch_id, "champion", champion.model_sha256)

                frame_results.append(VideoFrameResult(
                    frame=frame_idx,
                    timestamp_sec=round(frame_idx / fps, 2),
                    defect_count=len(detections),
                    detections=detections
                ))

            frame_idx += 1

        if not processed_count:
            raise HTTPException(status_code=400, detail="Video contains no readable frames.")
        total_time_ms = round((asyncio.get_event_loop().time() - t0) * 1000, 2)
        defect_rate = round(defect_frames_count / processed_count, 4)

        return VideoPredictResponse(
            total_frames_processed=processed_count,
            defect_frames=defect_frames_count,
            defect_rate=defect_rate,
            inference_total_ms=total_time_ms,
            frame_results=frame_results
        )
    finally:
        cap.release()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# ── 8. Live WebSocket Camera Streaming ──────────────────────────────────────
@app.websocket("/ws/stream")
async def websocket_video_stream(websocket: WebSocket,
                                 station_id: str = Query("CAMERA_01", min_length=1, max_length=128),
                                 batch_id: Optional[str] = Query(None, min_length=1, max_length=128)):
    await websocket.accept()
    metrics_collector.stream_connected()
    logger.info("WebSocket camera client connected.")

    try:
        if not canary_router.get_champion().model_loaded:
            raise ModelUnavailableError("Inspection model is unavailable")
        while True:
            data = await websocket.receive_text()
            frame = engine.decode_base64_frame(data)

            if frame is None:
                continue

            annotated, detections, inf_ms, model_variant, model_name, model_sha256 = await asyncio.to_thread(
                canary_router.route_inference, frame, CONFIDENCE_THRESHOLD, True
            )

            metrics_collector.record_frame_streamed()
            await asyncio.to_thread(record_inspection, frame, detections, inf_ms, "Live Stream",
                                    station_id, batch_id, model_variant, model_sha256)

            if len(detections) > 0:
                mqtt_publisher.publish_defect_event(
                    defect_count=len(detections),
                    detections=[d.model_dump() for d in detections],
                    source="WebSocket Live Stream"
                )

            await websocket.send_json({
                "frame": engine.encode_frame_to_base64(annotated, quality=75),
                "detections": [d.model_dump() for d in detections],
                "defect_count": len(detections),
                "defect_detected": len(detections) > 0,
                "inference_ms": inf_ms,
                "model_variant": model_variant,
                "model_name": model_name,
                "model_sha256": model_sha256,
            })

    except WebSocketDisconnect:
        logger.info("WebSocket camera client disconnected.")
    except ModelUnavailableError as exc:
        await websocket.close(code=1013, reason=str(exc))
    except Exception:
        logger.exception("WebSocket inspection failed")
        await websocket.close(code=1011, reason="Inspection failed")
    finally:
        metrics_collector.stream_disconnected()

# ── 9. Operator Web Frontend Static Mount ───────────────────────────────────
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(FRONTEND_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
