from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class Detection(BaseModel):
    label: str = Field(..., description="Defect class name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model prediction confidence score")
    bbox: List[int] = Field(..., min_length=4, max_length=4, description="Bounding box pixel coordinates [x1, y1, x2, y2]")

class PredictResponse(BaseModel):
    detections: List[Detection] = Field(default_factory=list, description="List of detected defects")
    defect_count: int = Field(..., ge=0, description="Total number of defects detected")
    defect_detected: bool = Field(..., description="True if one or more defects were found")
    severity_grade: str = Field(default="NONE", description="Severity category: NONE, MINOR, MAJOR, CRITICAL")
    severity_score: float = Field(default=0.0, description="Composite defect severity index (0-100)")
    defect_coverage_percent: float = Field(default=0.0, description="Surface area coverage percentage")
    action_recommendation: str = Field(default="PASS", description="Recommended shop-floor QA action (PASS, REWORK, SCRAP)")
    inference_ms: float = Field(..., ge=0.0, description="Inference latency in milliseconds")
    annotated_image: Optional[str] = Field(None, description="Base64 data URL of the annotated image with bounding boxes")
    model_variant: str = Field(default="champion", description="Variant that performed inference: champion or canary")
    model_name: Optional[str] = Field(default=None, description="Descriptive identifier of the model instance")
    model_sha256: Optional[str] = Field(default=None, description="SHA-256 of the checkpoint used for inspection")

class VideoFrameResult(BaseModel):
    frame: int = Field(..., ge=0, description="Frame index processed")
    timestamp_sec: float = Field(..., ge=0.0, description="Video timestamp in seconds")
    defect_count: int = Field(..., ge=0, description="Number of defects in this frame")
    detections: List[Detection] = Field(default_factory=list, description="Defects in this frame")

class VideoPredictResponse(BaseModel):
    total_frames_processed: int = Field(..., ge=0, description="Total sample frames processed")
    defect_frames: int = Field(..., ge=0, description="Number of frames with defects")
    defect_rate: float = Field(..., ge=0.0, le=1.0, description="Proportion of defective frames")
    inference_total_ms: float = Field(..., ge=0.0, description="Total processing time in ms")
    frame_results: List[VideoFrameResult] = Field(default_factory=list, description="Per-frame detection details")

class HealthResponse(BaseModel):
    status: str = Field(..., description="Service or inspection readiness status")
    model_loaded: bool = Field(..., description="True if YOLO weights are loaded in memory")
    model_path: str = Field(..., description="Path to active model weights")
    version: str = Field(..., description="API Version")
    device: str = Field(..., description="Inference device (cpu, cuda, mps)")
    model_sha256: Optional[str] = None

class AuditDefectItem(BaseModel):
    id: int
    inspection_id: int
    timestamp_utc: float
    datetime_iso: str
    station_id: str
    batch_id: Optional[str] = None
    defect_class: str
    confidence: float
    bbox: List[int]
    model_variant: Optional[str] = Field(default="champion", description="Model variant: champion or canary")
    model_sha256: Optional[str] = None

class AuditQueryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    records: List[AuditDefectItem]

class ClassBreakdownItem(BaseModel):
    class_: str = Field(..., alias="class")
    count: int
    avg_confidence: float

class DefectStatsSummary(BaseModel):
    total_inspections: int
    clean_inspections: int
    defective_inspections: int
    defect_rate_percent: float
    quality_yield_percent: float
    mean_inference_ms: float
    defect_class_breakdown: List[Dict[str, Any]]

class ActiveLearningSample(BaseModel):
    filename: str
    filepath: str
    confidence_estimate: float
    timestamp_utc: float

class ActiveLearningReviewRequest(BaseModel):
    filename: str
    action: str = Field(..., description="'approve', 'relabel', or 'discard'")
    verified_class: Optional[str] = Field(None, description="Human-verified defect class")
    verified_bbox: Optional[tuple[float, float, float, float]] = Field(None, description="Verified pixel box [x1, y1, x2, y2]")

class CanaryConfig(BaseModel):
    enabled: bool = Field(..., description="Whether canary traffic splitting is active")
    canary_percentage: float = Field(..., ge=0.0, le=100.0, description="Percentage of traffic routed to candidate model (0-100)")
    champion_name: str = Field(..., description="Name / tag of the champion production model")
    champion_path: str = Field(..., description="Filesystem path of the champion weights")
    canary_name: str = Field(..., description="Name / tag of the challenger candidate model")
    canary_path: Optional[str] = Field(None, description="Filesystem path of the canary weights")
    canary_loaded: bool = Field(..., description="Whether the canary candidate model is currently loaded in memory")
    canary_gate_passed: bool = False
    routing_strategy: str = Field(default="weighted_random", description="Routing mode: weighted_random or header_override")

class CanaryConfigUpdate(BaseModel):
    enabled: Optional[bool] = Field(None, description="Enable or disable canary routing")
    canary_percentage: Optional[float] = Field(None, ge=0.0, le=100.0, description="Target canary traffic percentage")
    canary_path: Optional[str] = Field(None, description="File path to candidate weights to load")
    champion_name: Optional[str] = Field(None, description="Updated name for champion")
    canary_name: Optional[str] = Field(None, description="Updated name for canary")

class CanaryModelTelemetry(BaseModel):
    model_name: str
    model_path: str
    model_variant: str
    inferences_count: int
    mean_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p95_latency_ms: float
    defective_inferences: int
    defect_detection_rate_percent: float
    total_defects_found: int

class CanaryMetricsResponse(BaseModel):
    canary_enabled: bool
    canary_percentage: float
    routing_strategy: str
    total_inferences: int
    champion: CanaryModelTelemetry
    canary: CanaryModelTelemetry

class CanaryActionResponse(BaseModel):
    status: str
    message: str
    config: CanaryConfig

class CuratedDatasetSummary(BaseModel):
    total_curated_images: int
    total_curated_labels: int
    class_distribution: Dict[str, int]
    ready_for_retraining: bool

class RetrainTriggerRequest(BaseModel):
    epochs: int = Field(default=30, ge=1, le=200, description="Number of fine-tuning epochs")
    batch_size: int = Field(default=16, ge=1, le=128, description="Training batch size")
    base_model: Optional[str] = Field(default=None, description="Server-approved base checkpoint (defaults to the configured base or champion)")
    auto_mount_canary: bool = Field(default=True, description="Automatically load candidate weights into Canary router if SLA gate passes")
    canary_split_percent: float = Field(default=20.0, ge=0.0, le=100.0, description="Initial traffic split to canary (0-100%)")
    sla_max_latency_ms: float = Field(default=30.0, gt=0.0, allow_inf_nan=False, description="P95 latency SLA budget threshold")
    dry_run: bool = Field(default=False, description="Inspect inputs without training, evaluation, or deployment")

class RetrainJobStatus(BaseModel):
    job_id: str
    status: str = Field(..., description="Job lifecycle state: PENDING, DATASET_PREP, TRAINING, GATE_EVALUATION, CANARY_MOUNT, COMPLETED, FAILED")
    progress_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    started_at: float
    completed_at: Optional[float] = None
    duration_sec: float = 0.0
    epochs_total: int
    current_epoch: int = 0
    curated_samples_used: int = 0
    map50: Optional[float] = None
    dry_run: bool = False
    candidate_p95_ms: Optional[float] = None
    candidate_map50_95: Optional[float] = None
    champion_map50_95: Optional[float] = None
    candidate_recall: Optional[float] = None
    champion_recall: Optional[float] = None
    candidate_per_class_recall: Optional[Dict[str, float]] = None
    champion_per_class_recall: Optional[Dict[str, float]] = None
    candidate_clean_frame_detection_rate: Optional[float] = None
    champion_clean_frame_detection_rate: Optional[float] = None
    gate_passed: Optional[bool] = None
    candidate_weights_path: Optional[str] = None
    canary_mounted: bool = False
    message: str = ""
    logs: List[str] = Field(default_factory=list)

class RetrainJobListResponse(BaseModel):
    total_jobs: int
    jobs: List[RetrainJobStatus]

# ── 6. Root Cause Analysis (RCA) & Maintenance Dispatch Schemas ────────────
class SpatialLaneBreakdown(BaseModel):
    left_edge_count: int = Field(default=0, description="Defects in 0-20% strip width")
    center_count: int = Field(default=0, description="Defects in 20-80% strip width")
    right_edge_count: int = Field(default=0, description="Defects in 80-100% strip width")
    left_edge_percent: float = Field(default=0.0, description="Left edge defect share %")
    center_percent: float = Field(default=0.0, description="Center defect share %")
    right_edge_percent: float = Field(default=0.0, description="Right edge defect share %")
    dominant_lane: str = Field(default="BALANCED", description="Dominant spatial lane: LEFT_EDGE, CENTER, RIGHT_EDGE, or BALANCED")

class PeriodicPitchFinding(BaseModel):
    pitch_detected: bool = Field(default=False, description="True if a repeating spatial pitch is detected")
    dominant_pitch_mm: Optional[float] = Field(default=None, description="Dominant defect repeat pitch in mm")
    recurrence_confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Confidence in periodic recurrence")
    suspect_roll_diameter_mm: Optional[float] = Field(default=None, description="Calculated work roll diameter D = Pitch / pi")
    explanation: str = Field(default="No periodic recurrence detected.", description="Textual description of periodicity findings")

class MachineFaultAttribution(BaseModel):
    fault_code: str = Field(default="NORMAL", description="Diagnosed mechanical fault code")
    suspect_subsystem: str = Field(default="NONE", description="Suspect machine subsystem or stand")
    subsystem_label: str = Field(default="Line Operating Normally", description="Human-readable subsystem label")
    fault_probability: float = Field(default=0.0, ge=0.0, le=100.0, description="Probability percentage")
    severity: str = Field(default="LOW", description="Fault severity: LOW, MEDIUM, HIGH, CRITICAL")
    root_cause_explanation: str = Field(default="", description="Detailed root cause explanation")
    corrective_action: str = Field(default="", description="Recommended maintenance task")

class RCADiagnosticsResponse(BaseModel):
    analysis_timestamp_utc: float
    total_analyzed_defects: int
    spatial_lanes: SpatialLaneBreakdown
    periodicity: PeriodicPitchFinding
    primary_fault: MachineFaultAttribution
    secondary_faults: List[MachineFaultAttribution] = Field(default_factory=list)
    equipment_status: str = Field(default="OPTIMAL", description="Overall line status: OPTIMAL, WARNING, ACTION_REQUIRED, CRITICAL")

class SpatialFlawPoint(BaseModel):
    id: int
    defect_class: str
    confidence: float
    x_norm: float = Field(..., ge=0.0, le=1.0, description="Normalized transverse position across strip width (0.0 = Left Edge, 1.0 = Right Edge)")
    y_norm: float = Field(..., ge=0.0, description="Normalized longitudinal position or relative frame/timestamp offset")
    station_id: str
    lane: str

class SpatialMapResponse(BaseModel):
    total_points: int
    strip_width_px: int = 200
    flaws: List[SpatialFlawPoint]

class CreateWorkOrderRequest(BaseModel):
    suspect_subsystem: str = Field(..., description="Target machine subsystem (e.g. WORK_ROLL_STAND_02)")
    fault_code: str = Field(default="UNSPECIFIED", description="Identified root cause fault code")
    priority: str = Field(default="HIGH", description="Priority level: LOW, MEDIUM, HIGH, CRITICAL")
    recommended_action: str = Field(..., description="Action instructions for maintenance team")
    station_id: Optional[str] = Field(default="ALL_STATIONS", description="Originating line or inspection station")
    notes: Optional[str] = Field(default="", description="Optional operator notes")

class MaintenanceWorkOrder(BaseModel):
    order_id: str
    created_at: float
    datetime_iso: str
    suspect_subsystem: str
    fault_code: str
    priority: str
    recommended_action: str
    station_id: str
    notes: str
    status: str = Field(default="OPEN", description="Work order lifecycle status: OPEN, ACKNOWLEDGED, RESOLVED")
    resolved_at: Optional[float] = None

class WorkOrderListResponse(BaseModel):
    total_orders: int
    orders: List[MaintenanceWorkOrder]

# ── 7. Cryptographic Quality Audit Ledger Schemas ───────────────────────────
class LedgerBlock(BaseModel):
    block_height: int = Field(..., ge=0, description="Sequential monotonic block index")
    block_hash: str = Field(..., description="SHA-256 hash of this block header and payload")
    previous_hash: str = Field(..., description="SHA-256 hash of the preceding block (genesis uses zeros)")
    merkle_root: str = Field(..., description="SHA-256 Merkle tree root of inspection and defect evidence sealed in this block")
    timestamp_utc: float = Field(..., description="Block creation timestamp")
    datetime_iso: str = Field(..., description="ISO 8601 UTC timestamp")
    batch_id: str = Field(..., description="Production coil or inspection batch identifier")
    station_id: Optional[str] = None
    inspection_count: int = Field(0, ge=0)
    through_inspection_id: int = Field(0, ge=0)
    record_count: int = Field(default=0, ge=0, description="Number of defect records sealed in this block")
    signature: str = Field(..., description="HMAC-SHA256 digital provenance signature")
    sealed_by: str = Field(default="FactoryEye-Immutability-Engine", description="Authority or operator that sealed block")
    notes: Optional[str] = Field(default="", description="Operator batch sealing notes")

class LedgerStatusResponse(BaseModel):
    block_height: int = Field(..., ge=0, description="Latest sealed block height")
    genesis_hash: str = Field(..., description="Hash of the genesis block")
    latest_block_hash: str = Field(..., description="Hash of the latest sealed block")
    total_sealed_records: int = Field(default=0, ge=0, description="Total defect events cryptographically sealed")
    chain_integrity: str = Field(default="VALID", description="Chain status: VALID, VERIFIED, or TAMPER_DETECTED")
    last_verified_at: Optional[float] = None

class SealBatchRequest(BaseModel):
    batch_id: str = Field(default="BATCH-2026-NEU-01", description="Production coil or inspection batch identifier")
    station_id: Optional[str] = Field(default="ALL_STATIONS", description="Originating inspection station")
    notes: Optional[str] = Field(default="Routine production batch cryptographic sealing.", description="Sealing notes")

class TamperAuditFinding(BaseModel):
    block_height: int
    batch_id: str
    expected_hash: str
    recomputed_hash: str
    status: str = Field(..., description="PASS or TAMPERED")
    details: str

class LedgerVerifyResponse(BaseModel):
    verified: bool = Field(..., description="True if 100% of blocks and Merkle roots match database records")
    total_blocks_verified: int
    chain_status: str = Field(..., description="CHAIN_IMMUTABLE_AND_VALID or TAMPER_DETECTED")
    audit_timestamp_utc: float
    message: str
    findings: List[TamperAuditFinding] = Field(default_factory=list)

class LedgerBlockListResponse(BaseModel):
    total_blocks: int
    blocks: List[LedgerBlock]

# ── 8. Coil Digital Twin & Automated Shear-Cut Schemas ───────────────────────
class CoilParameters(BaseModel):
    strip_length_m: float = Field(default=1200.0, gt=0, description="Total continuous strip length in meters")
    strip_width_mm: float = Field(default=1250.0, gt=0, description="Strip width in millimeters")
    strip_thickness_mm: float = Field(default=1.2, gt=0, description="Gauge thickness in millimeters")
    inner_diameter_mm: float = Field(default=508.0, gt=0, description="Mandrel inner diameter in millimeters (default 20 in)")
    line_speed_mpm: float = Field(default=120.0, gt=0, description="Line recoiling speed in meters per minute")
    steel_density_kg_m3: float = Field(default=7850.0, gt=0, description="Density of steel grade (default 7850 kg/m3)")

class CoilGeometryResponse(BaseModel):
    strip_length_m: float
    strip_width_mm: float
    strip_thickness_mm: float
    inner_diameter_mm: float
    outer_diameter_mm: float
    coil_volume_m3: float
    coil_weight_kg: float
    coil_weight_tonnes: float
    total_wraps: int
    coil_build_up_ratio: float = Field(..., description="Ratio of Outer Diameter to Inner Diameter")

class CoilFlawLocation(BaseModel):
    flaw_id: int
    defect_class: str
    confidence: float
    longitudinal_meter: float = Field(..., description="Longitudinal distance along unwound strip (meters)")
    transverse_mm: float = Field(..., description="Transverse position across strip width (mm)")
    wrap_index: int = Field(..., description="Wound coil layer index from mandrel (0 = innermost)")
    wrap_radius_mm: float = Field(..., description="Radial distance from coil center (mm)")
    severity_grade: str
    severity_weight: float

class CoilSegmentProfile(BaseModel):
    segment_index: int
    start_meter: float
    end_meter: float
    flaw_count: int
    severity_score: float
    dominant_defect: Optional[str] = None
    grade: str = Field(..., description="GRADE_A_PRIME, GRADE_B_COMMERCIAL, or SCRAP_REJECT")

class LongitudinalDefectProfileResponse(BaseModel):
    batch_id: str
    total_strip_length_m: float
    segment_length_m: float = 10.0
    total_segments: int
    prime_segments_count: int
    commercial_segments_count: int
    scrap_segments_count: int
    overall_coil_grade: str
    defect_density_per_100m: float
    flaws: List[CoilFlawLocation]
    segments: List[CoilSegmentProfile]

class ShearCutRequest(BaseModel):
    batch_id: Optional[str] = Field(default="BATCH-2026-COIL-A", description="Inspection batch identifier")
    min_prime_length_m: float = Field(default=200.0, ge=50.0, description="Minimum acceptable continuous prime coil length (meters)")
    max_tolerable_flaws_per_segment: int = Field(default=1, ge=0, description="Max acceptable flaws per 10m segment for Grade A")
    coil_params: Optional[CoilParameters] = None

class ShearCutSegment(BaseModel):
    section_id: str
    cut_index: int
    start_meter: float
    end_meter: float
    length_m: float
    weight_tonnes: float
    grade: str = Field(..., description="GRADE_A_PRIME, GRADE_B_COMMERCIAL, or SCRAP_REJECT")
    action: str = Field(..., description="PRIME_SHIPMENT, SECONDARY_OFFGRADE, or SCRAP_EXCISE")
    flaw_count: int

class ShearCutPlanResponse(BaseModel):
    batch_id: str
    total_strip_length_m: float
    total_cuts_required: int
    prime_yield_percent: float
    secondary_yield_percent: float
    scrap_loss_percent: float
    prime_weight_tonnes: float
    scrap_weight_tonnes: float
    cut_schedule: List[ShearCutSegment]
    execution_status: str

class CoilQualityMapExport(BaseModel):
    format_version: str = "CQM-2026-V1.0"
    generated_at_iso: str
    batch_id: str
    geometry: CoilGeometryResponse
    profile_summary: Dict[str, Any]
    shear_cut_plan: ShearCutPlanResponse

# ── 9. Zero-Shot Edge Anomaly & Novel Flaw Discovery Schemas ─────────────────
class AnomalyBoundingBox(BaseModel):
    bbox: List[int] = Field(..., description="[x1, y1, x2, y2] bounding box coordinates")
    anomaly_intensity: float = Field(..., ge=0.0, le=1.0, description="Normalized localized anomaly score")
    area_px: int = Field(..., ge=0, description="Area in pixels of anomalous region")
    suggested_tag: str = Field(default="novel_anomaly_candidate", description="Preliminary category heuristic")

class AnomalyDetectResponse(BaseModel):
    anomaly_score: float = Field(..., ge=0.0, le=1.0, description="Global surface irregularity and entropy index")
    is_anomalous: bool = Field(..., description="True if anomaly_score exceeds calibrated sensitivity threshold")
    threshold: float = Field(default=0.45, description="Operating sensitivity threshold")
    spectral_entropy: float = Field(..., description="2D FFT log-spectral energy entropy")
    gradient_variance: float = Field(..., description="Spatial gradient variation magnitude")
    anomaly_bboxes: List[AnomalyBoundingBox] = Field(default_factory=list, description="Localized bounding boxes of novel anomalies")
    annotated_heatmap: Optional[str] = Field(None, description="Base64 encoded jet colormap anomaly heatmap")
    quarantined: bool = Field(default=False, description="True if frame was sequestered to novel flaw discovery pool")
    quarantine_filename: Optional[str] = None
    inference_ms: float

class NovelFlawCandidate(BaseModel):
    candidate_id: str
    filename: str
    timestamp_utc: float
    datetime_iso: str
    station_id: str
    anomaly_score: float
    status: str = Field(default="PENDING_REVIEW", description="PENDING_REVIEW, CLASSIFIED, DISCARDED")
    thumbnail_url: str
    bbox: List[int]
    classified_as: Optional[str] = None

class NovelFlawListResponse(BaseModel):
    total_candidates: int
    pending_review_count: int
    candidates: List[NovelFlawCandidate]

class NovelFlawClassifyRequest(BaseModel):
    filename: str
    action: str = Field(..., description="'promote' or 'discard'")
    assigned_class: Optional[str] = Field(default="novel_defect", description="New taxonomy defect class name")
    notes: Optional[str] = None

class AnomalyStatsSummary(BaseModel):
    rolling_mean_anomaly_score: float
    ood_event_rate_percent: float
    total_scans_evaluated: int
    total_anomalies_flagged: int
    quarantined_pool_size: int
    texture_baseline_stability: str = Field(default="STABLE", description="STABLE, DRIFTING, or HIGH_PERTURBATION")

# ── 9. Multi-Camera Synchronized Array & Panoramic Stitching Schemas ──────────
class CameraRigChannel(BaseModel):
    camera_id: str = Field(..., description="Camera identifier, e.g. CAM_TOP_LEFT, CAM_TOP_RIGHT")
    surface: str = Field(default="TOP", description="Monitored surface: TOP or BOTTOM")
    position_index: int = Field(default=0, description="Spatial sequence index across strip width (0=leftmost)")
    fov_start_mm: float = Field(..., description="Start of optical coverage across strip width in millimeters")
    fov_end_mm: float = Field(..., description="End of optical coverage across strip width in millimeters")
    resolution_w: int = Field(default=640, description="Native horizontal pixel resolution")
    resolution_h: int = Field(default=480, description="Native vertical pixel resolution")
    is_active: bool = Field(default=True, description="Operational connectivity status")

class CameraRigConfig(BaseModel):
    rig_id: str = Field(default="RIG-STATION-01-PRIMARY", description="Camera rig identifier")
    strip_width_mm: float = Field(default=1250.0, description="Physical metal strip width in millimeters")
    overlap_width_mm: float = Field(default=50.0, description="Calibrated optical overlap width in millimeters")
    overlap_pixels: int = Field(default=50, description="Calculated pixel overlap width between adjacent cameras")
    vertical_offset_px: int = Field(default=0, description="Vertical alignment offset in pixels")
    blend_feather_px: int = Field(default=20, description="Linear alpha-ramp feathering width across seam")
    channels: List[CameraRigChannel]

class CameraRigConfigUpdate(BaseModel):
    strip_width_mm: Optional[float] = Field(None, description="Physical metal strip width in millimeters")
    overlap_width_mm: Optional[float] = Field(None, description="Calibrated optical overlap width in millimeters")
    overlap_pixels: Optional[int] = Field(None, description="Calculated pixel overlap width between adjacent cameras")
    vertical_offset_px: Optional[int] = Field(None, description="Vertical alignment offset in pixels")
    blend_feather_px: Optional[int] = Field(None, description="Linear alpha-ramp feathering width across seam")

class FusedDefect(BaseModel):
    global_id: str = Field(..., description="Unique fused defect identifier")
    defect_class: str = Field(..., description="Predicted defect class")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Fused detection confidence")
    global_bbox: List[int] = Field(..., description="[X_min, Y_min, X_max, Y_max] in panoramic pixel coordinates")
    strip_position_mm: Dict[str, float] = Field(..., description="{'transverse_mm': float, 'longitudinal_mm': float}")
    source_cameras: List[str] = Field(..., description="List of camera IDs that contributed to this defect")
    seam_fused: bool = Field(default=False, description="True if defect was split across camera seam and merged")
    severity_grade: str = Field(default="LOW", description="LOW, MEDIUM, HIGH, CRITICAL")

class MultiCamInspectResponse(BaseModel):
    total_fused_defects: int = Field(..., description="Count of unified defects across full strip width")
    seam_fusions_count: int = Field(..., description="Count of boundary-straddling flaws merged across cameras")
    panoramic_width_px: int
    panoramic_height_px: int
    defects: List[FusedDefect]
    surface_balance: Dict[str, Any] = Field(default_factory=dict, description="Top vs Bottom surface flaw counts & ratio")
    panoramic_image: Optional[str] = Field(None, description="Base64 encoded panoramic JPEG image with seam indicators")
    inference_ms: float = Field(..., description="End-to-end multi-view acquisition, stitching, and fusion latency in ms")

class MultiCamStatusResponse(BaseModel):
    rig_id: str
    active_channels_count: int
    sync_jitter_ms: float = Field(..., description="Hardware timestamp synchronization jitter across cameras")
    optical_alignment_stability: str = Field(default="NOMINAL", description="NOMINAL, CALIBRATION_REQUIRED, or DEGRADED")
    composite_fps: float
    total_panoramic_scans: int
    total_boundary_merges: int

# ── 10. Industrial Thermal & Radiometric IR Multimodal Fusion Schemas ────────
class ThermalCalibrationConfig(BaseModel):
    emissivity: float = Field(default=0.85, ge=0.1, le=1.0, description="Surface radiation emissivity factor (steel ~ 0.85)")
    target_temperature_c: float = Field(default=920.0, description="Nominal strip processing temperature in degrees Celsius")
    ambient_temperature_c: float = Field(default=28.0, description="Ambient factory air temperature in degrees Celsius")
    thermal_gradient_threshold_c_per_cm: float = Field(default=15.0, description="Gradient magnitude threshold for structural fissure verification")
    crown_tolerance_c: float = Field(default=35.0, description="Max acceptable edge-to-center temperature differential in Celsius")

class ThermalCalibrationUpdate(BaseModel):
    emissivity: Optional[float] = Field(None, ge=0.1, le=1.0, description="Surface radiation emissivity factor")
    target_temperature_c: Optional[float] = Field(None, description="Nominal strip processing temperature")
    ambient_temperature_c: Optional[float] = Field(None, description="Ambient factory air temperature")
    thermal_gradient_threshold_c_per_cm: Optional[float] = Field(None, description="Gradient magnitude threshold")
    crown_tolerance_c: Optional[float] = Field(None, description="Crown tolerance")

class ThermalCorrelatedDefect(BaseModel):
    defect_id: str = Field(..., description="Unique defect instance identifier")
    optical_class: str = Field(..., description="YOLO predicted defect classification")
    optical_confidence: float = Field(..., ge=0.0, le=1.0, description="Optical model confidence")
    bbox: List[int] = Field(..., description="[x1, y1, x2, y2] bounding box coordinates")
    mean_temp_c: float = Field(..., description="Mean localized temperature inside bounding box")
    delta_temp_c: float = Field(..., description="Localized temperature delta against surrounding baseline in Celsius")
    thermal_gradient_mag: float = Field(..., description="Local thermal gradient magnitude in C/cm")
    multimodal_attribution: str = Field(..., description="STRUCTURAL_HOT_TEAR, CHILL_CRACK, SUPERFICIAL_MARK, or INTERNAL_INCLUSION")
    is_structural_threat: bool = Field(..., description="True if verified through thermal signature as true structural fissure")
    severity_grade: str = Field(default="LOW", description="LOW, MEDIUM, HIGH, CRITICAL")

class TransverseThermalPoint(BaseModel):
    position_percent: float = Field(..., description="Normalized transverse position (0% Left Drive Side, 100% Right Work Side)")
    position_mm: float = Field(..., description="Physical transverse coordinate across strip in millimeters")
    temperature_c: float = Field(..., description="Local temperature in degrees Celsius")
    region: str = Field(..., description="LEFT_EDGE, QUARTER_DRIVE, CENTER_CROWN, QUARTER_WORK, RIGHT_EDGE")

class ThermalProfileResponse(BaseModel):
    mean_strip_temperature_c: float
    center_crown_temp_c: float
    left_edge_temp_c: float
    right_edge_temp_c: float
    delta_t_crown_c: float = Field(..., description="T_center - (T_left + T_right)/2")
    crown_status: str = Field(default="NORMAL", description="NORMAL, OVERCOOLED_EDGES, or HOT_STREAK")
    transverse_profile: List[TransverseThermalPoint]

class ThermalInspectResponse(BaseModel):
    total_defects_evaluated: int
    structural_threats_count: int
    superficial_marks_count: int
    mean_strip_temperature_c: float
    crown_differential_c: float
    defects: List[ThermalCorrelatedDefect]
    transverse_profile: ThermalProfileResponse
    ironbow_heatmap: Optional[str] = Field(None, description="Base64 encoded Ironbow thermal visualization with isotherms")
    inference_ms: float

class ThermalStatusResponse(BaseModel):
    sensor_id: str = Field(default="LWIR-FLIR-A655SC-PRIMARY")
    emissivity: float
    operational_range_c: str = Field(default="400C - 1250C")
    optical_thermal_registration: str = Field(default="ALIGNED_SUBCENTIMETER")
    total_thermal_scans: int
    total_structural_tears_flagged: int
    thermal_fps: float

# ── 11. High-Speed Strip Encoder Synchronizer & Actuator Sync Schemas ─────────
class ActuatorStationConfig(BaseModel):
    station_id: str = Field(..., description="Unique actuator identifier (e.g. MARKER_PAINT_01, REJECT_GATE_01)")
    station_name: str = Field(..., description="Human-readable station label")
    actuator_type: str = Field(..., description="PAINT_MARKER, ULTRASONIC_PROBE, REJECT_DIVERTER, or FLYING_SHEAR")
    downstream_distance_m: float = Field(..., ge=0.1, description="Physical downstream distance from inspection camera in meters")
    transverse_coverage_mm: List[float] = Field(default=[0.0, 1250.0], description="[Y_min, Y_max] transverse coverage across strip")
    valve_response_time_ms: float = Field(default=12.0, ge=0.0, description="Pneumatic solenoid / relay opening lead latency in ms")
    pulse_duration_ms: float = Field(default=40.0, ge=1.0, description="Actuator firing pulse duration in ms")
    digital_channel: int = Field(default=1, ge=1, le=32, description="PLC digital output channel pin index")
    enabled: bool = Field(default=True, description="Whether station is active")

class ActuatorStationUpdate(BaseModel):
    downstream_distance_m: Optional[float] = Field(None, ge=0.1)
    valve_response_time_ms: Optional[float] = Field(None, ge=0.0)
    pulse_duration_ms: Optional[float] = Field(None, ge=1.0)
    digital_channel: Optional[int] = Field(None, ge=1, le=32)
    enabled: Optional[bool] = None

class TrackedFlawItem(BaseModel):
    flaw_id: str = Field(..., description="Unique tracked flaw instance ID")
    defect_class: str = Field(..., description="Predicted defect classification")
    confidence: float = Field(..., ge=0.0, le=1.0)
    severity_grade: str = Field(default="MEDIUM", description="LOW, MEDIUM, HIGH, CRITICAL")
    origin_strip_meter: float = Field(..., description="Longitudinal strip position where flaw was detected (meters)")
    transverse_mm: float = Field(..., description="Cross-strip physical coordinate in mm")
    detection_timestamp_utc: float
    target_stations: List[str] = Field(default_factory=list, description="Station IDs designated to actuate for this flaw")
    actuated_stations: List[str] = Field(default_factory=list, description="Station IDs that have successfully fired")
    evaluated_stations: List[str] = Field(default_factory=list, description="Stations whose trigger time was evaluated")
    status: str = Field(default="IN_TRANSIT", description="IN_TRANSIT, EVALUATED, or EXPIRED")

class ActuatorTriggerEvent(BaseModel):
    event_id: str
    station_id: str
    actuator_type: str
    flaw_id: str
    defect_class: str
    severity_grade: str
    current_strip_meter: float
    target_strip_meter: float
    displacement_error_mm: float = Field(..., description="Estimated displacement error in mm")
    line_speed_mpm: float = Field(..., description="Line speed in meters per minute at trigger instant")
    line_speed_mps: float = Field(..., description="Line speed in meters per second at trigger instant")
    trigger_timestamp_utc: float
    valve_lead_compensated_ms: float
    pulse_duration_ms: float
    digital_output_channel: int
    execution_status: str = Field(default="NOT_DISPATCHED", description="NOT_DISPATCHED or SIMULATED")

class EncoderTickRequest(BaseModel):
    delta_pulses: Optional[int] = Field(None, ge=0, description="Count of quadrature encoder pulses since last tick")
    delta_meters: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False, description="Direct displacement advance in meters")
    current_speed_mpm: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False, description="Current line speed in meters per minute")

class RegisterFlawRequest(BaseModel):
    defect_class: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    severity_grade: str = Field(default="HIGH")
    transverse_mm: float = Field(default=625.0, ge=0.0)
    target_stations: Optional[List[str]] = None

class ActuatorSyncStatusResponse(BaseModel):
    encoder_resolution_pulses_per_m: int
    current_strip_position_m: float
    current_speed_mps: float
    current_speed_mpm: float
    active_in_transit_flaws_count: int
    total_flaws_tracked: int
    total_triggers_fired: int
    total_triggers_calculated: int = 0
    total_missed_triggers: int
    mean_positional_accuracy_mm: Optional[float] = None
    timing_jitter_ms: Optional[float] = None
    stations_count: int
    stations: List[ActuatorStationConfig]

class ActuatorSimulationRequest(BaseModel):
    transit_distance_m: float = Field(default=30.0, ge=5.0, le=200.0, description="Total strip meters to simulate advancing")
    nominal_speed_mpm: float = Field(default=600.0, ge=60.0, le=1800.0, description="Nominal line speed in meters/minute (10 m/s = 600 mpm)")
    inject_flaw_count: int = Field(default=3, ge=1, le=20, description="Count of simulated flaws to inject along transit run")

class ActuatorSimulationResponse(BaseModel):
    simulated_duration_s: float
    start_position_m: float
    end_position_m: float
    strip_distance_advanced_m: float
    flaws_injected_count: int
    actuation_events: List[ActuatorTriggerEvent]
    final_active_flaws_count: int
    mean_speed_mpm: float






