import io
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.canary
import api.digital_twin
import api.inference
import api.main
import api.rca
import api.retrain
from api.main import app
from api.config import API_VERSION, DEFECT_CLASSES
from api.database import DefectAuditDatabase
from api.drift import DataDriftMonitor
from api.canary import CanaryRouter
from api.ledger import CryptographicLedgerEngine
from api.anomaly_detector import ZeroShotAnomalyDetector
from api.multicam import MultiCameraFusionEngine
from api.thermal_fusion import ThermalMultimodalFusionEngine
from api.actuator_sync import ActuatorSyncEngine
from api.metrics import MetricsCollector
from api.alerts import AlertManager
from api.schemas import Detection

client: TestClient
engine: api.inference.YOLOInferenceEngine
audit_db: DefectAuditDatabase
drift_monitor: DataDriftMonitor
canary_router: CanaryRouter
ledger_engine: CryptographicLedgerEngine
anomaly_detector: ZeroShotAnomalyDetector
multicam_engine: MultiCameraFusionEngine
thermal_engine: ThermalMultimodalFusionEngine


class LabeledFixtureDetector:
    names = dict(enumerate(DEFECT_CLASSES))

    def __init__(self, path, task):
        self.task = task

    def predict(self, frame, conf=0.25, **kwargs):
        mask = cv2.inRange(frame, (0, 0, 255), (0, 0, 255))
        boxes = []
        if mask.any() and conf <= 0.95:
            x, y, width, height = cv2.boundingRect(mask)
            boxes.append(SimpleNamespace(xyxy=[[x, y, x + width, y + height]],
                                         conf=[0.95], cls=[DEFECT_CLASSES.index("scratches")]))
        return [SimpleNamespace(boxes=boxes)]


@pytest.fixture(autouse=True)
def fresh_api(tmp_path, monkeypatch):
    monkeypatch.setenv("FACTORYEYE_ADMIN_TOKEN", "test-admin-token")
    monkeypatch.setattr(api.inference, "YOLO", LabeledFixtureDetector)
    checkpoint = tmp_path / "champion.pt"
    checkpoint.write_bytes(b"labeled fixture champion")
    model = api.inference.YOLOInferenceEngine(str(checkpoint))
    db = DefectAuditDatabase(tmp_path / "audit.db")
    router = CanaryRouter(champion_engine=model)
    fixtures = {
        "engine": model,
        "audit_db": db,
        "drift_monitor": DataDriftMonitor(queue_dir=tmp_path / "active_learning_queue"),
        "canary_router": router,
        "ledger_engine": CryptographicLedgerEngine(database=db, secret_key="test-ledger-key"),
        "anomaly_detector": ZeroShotAnomalyDetector(data_dir=str(tmp_path)),
        "multicam_engine": MultiCameraFusionEngine(),
        "thermal_engine": ThermalMultimodalFusionEngine(),
        "actuator_sync_engine": ActuatorSyncEngine(),
        "rca_engine": api.rca.RootCauseAnalysisEngine(),
        "digital_twin_engine": api.digital_twin.CoilDigitalTwinEngine(),
        "retraining_orchestrator": api.retrain.ContinuousRetrainingOrchestrator(
            curated_dir=tmp_path / "curated_training_set", runs_dir=tmp_path / "runs"),
        "metrics_collector": MetricsCollector(),
        "alert_manager": AlertManager(webhook_url=None),
    }
    for name, value in fixtures.items():
        monkeypatch.setattr(api.main, name, value)
        monkeypatch.setitem(globals(), name, value)
    monkeypatch.setattr(api.rca, "audit_db", db)
    monkeypatch.setattr(api.digital_twin, "audit_db", db)
    monkeypatch.setattr(api.retrain, "canary_router", router)

    with TestClient(app, headers={"Authorization": "Bearer test-admin-token"}) as test_client:
        monkeypatch.setitem(globals(), "client", test_client)
        yield

def create_synthetic_image_bytes(width: int = 300, height: int = 300) -> bytes:
    img = np.random.randint(100, 180, (height, width, 3), dtype=np.uint8)
    cv2.line(img, (20, 20), (280, 280), (50, 50, 50), 3)
    _, buffer = cv2.imencode(".jpg", img)
    return buffer.tobytes()

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "model_path" in data
    assert data["version"] == API_VERSION


def test_readiness_and_inspection_fail_closed():
    assert client.get("/ready").json()["model_sha256"] == engine.model_sha256
    engine.model_loaded = False
    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 503
    assert ready.json()["status"] == "unavailable"

    payload = ("surface.jpg", create_synthetic_image_bytes(), "image/jpeg")
    for route in ("/predict", "/explain", "/predict-video", "/thermal/inspect"):
        response = client.post(route, files={"file": payload})
        assert response.status_code == 503
        assert "defect_detected" not in response.json()
    assert client.post("/multicam/inspect", files={"file_left": payload, "file_right": payload}).status_code == 503
    with pytest.raises(WebSocketDisconnect) as disconnect:
        with client.websocket_connect("/ws/stream") as stream:
            stream.receive_json()
    assert disconnect.value.code == 1013
    assert audit_db.get_summary_stats()["total_inspections"] == 0


def test_detector_rejects_missing_mismatched_and_generic_checkpoints(tmp_path, monkeypatch):
    (tmp_path / "yolov8n.pt").write_bytes(b"fallback should be ignored")
    monkeypatch.chdir(tmp_path)
    missing = api.inference.YOLOInferenceEngine("missing.pt")
    assert not missing.model_loaded
    assert missing.model_path == "missing.pt"
    mismatched = api.inference.YOLOInferenceEngine(engine.model_path, expected_sha256="0" * 64)
    assert not mismatched.model_loaded

    monkeypatch.setattr(LabeledFixtureDetector, "names", {0: "person"})
    generic = api.inference.YOLOInferenceEngine("yolov8n.pt")
    assert not generic.model_loaded


def test_prediction_failure_never_records_a_pass(monkeypatch):
    def failed_prediction(*args, **kwargs):
        raise RuntimeError("backend failed")

    monkeypatch.setattr(engine.model, "predict", failed_prediction)
    response = client.post("/predict?batch_id=COIL-19",
                           files={"file": ("surface.jpg", create_synthetic_image_bytes(), "image/jpeg")})
    assert response.status_code == 503
    assert audit_db.get_summary_stats(batch_id="COIL-19")["total_inspections"] == 0


def test_live_stream_records_clean_frames_and_checkpoint_identity():
    frame = np.full((100, 100, 3), 120, dtype=np.uint8)
    with client.websocket_connect("/ws/stream?batch_id=COIL-18&station_id=CAM-2") as stream:
        stream.send_text(engine.encode_frame_to_base64(frame))
        result = stream.receive_json()
    assert result["defect_detected"] is False
    assert result["model_sha256"] == engine.model_sha256
    assert audit_db.get_summary_stats(batch_id="COIL-18", station_id="CAM-2")["clean_inspections"] == 1


def test_sensitive_routes_require_administrator():
    for route in ("/canary/promote", "/retrain/trigger", "/ledger/seal", "/actuators/encoder-tick"):
        response = client.post(route, json={}, headers={"Authorization": "Bearer invalid-test-token"})
        assert response.status_code == 401
    assert client.get("/canary/config").status_code == 200

def test_prometheus_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "factoryeye_images_processed_total" in text
    assert "factoryeye_inference_latency_ms" in text

def test_drift_stats_endpoint():
    response = client.get("/drift/stats")
    assert response.status_code == 200
    data = response.json()
    assert "rolling_avg_confidence" in data
    assert "drift_detected" in data

def test_audit_defects_and_summary_endpoints():
    stats_res = client.get("/audit/stats/summary")
    assert stats_res.status_code == 200
    stats = stats_res.json()
    assert "total_inspections" in stats
    assert "quality_yield_percent" in stats

    defects_res = client.get("/audit/defects?limit=10")
    assert defects_res.status_code == 200
    data = defects_res.json()
    assert "total" in data
    assert "records" in data

def test_audit_export_endpoint():
    response = client.get("/audit/export")
    assert response.status_code == 200
    assert "text/csv" in response.headers.get("content-type", "")
    assert "ID,Inspection_ID,Datetime_UTC" in response.text

def test_audit_defect_trends_endpoint():
    """Verify /audit/stats/trends returns Pareto and hourly velocity analytics."""
    response = client.get("/audit/stats/trends")
    assert response.status_code == 200
    data = response.json()
    assert "total_defects_recorded" in data
    assert "pareto_class_distribution" in data
    assert "hourly_defect_velocity" in data
    assert isinstance(data["pareto_class_distribution"], list)

def test_audit_stations_endpoint():
    """Verify /audit/stations returns station breakdown."""
    response = client.get("/audit/stations")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if len(data) > 0:
        assert "station_id" in data[0]
        assert "quality_yield_percent" in data[0]

def test_system_hardware_info_endpoint():
    """Verify /system/info returns runtime hardware and acceleration metrics."""
    response = client.get("/system/info")
    assert response.status_code == 200
    data = response.json()
    assert "cpu_count" in data
    assert "ram_total_gb" in data
    assert "inference_device" in data
    assert "backend_type" in data

def test_defect_roi_crop_endpoint():
    """A thumbnail comes from the inspected frame, while legacy evidence can be unavailable."""
    frame = np.full((240, 320, 3), (80, 175, 30), dtype=np.uint8)
    audit_db.log_inspection(
        defect_count=1,
        detections=[{"label": "scratches", "confidence": 0.88, "bbox": [50, 40, 100, 90]}],
        inference_ms=12.5,
        source="ROI Unit Test",
        station_id="TEST_STATION",
        batch_id="ROI-BATCH",
        frame=frame,
        model_sha256="a" * 64,
    )
    record = client.get("/audit/defects", params={"batch_id": "ROI-BATCH"}).json()["records"][0]
    assert record["model_sha256"] == "a" * 64

    response = client.get(f"/audit/defects/{record['id']}/crop")
    assert response.status_code == 200
    assert "image/jpeg" in response.headers.get("content-type", "")
    crop = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape == (100, 100, 3)
    np.testing.assert_allclose(crop[50, 50], frame[65, 75], atol=3)

    audit_db.log_inspection(1, [{"label": "inclusion", "confidence": 0.9, "bbox": [0, 0, 30, 30]}], 10)
    legacy = audit_db.query_defects(limit=1)[0][0]
    assert client.get(f"/audit/defects/{legacy['id']}/crop").status_code == 404

def test_quality_certificate_endpoint():
    audit_db.log_inspection(0, [], 5, batch_id="OTHER-BATCH")
    response = client.get("/audit/certificate", params={"batch_id": "UNRECORDED <batch>"})
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "FactoryEye Quality Inspection Certificate" in response.text
    assert "NO INSPECTIONS RECORDED" in response.text
    assert "No ledger seal recorded for this scope" in response.text
    assert "UNRECORDED &lt;batch&gt;" in response.text

def test_explainability_heatmap_endpoint():
    img_bytes = create_synthetic_image_bytes()
    files = {"file": ("test_surface.jpg", img_bytes, "image/jpeg")}
    response = client.post("/explain?conf=0.20", files=files)
    assert response.status_code == 200
    data = response.json()
    assert "annotated_image" in data
    assert "severity_grade" in data
    assert "action_recommendation" in data
    assert data["annotated_image"].startswith("data:image/jpeg;base64,")

def test_predict_image_success():
    img_bytes = create_synthetic_image_bytes()
    files = {"file": ("test_surface.jpg", img_bytes, "image/jpeg")}
    response = client.post("/predict?conf=0.20", files=files)
    assert response.status_code == 200
    data = response.json()
    assert "detections" in data
    assert "defect_count" in data
    assert "defect_detected" in data
    assert "severity_grade" in data
    assert "severity_score" in data
    assert "defect_coverage_percent" in data
    assert "action_recommendation" in data
    assert "inference_ms" in data

@pytest.mark.parametrize("bbox", [(25, 20, 68, 36), None])
def test_predict_labeled_fixture_persists_the_inspection(bbox):
    image = np.full((100, 100, 3), 120, dtype=np.uint8)
    if bbox:
        x1, y1, x2, y2 = bbox
        image[y1:y2, x1:x2] = (0, 0, 255)
    success, png = cv2.imencode(".png", image)
    assert success
    response = client.post("/predict?batch_id=COIL-17&station_id=QA-2&return_annotated=false",
                           files={"file": ("steel-fixture.png", png.tobytes(), "image/png")})
    assert response.status_code == 200
    result = response.json()
    assert result["model_sha256"] == engine.model_sha256
    assert result["defect_detected"] is bool(bbox)
    summary = client.get("/audit/stats/summary?batch_id=COIL-17&station_id=QA-2").json()
    assert summary["total_inspections"] == 1
    assert summary["defective_inspections"] == int(bool(bbox))
    if not bbox:
        assert result["detections"] == []
        return
    assert result["detections"] == [{"label": "scratches", "confidence": 0.95, "bbox": list(bbox)}]
    record = client.get("/audit/defects?batch_id=COIL-17&station_id=QA-2").json()["records"][0]
    assert record["model_sha256"] == engine.model_sha256
    crop = client.get(f"/audit/defects/{record['id']}/crop")
    assert crop.status_code == 200
    assert crop.headers["content-type"] == "image/jpeg"


def test_predict_rejects_non_image():
    files = {"file": ("test.txt", b"This is not an image", "text/plain")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400

def test_predict_rejects_empty_file():
    files = {"file": ("empty.jpg", b"", "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400

def test_active_learning_queue_endpoint():
    """Verify /active-learning/queue lists ambiguous defect candidates."""
    response = client.get("/active-learning/queue?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if len(data) > 0:
        sample = data[0]
        assert "filename" in sample
        assert "confidence_estimate" in sample
        assert "timestamp_utc" in sample

def test_active_learning_review_endpoint():
    """Verify /active-learning/review approves/promotes and discards samples."""
    # 1. Create temporary sample in queue
    dummy_name = "test_eval_conf_45.jpg"
    dummy_path = drift_monitor.queue_dir / dummy_name
    dummy_path.write_bytes(create_synthetic_image_bytes(100, 100))

    # 2. Verify serving raw sample image
    img_res = client.get(f"/active-learning/sample/{dummy_name}")
    assert img_res.status_code == 200
    assert len(img_res.content) > 0

    # 3. Approve sample and assert dataset promotion
    rev_res = client.post(
        "/active-learning/review",
        json={"filename": dummy_name, "action": "approve", "verified_class": "crazing"}
    )
    assert rev_res.status_code == 200
    res_data = rev_res.json()
    assert res_data["status"] == "success"
    assert res_data["action"] == "approve"
    assert res_data["verified_class"] == "crazing"

    promoted_img = drift_monitor.queue_dir.parent / "curated_training_set" / "images" / dummy_name
    promoted_lbl = drift_monitor.queue_dir.parent / "curated_training_set" / "labels" / "test_eval_conf_45.txt"
    assert promoted_img.exists()
    assert promoted_lbl.exists()

    # Clean up promoted test files
    if promoted_img.exists():
        promoted_img.unlink()
    if promoted_lbl.exists():
        promoted_lbl.unlink()

    # 4. Discard sample test
    discard_name = "test_discard_conf_45.jpg"
    discard_path = drift_monitor.queue_dir / discard_name
    discard_path.write_bytes(create_synthetic_image_bytes(100, 100))
    
    disc_res = client.post(
        "/active-learning/review",
        json={"filename": discard_name, "action": "discard"}
    )
    assert disc_res.status_code == 200
    assert disc_res.json()["status"] == "success"
    assert not discard_path.exists()

    # 5. Non-existent sample error handling
    err_res = client.post(
        "/active-learning/review",
        json={"filename": "non_existent_defect_file.jpg", "action": "approve"}
    )
    assert err_res.status_code == 400

def test_canary_config_endpoints():
    """Verify /canary/config GET and POST update behaviors."""
    # 1. GET initial config
    res = client.get("/canary/config")
    assert res.status_code == 200
    cfg = res.json()
    assert "enabled" in cfg
    assert "canary_percentage" in cfg
    assert "champion_name" in cfg
    assert "routing_strategy" in cfg

    # 2. Update config dynamically
    update_payload = {
        "enabled": False,
        "canary_percentage": 30.0,
        "champion_name": "Champion-Primary-v1",
        "canary_name": "Canary-Candidate-v2"
    }
    post_res = client.post("/canary/config", json=update_payload)
    assert post_res.status_code == 200
    new_cfg = post_res.json()
    assert new_cfg["enabled"] is False
    assert new_cfg["canary_percentage"] == 30.0
    assert new_cfg["champion_name"] == "Champion-Primary-v1"
    assert new_cfg["canary_name"] == "Canary-Candidate-v2"

    assert client.post("/canary/config", json={"enabled": True}).status_code == 400

def test_canary_routing_and_metrics():
    """Verify inference routing tagged with model_variant and /canary/metrics telemetry."""
    img_bytes = create_synthetic_image_bytes()
    files = {"file": ("test_canary.jpg", img_bytes, "image/jpeg")}

    # 1. Test deterministic routing using X-FactoryEye-Model header
    headers = {"X-FactoryEye-Model": "champion"}
    res = client.post("/predict?conf=0.20", files=files, headers=headers)
    assert res.status_code == 200
    data = res.json()
    assert data["model_variant"] == "champion"
    assert "model_name" in data

    # 2. Check /canary/metrics
    met_res = client.get("/canary/metrics")
    assert met_res.status_code == 200
    met = met_res.json()
    assert "champion" in met
    assert "canary" in met
    assert met["champion"]["inferences_count"] > 0
    assert "mean_latency_ms" in met["champion"]

    # 3. Verify Prometheus metric exposition
    prom_res = client.get("/metrics")
    assert prom_res.status_code == 200
    assert 'factoryeye_canary_inferences_total{model_variant="champion"}' in prom_res.text

def test_canary_rollback_and_promote(tmp_path):
    """Verify emergency rollback kill-switch and candidate promotion."""
    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(b"labeled fixture candidate")
    assert client.post("/canary/config", json={"canary_path": str(candidate)}).status_code == 200
    assert client.post("/canary/promote").status_code == 400
    canary_router.install_candidate(str(candidate), "NextGen-Model", 50.0, engine.model_path)

    # 2. Emergency rollback kill-switch
    roll_res = client.post("/canary/rollback")
    assert roll_res.status_code == 200
    roll_data = roll_res.json()
    assert roll_data["status"] == "success"
    assert roll_data["config"]["enabled"] is False
    assert roll_data["config"]["canary_percentage"] == 0.0

    prom_res = client.post("/canary/promote")
    assert prom_res.status_code == 200
    assert prom_res.json()["status"] == "success"
    current_cfg = client.get("/canary/config").json()
    assert "NextGen-Model" in current_cfg["champion_name"]
    assert current_cfg["enabled"] is False
    assert client.get("/ready").json()["model_sha256"] != engine.model_sha256


def test_canary_rollback_blocks_automatic_mount_from_an_earlier_job(tmp_path):
    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(b"labeled fixture candidate")
    _, revision = canary_router.get_release_context()
    assert client.post("/canary/rollback").status_code == 200
    with pytest.raises(ValueError, match="changed during retraining"):
        canary_router.install_candidate(str(candidate), "NextGen-Model", 50.0, engine.model_path,
                                        expected_revision=revision)
    assert not client.get("/canary/config").json()["enabled"]

def test_retrain_curated_summary():
    """Verify /retrain/curated-summary returns pool counts and class distribution."""
    res = client.get("/retrain/curated-summary")
    assert res.status_code == 200
    data = res.json()
    assert "total_curated_images" in data
    assert "total_curated_labels" in data
    assert "class_distribution" in data
    assert "ready_for_retraining" in data
    assert isinstance(data["total_curated_images"], int)
    assert isinstance(data["class_distribution"], dict)

def test_retrain_trigger_and_status():
    """A dry run reports its status without claiming measured results or deploying."""
    payload = {
        "epochs": 3,
        "batch_size": 8,
        "auto_mount_canary": True,
        "canary_split_percent": 25.0,
        "sla_max_latency_ms": 40.0,
        "dry_run": True
    }
    trigger_res = client.post("/retrain/trigger", json=payload)
    assert trigger_res.status_code == 200
    initial_status = trigger_res.json()
    assert "job_id" in initial_status
    assert initial_status["status"] in ["PENDING", "DATASET_PREP", "TRAINING", "GATE_EVALUATION", "CANARY_MOUNT", "COMPLETED"]

    job_id = initial_status["job_id"]

    # Poll until terminal state (COMPLETED or FAILED) with timeout
    final_status = None
    for _ in range(40):
        time.sleep(0.1)
        stat_res = client.get(f"/retrain/status/{job_id}")
        assert stat_res.status_code == 200
        stat_data = stat_res.json()
        if stat_data["status"] in ["COMPLETED", "FAILED"]:
            final_status = stat_data
            break

    assert final_status is not None, "Retraining job did not finish within timeout"
    assert final_status["status"] == "COMPLETED"
    assert final_status["progress_percent"] == 100.0
    assert final_status["dry_run"] is True
    assert final_status["gate_passed"] is None
    assert final_status["map50"] is None
    assert final_status["candidate_weights_path"] is None
    assert final_status["canary_mounted"] is False
    assert len(final_status["logs"]) > 0

    # Test 404 for invalid job ID
    err_res = client.get("/retrain/status/non_existent_retrain_job_xyz")
    assert err_res.status_code == 404

def test_retrain_jobs_list():
    """Verify /retrain/jobs lists all executed background jobs."""
    created = client.post("/retrain/trigger", json={"dry_run": True})
    assert created.status_code == 200
    res = client.get("/retrain/jobs")
    assert res.status_code == 200
    data = res.json()
    assert "total_jobs" in data
    assert "jobs" in data
    assert data["total_jobs"] == 1
    assert data["jobs"][0]["job_id"] == created.json()["job_id"]
    assert any(j["status"] == "COMPLETED" for j in data["jobs"])

def test_rca_diagnostics_endpoint():
    """Verify /rca/diagnostics returns spatial lane distribution, roll periodicity, and machine fault attribution."""
    res = client.get("/rca/diagnostics?limit=50")
    assert res.status_code == 200
    data = res.json()
    assert "analysis_timestamp_utc" in data
    assert "total_analyzed_defects" in data
    assert "spatial_lanes" in data
    assert "periodicity" in data
    assert "primary_fault" in data
    assert "equipment_status" in data

    lanes = data["spatial_lanes"]
    assert "left_edge_percent" in lanes
    assert "center_percent" in lanes
    assert "right_edge_percent" in lanes
    assert lanes["dominant_lane"] in ["LEFT_EDGE", "CENTER", "RIGHT_EDGE", "BALANCED"]

    periodicity = data["periodicity"]
    assert "pitch_detected" in periodicity
    assert "recurrence_confidence" in periodicity
    assert isinstance(periodicity["pitch_detected"], bool)

    primary_fault = data["primary_fault"]
    assert "fault_code" in primary_fault
    assert "suspect_subsystem" in primary_fault
    assert "fault_probability" in primary_fault
    assert "severity" in primary_fault
    assert "corrective_action" in primary_fault

def test_rca_spatial_map_endpoint():
    """Verify /rca/spatial-map returns normalized 2D flaw coordinates for cross-strip visualization."""
    res = client.get("/rca/spatial-map?limit=50")
    assert res.status_code == 200
    data = res.json()
    assert "total_points" in data
    assert "strip_width_px" in data
    assert "flaws" in data
    assert isinstance(data["flaws"], list)
    if len(data["flaws"]) > 0:
        flaw = data["flaws"][0]
        assert "x_norm" in flaw
        assert "y_norm" in flaw
        assert 0.0 <= flaw["x_norm"] <= 1.0
        assert flaw["lane"] in ["LEFT_EDGE", "CENTER", "RIGHT_EDGE"]

def test_rca_work_orders_endpoints():
    """Verify creating and listing predictive maintenance work orders."""
    payload = {
        "suspect_subsystem": "STAND_03_PINCH_ROLL",
        "fault_code": "BEARING_OVERHEATING",
        "priority": "HIGH",
        "recommended_action": "Inspect lubrication pressure and replace bearing assembly",
        "station_id": "STATION_01",
        "notes": "Automated dispatch from unit test suite"
    }
    create_res = client.post("/rca/work-orders", json=payload)
    assert create_res.status_code == 200
    order = create_res.json()
    assert "order_id" in order
    assert order["order_id"].startswith("WO-")
    assert order["suspect_subsystem"] == "STAND_03_PINCH_ROLL"
    assert order["priority"] == "HIGH"
    assert order["status"] == "OPEN"

    list_res = client.get("/rca/work-orders")
    assert list_res.status_code == 200
    orders_data = list_res.json()
    assert "total_orders" in orders_data
    assert "orders" in orders_data
    assert orders_data["total_orders"] >= 1
    assert any(o["order_id"] == order["order_id"] for o in orders_data["orders"])

def test_ledger_status_and_blocks():
    """Verify cryptographic audit ledger status and chronological block list."""
    status_res = client.get("/ledger/status")
    assert status_res.status_code == 200
    status_data = status_res.json()
    assert "block_height" in status_data
    assert "genesis_hash" in status_data
    assert "latest_block_hash" in status_data
    assert status_data["chain_integrity"] == "VALID"
    assert status_data["block_height"] == 0

    blocks_res = client.get("/ledger/blocks")
    assert blocks_res.status_code == 200
    blocks_data = blocks_res.json()
    assert "total_blocks" in blocks_data
    assert "blocks" in blocks_data
    assert blocks_data["total_blocks"] == 1
    genesis_block = blocks_data["blocks"][0]
    assert genesis_block["block_height"] == 0
    assert genesis_block["previous_hash"] == "0" * 64
    assert len(genesis_block["merkle_root"]) == 64
    assert len(genesis_block["signature"]) == 64

def test_ledger_seal_batch():
    """Seal exactly the batch and station shown in the certificate."""
    test_batch_id = "BATCH-TEST-COIL-SEAL-01"
    detection = {"label": "scratches", "confidence": 0.9, "bbox": [0, 0, 30, 30]}
    other_detection = {"label": "inclusion", "confidence": 0.9, "bbox": [0, 0, 30, 30]}
    audit_db.log_inspection(1, [detection], 9, batch_id=test_batch_id)
    audit_db.log_inspection(0, [], 7, batch_id=test_batch_id)
    audit_db.log_inspection(1, [other_detection], 9, station_id="STATION_02", batch_id=test_batch_id)
    audit_db.log_inspection(1, [other_detection], 9, batch_id="OTHER-BATCH")
    seal_res = client.post("/ledger/seal", json={
        "batch_id": test_batch_id,
        "station_id": "STATION_01",
        "notes": "Automated compliance sealing unit test"
    })
    assert seal_res.status_code == 200
    sealed_block = seal_res.json()
    assert sealed_block["batch_id"] == test_batch_id
    assert sealed_block["station_id"] == "STATION_01"
    assert sealed_block["block_height"] == 1
    assert sealed_block["inspection_count"] == 2
    assert sealed_block["record_count"] == 1
    assert len(sealed_block["block_hash"]) == 64
    assert len(sealed_block["merkle_root"]) == 64
    assert len(sealed_block["signature"]) == 64

    # Verify certificate now embeds cryptographic seal
    cert_res = client.get("/audit/certificate", params={"batch_id": test_batch_id, "station_id": "STATION_01"})
    assert cert_res.status_code == 200
    html_text = cert_res.text
    assert "Ledger seal verified" in html_text
    assert sealed_block["merkle_root"] in html_text
    assert "scratches" in html_text
    assert "inclusion" not in html_text
    assert client.post("/ledger/seal", json={"batch_id": "UNKNOWN-BATCH"}).status_code == 404

def test_ledger_tamper_verification():
    audit_db.log_inspection(0, [], 11, batch_id="SEALED-BATCH")
    assert client.post("/ledger/seal", json={"batch_id": "SEALED-BATCH"}).status_code == 200
    verify_res = client.get("/ledger/verify")
    assert verify_res.status_code == 200
    verify_data = verify_res.json()
    assert verify_data["verified"] is True
    assert verify_data["chain_status"] == "CHAIN_IMMUTABLE_AND_VALID"
    assert verify_data["total_blocks_verified"] == 2
    assert len(verify_data["findings"]) == 0

    with audit_db.get_connection() as conn:
        conn.execute("UPDATE inspection_events SET inference_ms = 80 WHERE batch_id = ?", ("SEALED-BATCH",))
    tamper_res = client.get("/ledger/verify")
    assert tamper_res.status_code == 200
    tamper_data = tamper_res.json()
    assert tamper_data["verified"] is False
    assert tamper_data["chain_status"] == "TAMPER_DETECTED"
    assert [finding["block_height"] for finding in tamper_data["findings"]] == [1]
    cert = client.get("/audit/certificate", params={"batch_id": "SEALED-BATCH"})
    assert "Ledger verification failed" in cert.text

    with audit_db.get_connection() as conn:
        conn.execute("UPDATE inspection_events SET inference_ms = 11 WHERE batch_id = ?", ("SEALED-BATCH",))
    clean_res = client.get("/ledger/verify")
    assert clean_res.status_code == 200
    assert clean_res.json()["verified"] is True

def test_digital_twin_coil_geometry():
    """Verify analytical coil physics: outer diameter expansion, weight, and wrap count."""
    res = client.get("/digital-twin/coil-geometry?strip_length_m=1200&strip_thickness_mm=1.2&inner_diameter_mm=508")
    assert res.status_code == 200
    data = res.json()
    assert data["strip_length_m"] == 1200.0
    assert data["inner_diameter_mm"] == 508.0
    assert data["outer_diameter_mm"] > 1400.0
    assert data["total_wraps"] > 300
    assert data["coil_weight_tonnes"] > 10.0
    assert data["coil_build_up_ratio"] > 2.5

def test_digital_twin_defect_profile():
    """Verify longitudinal flaw density mapping, 10m segment zoning, and quality grading."""
    res = client.get("/digital-twin/defect-profile?batch_id=BATCH-TEST-COIL-TWIN&strip_length_m=1000")
    assert res.status_code == 200
    data = res.json()
    assert data["batch_id"] == "BATCH-TEST-COIL-TWIN"
    assert data["total_strip_length_m"] == 1000.0
    assert data["total_segments"] == 100
    assert len(data["segments"]) == 100
    assert "overall_coil_grade" in data
    assert "defect_density_per_100m" in data
    assert "flaws" in data
    assert all("wrap_index" in f and "wrap_radius_mm" in f for f in data["flaws"])

def test_digital_twin_shear_cut_optimization():
    """Verify automated flying shear cut schedule optimization and prime yield calculation."""
    payload = {
        "batch_id": "BATCH-TEST-COIL-TWIN",
        "min_prime_length_m": 200.0,
        "max_tolerable_flaws_per_segment": 1
    }
    res = client.post("/digital-twin/shear-cut-plan", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["batch_id"] == "BATCH-TEST-COIL-TWIN"
    assert "prime_yield_percent" in data
    assert "secondary_yield_percent" in data
    assert "scrap_loss_percent" in data
    assert round(data["prime_yield_percent"] + data["secondary_yield_percent"] + data["scrap_loss_percent"]) == 100
    assert "cut_schedule" in data
    assert len(data["cut_schedule"]) >= 1

    # Verify CQM export
    export_res = client.get("/digital-twin/export-cqm?batch_id=BATCH-TEST-COIL-TWIN")
    assert export_res.status_code == 200
    cqm_data = export_res.json()
    assert cqm_data["format_version"] == "CQM-2026-V1.0"
    assert "geometry" in cqm_data
    assert "shear_cut_plan" in cqm_data

def test_anomaly_detect_endpoint():
    """Verify zero-shot edge anomaly detector endpoint with synthetic steel surface."""
    img_bytes = create_synthetic_image_bytes(300, 300)
    files = {"file": ("synthetic_coil_surface.jpg", img_bytes, "image/jpeg")}
    res = client.post("/anomaly/detect?threshold=0.35&quarantine=true", files=files)
    assert res.status_code == 200
    data = res.json()
    assert "anomaly_score" in data
    assert "is_anomalous" in data
    assert "spectral_entropy" in data
    assert "gradient_variance" in data
    assert "anomaly_bboxes" in data
    assert "annotated_heatmap" in data
    assert "inference_ms" in data
    assert 0.0 <= data["anomaly_score"] <= 1.0
    assert isinstance(data["is_anomalous"], bool)
    assert isinstance(data["anomaly_bboxes"], list)
    assert data["annotated_heatmap"].startswith("data:image/jpeg;base64,")

def test_anomaly_stats_and_novel_pool():
    """Verify anomaly detector statistics and novel flaw quarantine candidates."""
    stats_res = client.get("/anomaly/stats")
    assert stats_res.status_code == 200
    stats = stats_res.json()
    assert "total_scans_evaluated" in stats
    assert "total_anomalies_flagged" in stats
    assert "quarantined_pool_size" in stats
    assert "rolling_mean_anomaly_score" in stats
    assert "ood_event_rate_percent" in stats

    novel_res = client.get("/anomaly/novel-flaws")
    assert novel_res.status_code == 200
    flaws = novel_res.json()
    assert "total_candidates" in flaws
    assert "candidates" in flaws
    assert isinstance(flaws["candidates"], list)
    if flaws["total_candidates"] > 0:
        first = flaws["candidates"][0]
        assert "filename" in first
        assert "anomaly_score" in first
        crop_res = client.get(f"/anomaly/novel-flaws/{first['filename']}/crop")
        assert crop_res.status_code == 200
        assert len(crop_res.content) > 0

def test_anomaly_classify_and_promote():
    """Verify novel flaw triage actions: promote to retraining pool and discard."""
    dummy_name = "test_novel_eval_0.75.jpg"
    dummy_path = anomaly_detector.quarantine_dir / dummy_name
    dummy_path.write_bytes(create_synthetic_image_bytes(120, 120))

    # Promote
    promote_res = client.post(
        "/anomaly/classify-novel",
        json={"filename": dummy_name, "action": "promote", "assigned_class": "test_novel_chatter"}
    )
    assert promote_res.status_code == 200
    pdata = promote_res.json()
    assert pdata["status"] == "promoted"
    assert pdata["assigned_class"] == "test_novel_chatter"

    # Verify promoted image and label exist
    promoted_img = anomaly_detector.quarantine_dir.parent / "curated_training_set" / "images" / dummy_name
    promoted_lbl = anomaly_detector.quarantine_dir.parent / "curated_training_set" / "labels" / "test_novel_eval_0.75.txt"
    assert promoted_img.exists()
    assert promoted_lbl.exists()

    # Clean up promoted files
    if promoted_img.exists():
        promoted_img.unlink()
    if promoted_lbl.exists():
        promoted_lbl.unlink()

    # Discard
    discard_name = "test_novel_discard_0.80.jpg"
    discard_path = anomaly_detector.quarantine_dir / discard_name
    discard_path.write_bytes(create_synthetic_image_bytes(100, 100))
    disc_res = client.post(
        "/anomaly/classify-novel",
        json={"filename": discard_name, "action": "discard"}
    )
    assert disc_res.status_code == 200
    assert disc_res.json()["status"] == "discarded"
    assert not discard_path.exists()

def test_multicam_inspect_endpoint():
    """Verify synchronized multi-camera array inspection and panoramic stitching."""
    img_left = create_synthetic_image_bytes(640, 480)
    img_right = create_synthetic_image_bytes(640, 480)
    files = {
        "file_left": ("cam_left.jpg", img_left, "image/jpeg"),
        "file_right": ("cam_right.jpg", img_right, "image/jpeg")
    }
    res = client.post("/multicam/inspect?conf=0.25&render_annotated=true", files=files)
    assert res.status_code == 200
    data = res.json()
    assert "total_fused_defects" in data
    assert "seam_fusions_count" in data
    assert "panoramic_width_px" in data
    assert "panoramic_height_px" in data
    assert "defects" in data
    assert "surface_balance" in data
    assert "panoramic_image" in data
    assert "inference_ms" in data
    assert data["panoramic_width_px"] == 640 + 640 - 50
    assert data["panoramic_height_px"] == 480
    assert data["panoramic_image"].startswith("data:image/jpeg;base64,")

def test_multicam_seam_defect_fusion():
    """Verify cross-camera Seam-NMS boundary defect deduplication and fusion."""
    left_det = Detection(label="scratch", confidence=0.82, bbox=[600, 150, 635, 320])
    right_det = Detection(label="scratch", confidence=0.88, bbox=[10, 155, 45, 315])

    fused, merges = multicam_engine._fuse_boundary_detections(
        [left_det], [right_det], wl=640, wr=640, overlap_px=50
    )
    assert merges == 1
    assert len(fused) == 1
    fused_def = fused[0]
    assert fused_def.seam_fused is True
    assert fused_def.defect_class == "scratch"
    assert fused_def.confidence == 0.88
    assert fused_def.source_cameras == ["CAM_TOP_LEFT", "CAM_TOP_RIGHT"]
    assert fused_def.global_bbox[0] <= 600
    assert fused_def.global_bbox[2] >= 635

def test_multicam_rig_config_and_status():
    """Verify multi-camera rig configuration GET/POST and synchronization status."""
    cfg_res = client.get("/multicam/rig-config")
    assert cfg_res.status_code == 200
    cfg = cfg_res.json()
    assert cfg["rig_id"] == "RIG-STATION-01-PRIMARY"
    assert "channels" in cfg
    assert len(cfg["channels"]) == 2

    up_res = client.post("/multicam/rig-config", json={"overlap_pixels": 60, "blend_feather_px": 25})
    assert up_res.status_code == 200
    up_cfg = up_res.json()
    assert up_cfg["overlap_pixels"] == 60
    assert up_cfg["blend_feather_px"] == 25

    # Revert back
    client.post("/multicam/rig-config", json={"overlap_pixels": 50, "blend_feather_px": 20})

    st_res = client.get("/multicam/status")
    assert st_res.status_code == 200
    st = st_res.json()
    assert "active_channels_count" in st
    assert "sync_jitter_ms" in st
    assert "optical_alignment_stability" in st
    assert "composite_fps" in st
    assert "total_panoramic_scans" in st
    assert "total_boundary_merges" in st

def test_thermal_inspect_endpoint():
    """Verify synchronized multimodal optical + LWIR radiometric thermal defect inspection."""
    img_bytes = create_synthetic_image_bytes(640, 480)
    files = {"file": ("hot_strip.jpg", img_bytes, "image/jpeg")}
    res = client.post("/thermal/inspect?conf=0.25&render_annotated=true", files=files)
    assert res.status_code == 200
    data = res.json()
    assert "mean_strip_temperature_c" in data
    assert "crown_differential_c" in data
    assert "structural_threats_count" in data
    assert "superficial_marks_count" in data
    assert "defects" in data
    assert "transverse_profile" in data
    assert "ironbow_heatmap" in data
    assert "inference_ms" in data
    assert data["mean_strip_temperature_c"] > 500.0
    assert data["ironbow_heatmap"].startswith("data:image/jpeg;base64,")

def test_thermal_subsurface_correlation():
    """Verify multimodal defect attribution: hot tears vs chill cracks vs superficial marks."""
    # Construct synthetic 480x640 thermal matrix with baseline 920.0 C
    t_mat = np.full((480, 640), 920.0, dtype=np.float32)
    # 1. Cold chill crack fissure in ROI 1
    t_mat[100:150, 100:150] = 880.0
    # 2. Hot tear structural fissure in ROI 2
    t_mat[200:250, 200:250] = 960.0
    # 3. Superficial surface mark in ROI 3 (no temperature delta)
    t_mat[300:350, 300:350] = 920.0

    grad_mat = thermal_engine.compute_thermal_gradient(t_mat)
    dets = [
        Detection(label="crack", confidence=0.91, bbox=[100, 100, 150, 150]),
        Detection(label="inclusion", confidence=0.87, bbox=[200, 200, 250, 250]),
        Detection(label="scratch", confidence=0.78, bbox=[300, 300, 350, 350])
    ]

    correlated, struct_count, superfic_count = thermal_engine.correlate_multimodal_defects(
        dets, t_mat, grad_mat
    )
    assert len(correlated) == 3
    assert struct_count == 2
    assert superfic_count == 1

    crack_def = next(d for d in correlated if d.optical_class == "crack")
    assert crack_def.multimodal_attribution == "CHILL_CRACK"
    assert crack_def.is_structural_threat is True
    assert crack_def.severity_grade == "CRITICAL"

    hot_def = next(d for d in correlated if d.optical_class == "inclusion")
    assert hot_def.multimodal_attribution == "STRUCTURAL_HOT_TEAR"
    assert hot_def.is_structural_threat is True
    assert hot_def.severity_grade == "CRITICAL"

    scratch_def = next(d for d in correlated if d.optical_class == "scratch")
    assert scratch_def.multimodal_attribution == "SUPERFICIAL_MARK"
    assert scratch_def.is_structural_threat is False
    assert scratch_def.severity_grade == "LOW"

def test_thermal_calibrate_and_status():
    """Verify thermal sensor telemetry, transverse profile, and emissivity calibration."""
    prof_res = client.get("/thermal/profile?strip_width_mm=1250.0")
    assert prof_res.status_code == 200
    prof = prof_res.json()
    assert "mean_strip_temperature_c" in prof
    assert "center_crown_temp_c" in prof
    assert "delta_t_crown_c" in prof
    assert "transverse_profile" in prof
    assert len(prof["transverse_profile"]) == 5

    status_res = client.get("/thermal/status")
    assert status_res.status_code == 200
    st = status_res.json()
    assert st["sensor_id"] == "LWIR-FLIR-A655SC-PRIMARY"
    assert st["optical_thermal_registration"] == "ALIGNED_SUBCENTIMETER"
    assert st["emissivity"] == 0.85

    # Calibrate emissivity and crown tolerance
    cal_res = client.post("/thermal/calibrate", json={"emissivity": 0.89, "crown_tolerance_c": 40.0})
    assert cal_res.status_code == 200
    cal_data = cal_res.json()
    assert cal_data["emissivity"] == 0.89
    assert cal_data["crown_tolerance_c"] == 40.0

    st_updated = client.get("/thermal/status").json()
    assert st_updated["emissivity"] == 0.89

    # Revert back
    client.post("/thermal/calibrate", json={"emissivity": 0.85, "crown_tolerance_c": 35.0})

def test_actuator_flaw_registration_and_queue():
    """Verify defect registration into deterministic tracking queue with auto station assignment."""
    res = client.post("/actuators/register-flaw", json={
        "defect_class": "crack",
        "confidence": 0.94,
        "severity_grade": "CRITICAL",
        "transverse_mm": 540.0
    })
    assert res.status_code == 200
    flaw = res.json()
    assert flaw["flaw_id"].startswith("TRK-")
    assert flaw["defect_class"] == "crack"
    assert flaw["severity_grade"] == "CRITICAL"
    assert flaw["status"] == "IN_TRANSIT"
    assert len(flaw["target_stations"]) == 4

    # Verify presence in queue
    q_res = client.get("/actuators/queue")
    assert q_res.status_code == 200
    queue = q_res.json()
    assert any(f["flaw_id"] == flaw["flaw_id"] for f in queue)

def test_actuator_encoder_ticks_and_lead_compensation():
    """Verify quadrature encoder ticks, strip advance, and valve latency lead compensation."""
    # Register flaw at known position
    flaw_res = client.post("/actuators/register-flaw", json={
        "defect_class": "inclusion",
        "confidence": 0.88,
        "severity_grade": "HIGH",
        "transverse_mm": 320.0
    })
    flaw = flaw_res.json()
    f_origin = flaw["origin_strip_meter"]

    # Target: MARKER_PAINT_01 at downstream 4.5m, valve lead 12ms at 10m/s (0.12m lead)
    # Advance strip right up to trigger point: delta = 4.5m
    tick_res = client.post("/actuators/encoder-tick", json={
        "delta_meters": 5.0,
        "current_speed_mpm": 600.0
    })
    assert tick_res.status_code == 200
    events = tick_res.json()
    assert isinstance(events, list)
    
    # Check trigger event for paint marker
    matching = [e for e in events if e["flaw_id"] == flaw["flaw_id"] and e["station_id"] == "MARKER_PAINT_01"]
    assert len(matching) >= 1
    evt = matching[0]
    assert evt["actuator_type"] == "PAINT_MARKER"
    assert evt["digital_output_channel"] == 1
    assert abs(evt["displacement_error_mm"]) < 1000.0
    assert evt["execution_status"] == "NOT_DISPATCHED"

def test_actuator_stations_and_simulation_endpoint():
    """Verify actuator station listing, dynamic config updates, and multi-meter transit simulation."""
    st_res = client.get("/actuators/stations")
    assert st_res.status_code == 200
    stations = st_res.json()
    assert len(stations) == 4
    station_ids = [s["station_id"] for s in stations]
    assert "MARKER_PAINT_01" in station_ids
    assert "REJECT_GATE_01" in station_ids

    # Update station lead time
    up_res = client.post("/actuators/stations/MARKER_PAINT_01", json={"valve_response_time_ms": 14.0})
    assert up_res.status_code == 200
    assert up_res.json()["valve_response_time_ms"] == 14.0

    # Revert back
    client.post("/actuators/stations/MARKER_PAINT_01", json={"valve_response_time_ms": 12.0})

    # Status check
    stat_res = client.get("/actuators/status")
    assert stat_res.status_code == 200
    stat = stat_res.json()
    assert stat["encoder_resolution_pulses_per_m"] == 1000
    assert stat["stations_count"] == 4

    # Run transit simulation run
    sim_res = client.post("/actuators/simulate-transit", json={
        "transit_distance_m": 30.0,
        "nominal_speed_mpm": 600.0,
        "inject_flaw_count": 3
    })
    assert sim_res.status_code == 200
    sim = sim_res.json()
    assert sim["flaws_injected_count"] == 3
    assert sim["strip_distance_advanced_m"] >= 29.0
    assert len(sim["actuation_events"]) >= 3
    for ev in sim["actuation_events"]:
        assert "event_id" in ev
        assert "station_id" in ev
        assert "displacement_error_mm" in ev
