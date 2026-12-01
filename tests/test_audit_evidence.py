from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3
import stat

import numpy as np

from api.database import DefectAuditDatabase
from api.ledger import CryptographicLedgerEngine
from api.schemas import SealBatchRequest


def test_audit_migrates_existing_inspections(tmp_path):
    path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE inspection_events (
                id INTEGER PRIMARY KEY, timestamp_utc REAL, datetime_iso TEXT, station_id TEXT,
                source TEXT, defect_count INTEGER, defect_detected INTEGER, inference_ms REAL
            );
            CREATE TABLE defect_records (
                id INTEGER PRIMARY KEY, inspection_id INTEGER, timestamp_utc REAL, station_id TEXT,
                defect_class TEXT, confidence REAL, bbox_x1 INTEGER, bbox_y1 INTEGER, bbox_x2 INTEGER, bbox_y2 INTEGER
            );
            INSERT INTO inspection_events VALUES (1, 10, '1970-01-01T00:00:10Z', 'STATION_01', 'Camera', 1, 1, 9);
            INSERT INTO defect_records VALUES (1, 1, 10, 'STATION_01', 'scratches', 0.92, 0, 0, 20, 20);
        """)

    database = DefectAuditDatabase(path)
    rows, total = database.query_defects()
    assert total == 1
    assert rows[0]["batch_id"] is None
    assert rows[0]["model_variant"] == "champion"
    assert database.get_defect_crop(1) is None
    assert database.get_summary_stats()["total_inspections"] == 1
    assert database.get_summary_stats(batch_id="BATCH-01")["total_inspections"] == 0
    database.log_inspection(0, [], 4, batch_id="BATCH-01")
    assert database.get_summary_stats(batch_id="BATCH-01")["total_inspections"] == 1


def test_batch_seal_survives_restart_and_rejects_changed_crop(tmp_path, monkeypatch):
    monkeypatch.delenv("FACTORYEYE_LEDGER_SECRET", raising=False)
    database = DefectAuditDatabase(tmp_path / "audit.db")
    database.log_inspection(
        1, [{"label": "inclusion", "confidence": 0.8, "bbox": [15, 15, 30, 30]}], 4,
        batch_id="BATCH-A", frame=np.zeros((90, 90, 3), dtype=np.uint8),
    )
    ledger = CryptographicLedgerEngine(database)
    request = SealBatchRequest(batch_id="BATCH-A")
    first = ledger.seal_batch(request)

    database = DefectAuditDatabase(database.db_path)
    restarted = CryptographicLedgerEngine(database)
    assert stat.S_IMODE((tmp_path / "audit.db.ledger-key").stat().st_mode) == 0o600
    assert restarted.list_blocks()[-1] == first
    assert restarted.seal_batch(request) == first
    assert restarted.get_certificate_report("BATCH-A")[1]["status"] == "verified"

    database.log_inspection(0, [], 11, batch_id="BATCH-A")
    stats, seal = restarted.get_certificate_report("BATCH-A")
    assert stats["total_inspections"] == 2
    assert seal["status"] == "unsealed_updates"
    newer = restarted.seal_batch(request)
    assert newer.block_height == first.block_height + 1
    assert newer.inspection_count == 2
    assert restarted.get_status().total_sealed_records == 1
    assert restarted.verify_chain().verified

    with closing(database.get_connection()) as conn, conn:
        conn.execute("UPDATE defect_records SET crop_jpeg = NULL WHERE id = 1")
    failed = restarted.verify_chain()
    assert not failed.verified
    assert {finding.block_height for finding in failed.findings} == {1, 2}
    assert restarted.get_certificate_report("BATCH-A")[1]["status"] == "verification_failed"


def test_concurrent_batch_seals_append_once(tmp_path):
    database = DefectAuditDatabase(tmp_path / "audit.db")
    database.log_inspection(0, [], 4, batch_id="BATCH-C")
    instances = [CryptographicLedgerEngine(database, secret_key="test-key") for _ in range(2)]
    request = SealBatchRequest(batch_id="BATCH-C")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lambda ledger: ledger.seal_batch(request), instances)
    assert first == second
    assert len(instances[0].list_blocks()) == 2
    assert instances[1].verify_chain().verified
