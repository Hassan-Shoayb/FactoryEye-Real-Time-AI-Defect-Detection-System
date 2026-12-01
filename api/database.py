import sqlite3
import time
import io
import csv
import hashlib
import logging
from contextlib import closing
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("factoryeye.database")

DB_DIR = Path("data")
DB_PATH = DB_DIR / "factoryeye_audit.db"


def _encode_crop(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[bytes]:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    if max(0, x1) >= min(width, x2) or max(0, y1) >= min(height, y2):
        return None

    padding = 25
    crop = frame[max(0, y1 - padding):min(height, y2 + padding),
                 max(0, x1 - padding):min(width, x2 + padding)]
    scale = min(1.0, 512 / max(crop.shape[:2]))
    if scale < 1:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)),
                                 max(1, int(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    encoded, jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not encoded:
        raise ValueError("Could not encode inspection evidence.")
    return jpeg.tobytes()


class DefectAuditDatabase:
    """
    Persistent SQLite database for storing factory defect inspection records,
    providing historical audit trails and real-time quality assurance analytics.
    """
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        with closing(self.get_connection()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS inspection_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc REAL NOT NULL,
                    datetime_iso TEXT NOT NULL,
                    station_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    defect_count INTEGER NOT NULL,
                    defect_detected INTEGER NOT NULL,
                    inference_ms REAL NOT NULL,
                    model_variant TEXT DEFAULT 'champion',
                    batch_id TEXT,
                    model_sha256 TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS defect_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    inspection_id INTEGER,
                    timestamp_utc REAL NOT NULL,
                    station_id TEXT NOT NULL,
                    defect_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    bbox_x1 INTEGER,
                    bbox_y1 INTEGER,
                    bbox_x2 INTEGER,
                    bbox_y2 INTEGER,
                    model_variant TEXT DEFAULT 'champion',
                    crop_jpeg BLOB,
                    FOREIGN KEY (inspection_id) REFERENCES inspection_events(id)
                )
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_defect_class ON defect_records(defect_class)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_defect_timestamp ON defect_records(timestamp_utc)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_inspection_timestamp ON inspection_events(timestamp_utc)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_defect_inspection ON defect_records(inspection_id)")

            # Dynamic column migration safety check
            cursor.execute("PRAGMA table_info(inspection_events)")
            insp_cols = [row["name"] for row in cursor.fetchall()]
            if "model_variant" not in insp_cols:
                cursor.execute("ALTER TABLE inspection_events ADD COLUMN model_variant TEXT DEFAULT 'champion'")
            if "batch_id" not in insp_cols:
                cursor.execute("ALTER TABLE inspection_events ADD COLUMN batch_id TEXT")
            if "model_sha256" not in insp_cols:
                cursor.execute("ALTER TABLE inspection_events ADD COLUMN model_sha256 TEXT")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_inspection_batch ON inspection_events(batch_id, station_id, id)")

            cursor.execute("PRAGMA table_info(defect_records)")
            rec_cols = [row["name"] for row in cursor.fetchall()]
            if "model_variant" not in rec_cols:
                cursor.execute("ALTER TABLE defect_records ADD COLUMN model_variant TEXT DEFAULT 'champion'")
            if "crop_jpeg" not in rec_cols:
                cursor.execute("ALTER TABLE defect_records ADD COLUMN crop_jpeg BLOB")

            conn.commit()
            logger.info(f"✓ Defect audit database initialized at {self.db_path}")

    def log_inspection(
        self,
        defect_count: int,
        detections: List[Dict],
        inference_ms: float,
        source: str = "REST API",
        station_id: str = "STATION_01",
        model_variant: str = "champion",
        *,
        batch_id: Optional[str] = None,
        frame: Optional[np.ndarray] = None,
        model_sha256: Optional[str] = None,
    ) -> int:
        now = time.time()
        datetime_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
        defects = []
        for detection in detections:
            if isinstance(detection, dict):
                label = detection.get("label", "")
                confidence = detection.get("confidence", 0.0)
                bbox = detection.get("bbox", [])
            else:
                label = detection.label
                confidence = detection.confidence
                bbox = detection.bbox
            box = tuple(bbox) if len(bbox) == 4 else (0, 0, 0, 0)
            crop = _encode_crop(frame, box) if frame is not None else None
            defects.append((label, confidence, *box, model_variant, crop))

        with closing(self.get_connection()) as conn, conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO inspection_events
                (timestamp_utc, datetime_iso, station_id, source, defect_count, defect_detected,
                 inference_ms, model_variant, batch_id, model_sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (now, datetime_iso, station_id, source, defect_count, int(defect_count > 0),
                  inference_ms, model_variant, batch_id, model_sha256))
            inspection_id = cursor.lastrowid
            cursor.executemany("""
                INSERT INTO defect_records
                (inspection_id, timestamp_utc, station_id, defect_class, confidence, bbox_x1,
                 bbox_y1, bbox_x2, bbox_y2, model_variant, crop_jpeg)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [(inspection_id, now, station_id, *defect) for defect in defects])
            return inspection_id

    def query_defects(
        self,
        limit: int = 50,
        offset: int = 0,
        defect_class: Optional[str] = None,
        min_confidence: float = 0.0,
        station_id: Optional[str] = None,
        batch_id: Optional[str] = None,
    ) -> Tuple[List[Dict], int]:
        with closing(self.get_connection()) as conn:
            conn.execute("BEGIN")
            cursor = conn.cursor()
            conditions = ["d.confidence >= ?"]
            params = [min_confidence]

            if defect_class:
                conditions.append("d.defect_class = ?")
                params.append(defect_class)

            if station_id:
                conditions.append("d.station_id = ?")
                params.append(station_id)

            if batch_id is not None:
                conditions.append("i.batch_id = ?")
                params.append(batch_id)

            where_clause = " AND ".join(conditions)

            defect_source = "defect_records d LEFT JOIN inspection_events i ON i.id = d.inspection_id"
            cursor.execute(f"SELECT COUNT(*) FROM {defect_source} WHERE {where_clause}", params)
            total = cursor.fetchone()[0]

            query = f"""
                SELECT d.id, d.inspection_id, d.timestamp_utc, d.station_id, d.defect_class, d.confidence,
                       d.bbox_x1, d.bbox_y1, d.bbox_x2, d.bbox_y2, d.model_variant, i.batch_id, i.model_sha256
                FROM {defect_source}
                WHERE {where_clause}
                ORDER BY d.timestamp_utc DESC, d.id DESC
                LIMIT ? OFFSET ?
            """
            params.extend([limit, offset])
            cursor.execute(query, params)
            rows = cursor.fetchall()

            results = []
            for r in rows:
                results.append({
                    "id": r["id"],
                    "inspection_id": r["inspection_id"],
                    "timestamp_utc": r["timestamp_utc"],
                    "datetime_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r["timestamp_utc"])),
                    "station_id": r["station_id"],
                    "batch_id": r["batch_id"],
                    "model_sha256": r["model_sha256"],
                    "defect_class": r["defect_class"],
                    "confidence": round(r["confidence"], 4),
                    "bbox": [r["bbox_x1"], r["bbox_y1"], r["bbox_x2"], r["bbox_y2"]],
                    "model_variant": r["model_variant"] if "model_variant" in r.keys() and r["model_variant"] else "champion"
                })
            return results, total

    def get_defect_by_id(self, defect_id: int) -> Optional[Dict]:
        """Fetches a specific defect record by its unique database ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, inspection_id, timestamp_utc, station_id, defect_class, confidence,
                       bbox_x1, bbox_y1, bbox_x2, bbox_y2
                FROM defect_records
                WHERE id = ?
            """, (defect_id,))
            r = cursor.fetchone()
            if not r:
                return None
            return {
                "id": r["id"],
                "inspection_id": r["inspection_id"],
                "timestamp_utc": r["timestamp_utc"],
                "datetime_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r["timestamp_utc"])),
                "station_id": r["station_id"],
                "defect_class": r["defect_class"],
                "confidence": round(r["confidence"], 4),
                "bbox": [r["bbox_x1"], r["bbox_y1"], r["bbox_x2"], r["bbox_y2"]]
            }

    def get_defect_crop(self, defect_id: int) -> Optional[bytes]:
        with closing(self.get_connection()) as conn:
            row = conn.execute("SELECT crop_jpeg FROM defect_records WHERE id = ?", (defect_id,)).fetchone()
            return row["crop_jpeg"] if row else None

    @staticmethod
    def _inspection_scope(batch_id, station_id, through_inspection_id):
        conditions = []
        params = []
        for predicate, value in (("i.batch_id = ?", batch_id), ("i.station_id = ?", station_id),
                                 ("i.id <= ?", through_inspection_id)):
            if value is not None:
                conditions.append(predicate)
                params.append(value)
        return ("WHERE " + " AND ".join(conditions) if conditions else ""), params

    def get_batch_evidence(
        self,
        conn: sqlite3.Connection,
        batch_id: str,
        station_id: Optional[str],
        through_inspection_id: Optional[int] = None,
    ) -> List[Dict]:
        """Read an ordered snapshot, including clean inspections and original crop digests."""
        scope, params = self._inspection_scope(batch_id, station_id, through_inspection_id)
        inspections = {}
        for row in conn.execute(f"""
            SELECT i.id, i.timestamp_utc, i.datetime_iso, i.station_id, i.source, i.defect_count,
                   i.defect_detected, i.inference_ms, i.model_variant, i.batch_id, i.model_sha256
            FROM inspection_events i {scope} ORDER BY i.id
        """, params):
            inspections[row["id"]] = {**dict(row), "defects": []}

        for row in conn.execute(f"""
            SELECT d.id, d.inspection_id, d.timestamp_utc, d.station_id, d.defect_class, d.confidence,
                   d.bbox_x1, d.bbox_y1, d.bbox_x2, d.bbox_y2, d.model_variant, d.crop_jpeg
            FROM defect_records d JOIN inspection_events i ON i.id = d.inspection_id
            {scope} ORDER BY d.id
        """, params):
            defect = dict(row)
            jpeg = defect.pop("crop_jpeg")
            defect["crop_sha256"] = hashlib.sha256(jpeg).hexdigest() if jpeg is not None else None
            inspections[row["inspection_id"]]["defects"].append(defect)
        return list(inspections.values())

    def get_summary_stats(
        self,
        batch_id: Optional[str] = None,
        station_id: Optional[str] = None,
        *,
        connection: Optional[sqlite3.Connection] = None,
    ) -> Dict:
        if connection is None:
            with closing(self.get_connection()) as conn:
                conn.execute("BEGIN")
                return self.get_summary_stats(batch_id, station_id, connection=conn)

        scope, params = self._inspection_scope(batch_id, station_id, None)
        row = connection.execute(f"""
            SELECT COUNT(*), SUM(defect_detected), AVG(inference_ms) FROM inspection_events i {scope}
        """, params).fetchone()
        total_inspections, defective_inspections, avg_latency = (value or 0 for value in row)
        defect_rate = round(defective_inspections / total_inspections * 100, 2) if total_inspections else 0.0

        class_rows = connection.execute(f"""
            SELECT d.defect_class, COUNT(*) AS count, AVG(d.confidence) AS avg_conf
            FROM defect_records d LEFT JOIN inspection_events i ON i.id = d.inspection_id
            {scope}
            GROUP BY d.defect_class
            ORDER BY count DESC, d.defect_class
        """, params)
        class_breakdown = [
            {"class": row["defect_class"], "count": row["count"], "avg_confidence": round(row["avg_conf"], 4)}
            for row in class_rows
        ]

        return {
            "total_inspections": total_inspections,
            "clean_inspections": total_inspections - defective_inspections,
            "defective_inspections": defective_inspections,
            "defect_rate_percent": defect_rate,
            "quality_yield_percent": round(100.0 - defect_rate, 2),
            "mean_inference_ms": round(avg_latency, 2),
            "defect_class_breakdown": class_breakdown,
        }

    def get_defect_trends(self) -> Dict:
        """
        Computes defect frequency breakdown and Pareto distribution percentages
        across all logged defects for quality root-cause analysis.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM defect_records")
            total_defects = cursor.fetchone()[0] or 0

            cursor.execute("""
                SELECT defect_class, COUNT(*) as count, AVG(confidence) as avg_conf
                FROM defect_records
                GROUP BY defect_class
                ORDER BY count DESC
            """)
            rows = cursor.fetchall()

            pareto_data = []
            cumulative = 0
            for r in rows:
                count = r["count"]
                cumulative += count
                percentage = round((count / total_defects * 100.0), 2) if total_defects > 0 else 0.0
                cum_pct = round((cumulative / total_defects * 100.0), 2) if total_defects > 0 else 0.0
                pareto_data.append({
                    "class": r["defect_class"],
                    "count": count,
                    "avg_confidence": round(r["avg_conf"], 4),
                    "percentage_share": percentage,
                    "cumulative_percentage": cum_pct
                })

            cursor.execute("""
                SELECT strftime('%Y-%m-%d %H:00', datetime(timestamp_utc, 'unixepoch')) as hour_bin,
                       COUNT(*) as count
                FROM defect_records
                GROUP BY hour_bin
                ORDER BY hour_bin DESC
                LIMIT 24
            """)
            hourly_velocity = [
                {"hour": r["hour_bin"], "defects": r["count"]}
                for r in cursor.fetchall()
            ]

            return {
                "total_defects_recorded": total_defects,
                "pareto_class_distribution": pareto_data,
                "hourly_defect_velocity": hourly_velocity
            }

    def get_station_stats(self) -> List[Dict]:
        """
        Computes station-level manufacturing quality statistics, total throughput,
        defect rate, and yield percentages across all active stations.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 
                    station_id,
                    COUNT(*) as total_inspections,
                    SUM(defect_detected) as defective_inspections,
                    AVG(inference_ms) as avg_latency
                FROM inspection_events
                GROUP BY station_id
                ORDER BY total_inspections DESC
            """)
            rows = cursor.fetchall()
            
            station_results = []
            for r in rows:
                total = r["total_inspections"] or 0
                defective = r["defective_inspections"] or 0
                defect_rate = round((defective / total * 100.0), 2) if total > 0 else 0.0
                quality_yield = round(100.0 - defect_rate, 2) if total > 0 else 100.0
                
                station_results.append({
                    "station_id": r["station_id"],
                    "total_inspections": total,
                    "clean_inspections": total - defective,
                    "defective_inspections": defective,
                    "defect_rate_percent": defect_rate,
                    "quality_yield_percent": quality_yield,
                    "mean_inference_ms": round(r["avg_latency"] or 0.0, 2)
                })
            return station_results

    def export_csv(self) -> str:
        """Exports complete defect audit trail to CSV format."""
        records, _ = self.query_defects(limit=10000, offset=0)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["ID", "Inspection_ID", "Datetime_UTC", "Station_ID", "Defect_Class", "Confidence", "BBox_X1", "BBox_Y1", "BBox_X2", "BBox_Y2", "Model_Variant", "Batch_ID", "Model_SHA256"])

        for r in records:
            writer.writerow([
                r["id"], r["inspection_id"], r["datetime_iso"], r["station_id"],
                r["defect_class"], r["confidence"],
                r["bbox"][0], r["bbox"][1], r["bbox"][2], r["bbox"][3],
                r.get("model_variant", "champion"), r["batch_id"], r["model_sha256"],
            ])
        return output.getvalue()

audit_db = DefectAuditDatabase()
