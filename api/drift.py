import os
import cv2
import time
import logging
import math
from pathlib import Path
from collections import deque
from threading import Lock
from typing import List, Dict, Optional, Union
from uuid import uuid4
import numpy as np

from api.config import DEFECT_CLASSES

logger = logging.getLogger("factoryeye.drift")

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QUEUE_DIR = BASE_DIR / "data" / "active_learning_queue"

class DataDriftMonitor:
    """
    Monitors inference confidence distributions to detect environmental or camera drift.
    Automatically captures ambiguous samples (low-to-moderate confidence) into an Active Learning queue.
    """
    def __init__(
        self,
        window_size: int = 100,
        drift_confidence_threshold: float = 0.55,
        queue_dir: Optional[Union[str, Path]] = None
    ):
        self.window_size = window_size
        self.drift_threshold = drift_confidence_threshold
        self.queue_dir = Path(queue_dir) if queue_dir is not None else DEFAULT_QUEUE_DIR
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self.confidence_history = deque(maxlen=window_size)
        self.total_samples_monitored = 0
        self.drift_events_detected = 0

    def analyze_predictions(self, frame: np.ndarray, detections: List[Dict]):
        if not detections:
            return

        confidences = [d.get("confidence", 0.0) if isinstance(d, dict) else getattr(d, "confidence", 0.0) for d in detections]
        with self._lock:
            self.confidence_history.extend(confidences)
            self.total_samples_monitored += len(confidences)
            ambiguous = [confidence for confidence in confidences if 0.30 <= confidence <= 0.55]
            if ambiguous:
                self._save_to_active_learning_queue(frame, min(ambiguous))
            if len(self.confidence_history) >= 20:
                avg_conf = sum(self.confidence_history) / len(self.confidence_history)
                if avg_conf < self.drift_threshold:
                    self.drift_events_detected += 1
                    logger.warning(
                        "Data drift detected. Rolling mean confidence %.3f is below threshold %.3f.",
                        avg_conf, self.drift_threshold,
                    )

    def _save_to_active_learning_queue(self, frame: np.ndarray, confidence: float):
        try:
            timestamp = int(time.time() * 1000)
            filename = f"sample_{timestamp}_conf_{int(confidence * 100)}_{uuid4().hex[:8]}.jpg"
            filepath = self.queue_dir / filename
            # Limit queue size to 500 images
            if len(list(self.queue_dir.glob("*.jpg"))) < 500:
                cv2.imwrite(str(filepath), frame)
        except Exception as e:
            logger.error(f"Failed to save active learning frame: {e}")

    def get_stats(self) -> Dict:
        with self._lock:
            count = len(self.confidence_history)
            avg_conf = sum(self.confidence_history) / count if count else 1.0
            return {
                "window_size": self.window_size,
                "samples_in_window": count,
                "rolling_avg_confidence": round(avg_conf, 4),
                "drift_detected": count >= 20 and avg_conf < self.drift_threshold,
                "drift_threshold": self.drift_threshold,
                "total_drift_events": self.drift_events_detected,
                "active_learning_queue_size": len(list(self.queue_dir.glob("*.jpg")))
            }

    def get_queued_samples(self, limit: int = 50) -> List[Dict]:
        """Lists pending ambiguous defect samples waiting for human verification."""
        with self._lock:
            return self._read_queue(limit)

    def _read_queue(self, limit: int) -> List[Dict]:
        samples = []
        for p in sorted(self.queue_dir.glob("*.jpg"), key=lambda f: f.stat().st_mtime, reverse=True)[:limit]:
            # Extract estimated conf from filename e.g. sample_1787622537295_conf_44.jpg
            parts = p.stem.split("_")
            conf_est = 0.45
            try:
                if "conf" in parts:
                    conf_idx = parts.index("conf")
                    conf_est = float(parts[conf_idx + 1]) / 100.0
            except Exception:
                pass

            samples.append({
                "filename": p.name,
                "filepath": str(p.resolve()),
                "confidence_estimate": conf_est,
                "timestamp_utc": p.stat().st_mtime
            })
        return samples

    def _sample_path(self, filename: str) -> Path | None:
        if Path(filename).name != filename or Path(filename).suffix.lower() not in {".jpg", ".png"}:
            return None
        path = self.queue_dir / filename
        return path if path.resolve().is_relative_to(self.queue_dir.resolve()) else None

    def read_queued_sample(self, filename: str) -> bytes | None:
        with self._lock:
            path = self._sample_path(filename)
            try:
                return path.read_bytes() if path else None
            except (FileNotFoundError, IsADirectoryError):
                return None

    def review_sample(
        self, filename: str, action: str, verified_class: Optional[str] = None,
        verified_bbox: Optional[tuple[float, float, float, float]] = None,
    ) -> Dict:
        """Save a review draft or a human-verified detection annotation."""
        with self._lock:
            path = self._sample_path(filename)
            if path is None:
                return {"status": "error", "message": "Invalid active learning sample filename."}
            return self._review_sample(path, action, verified_class, verified_bbox)

    def _review_sample(
        self, src: Path, action: str, verified_class: Optional[str],
        verified_bbox: Optional[tuple[float, float, float, float]],
    ) -> Dict:
        filename = src.name
        if not src.is_file():
            return {"status": "error", "message": f"Sample {filename} not found in queue."}

        if action == "discard":
            src.unlink()
            return {
                "status": "success",
                "action": "discard",
                "filename": filename,
                "remaining_queue_size": len(list(self.queue_dir.glob("*.jpg"))),
            }
        if action not in {"approve", "relabel"}:
            return {"status": "error", "message": f"Unsupported action '{action}'. Use 'approve', 'relabel', or 'discard'."}

        if verified_bbox is not None:
            if verified_class not in DEFECT_CLASSES:
                return {"status": "error", "message": "A bounding box requires a supported FactoryEye defect class."}
            frame = cv2.imread(str(src))
            if frame is None:
                return {"status": "error", "message": "Could not decode the sample image."}
            height, width = frame.shape[:2]
            x1, y1, x2, y2 = verified_bbox
            if not (all(map(math.isfinite, verified_bbox)) and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                return {"status": "error", "message": "Verified bounding box must be inside the sample image."}
            annotation = (
                f"{DEFECT_CLASSES.index(verified_class)} {(x1 + x2) / (2 * width):.12g} "
                f"{(y1 + y2) / (2 * height):.12g} {(x2 - x1) / width:.12g} {(y2 - y1) / height:.12g}\n"
            )
        else:
            draft_class = " ".join((verified_class or "verified_defect").split())
            annotation = f"# Human-verified class: {draft_class}\n"

        curated_dir = self.queue_dir.parent / "curated_training_set"
        dst_img = curated_dir / "images" / filename
        dst_lbl = curated_dir / "labels" / (src.stem + ".txt")
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        if dst_img.exists() or dst_lbl.exists():
            return {"status": "error", "message": "A curated sample with that name already exists."}
        with dst_lbl.open("x", encoding="utf-8") as label:
            label.write(annotation)
        try:
            os.replace(src, dst_img)
        except OSError:
            dst_lbl.unlink(missing_ok=True)
            raise
        return {
            "status": "success",
            "action": action,
            "filename": filename,
            "promoted_to": str(dst_img),
            "verified_class": verified_class or "verified_defect",
            "ready_for_training": verified_bbox is not None,
            "remaining_queue_size": len(list(self.queue_dir.glob("*.jpg"))),
        }


drift_monitor = DataDriftMonitor()
