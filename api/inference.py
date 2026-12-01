import cv2
import time
import base64
import hashlib
import logging
import threading
from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np
from ultralytics import YOLO

from api.config import MODEL_PATH, CONFIDENCE_THRESHOLD, DEVICE, DEFECT_CLASSES, MODEL_SHA256
from api.schemas import Detection

logger = logging.getLogger("factoryeye.inference")

CLASS_COLORS = {
    "crazing": (255, 100, 50),
    "inclusion": (50, 180, 255),
    "patches": (50, 220, 50),
    "pitted_surface": (220, 50, 220),
    "rolled-in_scale": (50, 220, 220),
    "scratches": (0, 0, 255)
}
DEFAULT_COLOR = (0, 165, 255)

class ModelUnavailableError(RuntimeError):
    """An inspection could not produce a usable model result."""

class YOLOInferenceEngine:
    """
    High-throughput YOLO Inference Engine supporting both native PyTorch (.pt)
    and hardware-optimized ONNX Runtime (.onnx) backends.
    """
    def __init__(self, model_path: str = MODEL_PATH, device: str = DEVICE,
                 expected_sha256: Optional[str] = None):
        self.model_path = model_path
        self.device = device
        self.model: Optional[YOLO] = None
        self.model_loaded = False
        self.backend_type = "ONNX Runtime" if Path(model_path).suffix.lower() == ".onnx" else "PyTorch"
        self.model_sha256: Optional[str] = None
        self.expected_sha256 = expected_sha256
        self._lock = threading.Lock()
        self.load_model()

    def load_model(self) -> None:
        with self._lock:
            self.model = None
            self.model_loaded = False
            self.model_sha256 = None
            try:
                path = Path(self.model_path).resolve(strict=True)
                if not path.is_file() or path.suffix.lower() not in {".pt", ".onnx"}:
                    raise ValueError("Inspection requires a local .pt or .onnx checkpoint")
                with path.open("rb") as checkpoint:
                    digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
                if self.expected_sha256 and digest != self.expected_sha256.lower():
                    raise ValueError("Checkpoint SHA-256 does not match MODEL_SHA256")

                model = YOLO(str(path), task="detect")
                results = model.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=self.device, verbose=False)
                expected_names = dict(enumerate(DEFECT_CLASSES))
                if model.names != expected_names or not results or results[0].boxes is None:
                    raise ValueError("Checkpoint must detect the configured FactoryEye defect classes")
                self.model_path = str(path)
                self.model = model
                self.model_sha256 = digest
                self.model_loaded = True
                logger.info("Loaded inspection checkpoint %s (sha256=%s)", path, digest)
            except Exception as exc:
                logger.error("Inspection checkpoint unavailable at %s: %s", self.model_path, exc)

    def decode_image_bytes(self, image_bytes: bytes) -> Optional[np.ndarray]:
        if not image_bytes:
            return None
        nparr = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    def decode_base64_frame(self, b64_str: str) -> Optional[np.ndarray]:
        try:
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_str)
            return self.decode_image_bytes(img_bytes)
        except Exception as e:
            logger.error(f"Base64 decode error: {e}")
            return None

    def encode_frame_to_base64(self, frame: np.ndarray, quality: int = 80) -> str:
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        b64_encoded = base64.b64encode(buffer).decode("utf-8")
        return f"data:image/jpeg;base64,{b64_encoded}"

    def run_inference(
        self,
        frame: np.ndarray,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        annotate: bool = True
    ) -> Tuple[np.ndarray, List[Detection], float]:
        with self._lock:
            if not self.model_loaded or self.model is None:
                raise ModelUnavailableError("Inspection model is unavailable")
            t0 = time.perf_counter()
            try:
                results = self.model.predict(frame, conf=conf_threshold, device=self.device, verbose=False)[0]
                if results.boxes is None:
                    raise ValueError("Detector returned no bounding-box result")
                names = self.model.names
            except Exception as exc:
                logger.exception("Inspection inference failed for %s", self.model_path)
                raise ModelUnavailableError("Inspection model failed to process the frame") from exc
            inference_ms = round((time.perf_counter() - t0) * 1000, 2)

        detections: List[Detection] = []
        annotated_frame = frame.copy() if annotate else frame

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = names[cls_id]

            detections.append(Detection(
                label=label,
                confidence=round(conf, 4),
                bbox=[x1, y1, x2, y2]
            ))

            if annotate:
                color = CLASS_COLORS.get(label, DEFAULT_COLOR)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                text = f"{label} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(annotated_frame, (x1, max(y1 - th - 6, 0)), (x1 + tw + 6, max(y1, th + 6)), color, -1)
                cv2.putText(annotated_frame, text, (x1 + 3, max(y1 - 4, th + 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        return annotated_frame, detections, inference_ms

engine = YOLOInferenceEngine(expected_sha256=MODEL_SHA256)
