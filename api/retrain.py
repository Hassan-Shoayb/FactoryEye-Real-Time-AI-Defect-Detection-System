from copy import deepcopy
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
from uuid import uuid4

from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS

from api.canary import canary_router
from api.config import BASE_DIR, CONFIDENCE_THRESHOLD, DEFECT_CLASSES
from scripts.model_gate import file_digest, load_boxes, load_dataset, run_model_gate, validate_holdout

logger = logging.getLogger("factoryeye.retrain")

CURATED_DIR = BASE_DIR / "data" / "curated_training_set"
RUNS_DIR = BASE_DIR / "training" / "runs" / "retrain"
DEFAULT_DATA = BASE_DIR / "data" / "processed" / "data.yaml"


class RetrainingBusyError(RuntimeError):
    """Another real retraining job is still active."""


class ContinuousRetrainingOrchestrator:
    """Train a candidate, evaluate the release gate, and install passing weights."""

    def __init__(self, curated_dir: Path = CURATED_DIR, runs_dir: Path = RUNS_DIR):
        self._lock = threading.RLock()
        self._training_lock = threading.Lock()
        self.jobs: dict[str, dict[str, Any]] = {}
        self.curated_dir = curated_dir
        self.runs_dir = runs_dir.resolve()

    def _curated_samples(self) -> tuple[list[Path], list[Path], list[tuple]]:
        images = sorted(
            path for path in (self.curated_dir / "images").glob("*")
            if path.is_file() and path.suffix.lstrip(".").lower() in IMG_FORMATS
        )
        labels = sorted((self.curated_dir / "labels").glob("*.txt"))
        samples = []
        for image in images:
            label = self.curated_dir / "labels" / (image.stem + ".txt")
            try:
                boxes = load_boxes(label, len(DEFECT_CLASSES))
            except ValueError as error:
                logger.warning("Skipping curated image %s: %s", image.name, error)
                continue
            if boxes:
                samples.append((image, label, boxes))
        return images, labels, samples

    def get_curated_summary(self) -> dict[str, Any]:
        images, labels, samples = self._curated_samples()
        class_counts: dict[str, int] = {}
        for _, _, boxes in samples:
            for class_id, _ in boxes:
                name = DEFECT_CLASSES[class_id]
                class_counts[name] = class_counts.get(name, 0) + 1
        return {
            "total_curated_images": len(images),
            "total_curated_labels": len(labels),
            "class_distribution": class_counts,
            "ready_for_retraining": bool(samples),
        }

    def trigger_retraining_job(
        self, epochs: int = 30, batch_size: int = 16, base_model: str | None = None,
        auto_mount_canary: bool = True, canary_split_percent: float = 20.0,
        sla_max_latency_ms: float = 30.0, dry_run: bool = False,
    ) -> str:
        if not dry_run and not self._training_lock.acquire(blocking=False):
            raise RetrainingBusyError("A retraining job is already running.")
        job_id = f"retrain_{uuid4().hex}"
        started_at = time.time()
        release_context = None if dry_run else canary_router.get_release_context()
        with self._lock:
            self.jobs[job_id] = {
                "job_id": job_id, "status": "PENDING", "progress_percent": 0.0,
                "started_at": started_at, "completed_at": None, "duration_sec": 0.0,
                "epochs_total": epochs, "current_epoch": 0, "curated_samples_used": 0,
                "map50": None, "gate_passed": None, "candidate_weights_path": None,
                "canary_mounted": False, "dry_run": dry_run, "message": "Retraining job queued.",
                "logs": [],
            }
        try:
            threading.Thread(
                target=self._run_job,
                args=(job_id, epochs, batch_size, base_model, auto_mount_canary,
                      canary_split_percent, sla_max_latency_ms, dry_run, release_context),
                daemon=True,
            ).start()
        except Exception:
            if not dry_run:
                self._training_lock.release()
            with self._lock:
                del self.jobs[job_id]
            raise
        return job_id

    def _update(self, job_id: str, message: str | None = None, **fields: Any) -> None:
        with self._lock:
            job = self.jobs[job_id]
            job.update(fields)
            if message:
                job["message"] = message
                job["logs"].append(f"[{time.strftime('%H:%M:%S')}] {message}")
                logger.info("%s %s", job_id, message)

    def _terminal(self, job_id: str, status: str, message: str) -> None:
        now = time.time()
        with self._lock:
            self._update(job_id, status=status, message=message, completed_at=now,
                         duration_sec=round(now - self.jobs[job_id]["started_at"], 2))

    def _prepare_dataset(self, directory: Path) -> tuple[Path, int]:
        config = Path(os.getenv("FACTORYEYE_RETRAIN_DATA", str(DEFAULT_DATA)))
        dataset = load_dataset(config)
        if dataset.names != tuple(DEFECT_CLASSES):
            raise ValueError("Retraining dataset must use the configured FactoryEye class IDs.")
        _, _, samples = self._curated_samples()
        if not samples:
            raise ValueError("No curated samples have valid, human-reviewed FactoryEye bounding boxes.")
        image_dir = directory / "curated" / "images"
        label_dir = directory / "curated" / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for index, (image, label, _) in enumerate(samples):
            destination_image = image_dir / f"{index}{image.suffix}"
            shutil.copy2(image, destination_image)
            shutil.copy2(label, label_dir / f"{index}.txt")
            dataset.splits["train"].append(destination_image)
        validate_holdout(dataset)
        return dataset.write(directory / "dataset"), len(samples)

    def _run_job(
        self, job_id: str, epochs: int, batch_size: int, base_model: str | None,
        auto_mount_canary: bool, canary_split_percent: float, sla_max_latency_ms: float, dry_run: bool,
        release_context,
    ) -> None:
        try:
            if dry_run:
                self._update(job_id, progress_percent=100.0)
                self._terminal(job_id, "COMPLETED", "Dry run completed. No weights or gate measurements were produced.")
                return

            champion, release_revision = release_context
            champion_path = Path(champion.model_path).resolve()
            champion_digest = champion.model_sha256
            if not champion.model_loaded or not champion_digest or file_digest(champion_path) != champion_digest:
                raise ValueError("A verified, unchanged champion checkpoint is required for retraining.")

            trusted_base = Path(os.getenv("FACTORYEYE_RETRAIN_BASE_MODEL", str(champion_path))).resolve()
            base_path = Path(base_model).resolve() if base_model else trusted_base
            if base_path not in {trusted_base, champion_path}:
                raise ValueError("Training may use only the active champion or a server-configured base checkpoint.")
            if base_path.suffix != ".pt" or not base_path.is_file():
                raise ValueError("Configure a local .pt base checkpoint for fine-tuning.")

            self._update(job_id, status="DATASET_PREP", progress_percent=10.0,
                         message="Preparing reviewed annotations and validating the held-out test split.")
            run_dir = self.runs_dir / job_id
            dataset_path, count = self._prepare_dataset(run_dir)

            self._update(job_id, status="TRAINING", progress_percent=20.0, curated_samples_used=count,
                         message=f"Training candidate with {count} reviewed samples added to the training split.")
            model = YOLO(str(base_path), task="detect")

            def on_epoch_end(trainer: Any) -> None:
                epoch = trainer.epoch + 1
                self._update(job_id, current_epoch=epoch, progress_percent=20.0 + 60.0 * epoch / epochs)

            model.add_callback("on_train_epoch_end", on_epoch_end)
            model.train(
                data=str(dataset_path), epochs=epochs, batch=batch_size, imgsz=640,
                device=os.getenv("FACTORYEYE_RETRAIN_DEVICE", str(champion.device)),
                project=str(run_dir), name="fit", exist_ok=True, workers=0, plots=False,
            )
            candidate_path = run_dir / "fit" / "weights" / "best.pt"
            if not candidate_path.is_file():
                raise ValueError("Training finished without generating candidate weights.")
            candidate_digest = file_digest(candidate_path)
            del model

            self._update(job_id, status="GATE_EVALUATION", progress_percent=85.0,
                         message="Comparing the candidate and champion on the same held-out images.")
            result = run_model_gate(champion_path, candidate_path, dataset_path,
                                    max_latency_ms=sla_max_latency_ms, device=champion.device,
                                    confidence=CONFIDENCE_THRESHOLD)
            if (file_digest(champion_path) != champion_digest or canary_router.get_champion() is not champion
                    or file_digest(candidate_path) != candidate_digest):
                raise ValueError("Checkpoint changed during evaluation. Run a new retraining job.")
            self._update(
                job_id, map50=result.candidate.map50, gate_passed=result.passed,
                candidate_weights_path=str(candidate_path), candidate_p95_ms=result.candidate.p95_ms,
                champion_map50_95=result.champion.map50_95, candidate_map50_95=result.candidate.map50_95,
                candidate_recall=result.candidate.recall, champion_recall=result.champion.recall,
                candidate_per_class_recall=result.candidate.per_class_recall,
                champion_per_class_recall=result.champion.per_class_recall,
                candidate_clean_frame_detection_rate=result.candidate.clean_frame_detection_rate,
                champion_clean_frame_detection_rate=result.champion.clean_frame_detection_rate,
            )
            report = self.get_job_status(job_id)
            report.update(champion_sha256=champion_digest, candidate_sha256=candidate_digest,
                          evaluation=asdict(result), max_latency_ms=sla_max_latency_ms,
                          confidence=CONFIDENCE_THRESHOLD)
            (run_dir / "gate-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

            if not result.passed:
                self._terminal(job_id, "FAILED", "Candidate failed the model gate. " + " ".join(result.failures))
                return

            if auto_mount_canary:
                self._update(job_id, status="CANARY_MOUNT", progress_percent=95.0,
                             message="Installing the evaluated candidate checkpoint.")
                canary_router.install_candidate(
                    str(candidate_path), f"Retrained-{job_id}", canary_split_percent, str(champion_path),
                    expected_candidate_sha256=candidate_digest,
                    expected_revision=release_revision,
                )
                self._update(job_id, canary_mounted=True)
            self._update(job_id, progress_percent=100.0)
            self._terminal(job_id, "COMPLETED", "Candidate passed the model gate.")
        except Exception as error:
            logger.exception("Retraining job %s failed", job_id)
            self._terminal(job_id, "FAILED", str(error))
        finally:
            if not dry_run:
                self._training_lock.release()

    def get_job_status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return deepcopy(self.jobs.get(job_id))

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return deepcopy(list(self.jobs.values()))


retraining_orchestrator = ContinuousRetrainingOrchestrator()
