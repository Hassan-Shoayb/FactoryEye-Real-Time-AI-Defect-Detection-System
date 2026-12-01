from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from api.config import DEFECT_CLASSES
from api.drift import DataDriftMonitor
from api.retrain import ContinuousRetrainingOrchestrator
from scripts.model_gate import (
    DetectionDataset, GateResult, ModelMeasurements, file_digest,
    load_dataset, run_model_gate, validate_holdout,
)


def write_image(path: Path, shade: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((80, 100, 3), shade, dtype=np.uint8))
    return path


def write_split(root: Path, names: tuple[str, ...]) -> Path:
    train = write_image(root / "images" / "train" / "train.jpg", 0)
    val = write_image(root / "images" / "val" / "val.jpg", 20)
    test = write_image(root / "images" / "test" / "test.jpg", 40)
    label = root / "labels" / "test" / "test.txt"
    label.parent.mkdir(parents=True)
    label.write_text("".join(f"{index} 0.5 0.5 0.4 0.4\n" for index, _ in enumerate(names)), encoding="utf-8")
    return DetectionDataset(names, {"train": [train], "val": [val], "test": [test]}).write(root / "definition")


class RetrainingGateTests(unittest.TestCase):
    def test_drift_counts_concurrent_detections_and_queues_one_copy_per_frame(self):
        with TemporaryDirectory() as directory:
            monitor = DataDriftMonitor(queue_dir=Path(directory))
            frame = np.full((20, 20, 3), 100, dtype=np.uint8)
            detections = [{"confidence": 0.40}, {"confidence": 0.45}]

            def capture(_: int):
                monitor.analyze_predictions(frame, detections)
                return monitor.get_stats()

            with ThreadPoolExecutor(max_workers=4) as workers:
                list(workers.map(capture, range(8)))
            self.assertEqual(monitor.get_stats()["samples_in_window"], 16)
            samples = monitor.get_queued_samples()
            self.assertEqual(len(samples), 8)
            self.assertTrue(monitor.read_queued_sample(samples[0]["filename"]).startswith(b"\xff\xd8"))
            monitor.review_sample(samples[0]["filename"], "discard")
            self.assertIsNone(monitor.read_queued_sample(samples[0]["filename"]))

    def test_review_records_normalized_box_and_excludes_class_only_drafts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = root / "active_learning_queue"
            monitor = DataDriftMonitor(queue_dir=queue)
            write_image(queue / "draft.jpg", 10)
            write_image(queue / "verified.jpg", 11)
            draft = monitor.review_sample("draft.jpg", "approve", "scratches")
            self.assertFalse(draft["ready_for_training"])
            bad = monitor.review_sample("verified.jpg", "approve", "scratches", (20, 10, 120, 50))
            self.assertEqual(bad["status"], "error")
            verified = monitor.review_sample("verified.jpg", "approve", "scratches", (20, 10, 60, 50))
            self.assertTrue(verified["ready_for_training"])
            curated = root / "curated_training_set"
            self.assertEqual((curated / "labels" / "verified.txt").read_text(), "5 0.4 0.375 0.4 0.5\n")
            summary = ContinuousRetrainingOrchestrator(curated_dir=curated).get_curated_summary()
            self.assertEqual(summary["total_curated_images"], 2)
            self.assertEqual(summary["class_distribution"], {"scratches": 1})

    def test_holdout_rejects_training_copy_with_another_filename(self):
        with TemporaryDirectory() as directory:
            dataset = load_dataset(write_split(Path(directory), ("scratches",)))
            train = dataset.splits["train"][0]
            train.write_bytes(dataset.splits["test"][0].read_bytes())
            with self.assertRaisesRegex(ValueError, "overlap"):
                validate_holdout(dataset)

    def test_holdout_distinguishes_missing_labels_from_reviewed_clean_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = load_dataset(write_split(root, ("scratches",)))
            clean = write_image(root / "images" / "test" / "clean.jpg", 55)
            dataset.splits["test"].append(clean)
            with self.assertRaisesRegex(ValueError, "Held-out label is missing"):
                validate_holdout(dataset)

            (root / "labels" / "test" / "clean.txt").touch()
            self.assertEqual(validate_holdout(dataset)[clean], [])

    def test_gate_rejects_per_class_recall_regression_and_latency(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = write_split(root, ("scratches",))
            champion, candidate = root / "champion.pt", root / "candidate.pt"
            champion.write_bytes(b"champion")
            candidate.write_bytes(b"candidate")
            measured = [
                ModelMeasurements(0.90, 0.70, 10.0, 0.9, {"scratches": 0.9}, 0.05),
                ModelMeasurements(0.90, 0.70, 50.0, 0.6, {"scratches": 0.6}, 0.20),
            ]
            with patch("scripts.model_gate.measure_model", side_effect=measured) as measure:
                result = run_model_gate(champion, candidate, dataset, max_latency_ms=30.0, confidence=0.40)
            self.assertFalse(result.passed)
            self.assertTrue(any("scratches" in failure for failure in result.failures))
            self.assertTrue(any("latency" in failure for failure in result.failures))
            self.assertTrue(any("clean-frame" in failure for failure in result.failures))
            first, second = (call.args for call in measure.call_args_list)
            self.assertEqual(first[1:], second[1:])
            self.assertEqual(first[-2], 0.40)

    def test_model_gate_cli_returns_failure_for_missing_checkpoint(self):
        repo = Path(__file__).resolve().parents[1]
        command = [
            sys.executable, str(repo / "scripts" / "model_gate.py"), "--champion", "missing.pt",
            "--challenger", "candidate.pt", "--data", "data.yaml",
        ]
        with TemporaryDirectory() as directory:
            result = subprocess.run(command, cwd=directory, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Model checkpoint is missing", result.stdout)

    def test_dry_run_skips_model_and_promotion(self):
        with TemporaryDirectory() as directory:
            orchestrator = ContinuousRetrainingOrchestrator(runs_dir=Path(directory))
            with patch("api.retrain.canary_router") as router:
                job = orchestrator.trigger_retraining_job(dry_run=True)
                result = self.wait_for(orchestrator, job)
                router.get_champion.assert_not_called()
                router.install_candidate.assert_not_called()
            self.assertEqual(result["status"], "COMPLETED")
            self.assertTrue(result["dry_run"])
            self.assertIsNone(result["gate_passed"])
            self.assertIsNone(result["map50"])
            self.assertIsNone(result["candidate_weights_path"])

    def test_successful_job_installs_distinct_weights_with_evaluated_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            data = write_split(root, tuple(DEFECT_CLASSES))
            champion = root / "champion.pt"
            champion.write_bytes(b"local champion")
            queue = root / "active_learning_queue"
            monitor = DataDriftMonitor(queue_dir=queue)
            write_image(queue / "approved.jpg", 90)
            monitor.review_sample("approved.jpg", "approve", "scratches", (20, 10, 60, 50))
            orchestrator = ContinuousRetrainingOrchestrator(root / "curated_training_set", root / "runs")
            measurement = ModelMeasurements(0.90, 0.70, 9.0, 0.9, dict.fromkeys(DEFECT_CLASSES, 0.9))

            def fake_train(**options):
                weights = Path(options["project"]) / options["name"] / "weights"
                weights.mkdir(parents=True)
                (weights / "best.pt").write_bytes(b"trained candidate")

            with (
                patch.dict("os.environ", {"FACTORYEYE_RETRAIN_DATA": str(data)}),
                patch("api.retrain.canary_router") as router,
                patch("api.retrain.YOLO") as yolo,
                patch("api.retrain.run_model_gate", return_value=GateResult(measurement, measurement, ())) as gate,
            ):
                router.get_champion.return_value = SimpleNamespace(
                    model_path=str(champion), model_loaded=True, model_sha256=file_digest(champion), device="cpu",
                )
                router.get_release_context.return_value = (router.get_champion.return_value, 0)
                yolo.return_value.train.side_effect = fake_train
                result = self.wait_for(orchestrator, orchestrator.trigger_retraining_job(epochs=1))
                self.assertEqual(result["status"], "COMPLETED", result)
                candidate = Path(result["candidate_weights_path"])
                router.install_candidate.assert_called_once_with(
                    str(candidate), f"Retrained-{result['job_id']}", 20.0, str(champion),
                    expected_candidate_sha256=file_digest(candidate),
                    expected_revision=0,
                )
                self.assertEqual(gate.call_args.args[:2], (champion, candidate))
                prepared = load_dataset(gate.call_args.args[2])
                self.assertEqual(len(prepared.splits["train"]), 2)
                self.assertEqual(len(prepared.splits["test"]), 1)
                self.assertTrue(result["canary_mounted"])
                report = json.loads((root / "runs" / result["job_id"] / "gate-report.json").read_text())
                self.assertEqual(report["candidate_sha256"], file_digest(candidate))

    def wait_for(self, orchestrator, job):
        for _ in range(150):
            result = orchestrator.get_job_status(job)
            if result["status"] in {"COMPLETED", "FAILED"}:
                return result
            time.sleep(0.01)
        self.fail(f"Retraining job did not finish: {result}")


if __name__ == "__main__":
    unittest.main()
