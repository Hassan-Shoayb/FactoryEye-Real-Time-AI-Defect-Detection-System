#!/usr/bin/env python3
"""Compare two local detection checkpoints against a held-out YOLO test split."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.utils import IMG_FORMATS, img2label_paths
import yaml


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def class_names(names: dict | list) -> tuple[str, ...]:
    if isinstance(names, list):
        return tuple(names)
    return tuple(dict(sorted((int(key), value) for key, value in names.items())).values())


@dataclass
class DetectionDataset:
    names: tuple[str, ...]
    splits: dict[str, list[Path]]

    def write(self, directory: Path) -> Path:
        directory = directory.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        config = {"path": str(directory), "names": list(self.names)}
        for split, images in self.splits.items():
            manifest = directory / f"{split}.txt"
            manifest.write_text("\n".join(str(image) for image in images) + "\n", encoding="utf-8")
            config[split] = str(manifest)
        config_path = directory / "dataset.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return config_path


def load_dataset(path: Path) -> DetectionDataset:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Dataset YAML is missing: {path}")
    contents = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(contents, dict) or not isinstance(contents.get("names"), (list, dict)):
        raise ValueError("Dataset YAML must define an ordered detection class taxonomy.")
    root = path.parent / contents.get("path", ".")
    names = class_names(contents["names"])
    if not names or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Dataset class names must be nonempty and unique.")
    if isinstance(contents["names"], dict) and sorted(map(int, contents["names"])) != list(range(len(names))):
        raise ValueError("Dataset class IDs must start at zero and be consecutive.")

    splits = {}
    for split in ("train", "val", "test"):
        configured_paths = contents.get(split)
        if isinstance(configured_paths, str):
            configured_paths = [configured_paths]
        if not configured_paths:
            raise ValueError(f"Dataset YAML must declare a nonempty {split} split.")
        images = []
        for configured_path in configured_paths:
            source = (root / configured_path).resolve()
            if source.is_dir():
                images.extend(image.resolve() for image in source.rglob("*")
                              if image.is_file() and image.suffix.lstrip(".").lower() in IMG_FORMATS)
            elif source.is_file() and source.suffix == ".txt":
                images.extend(
                    (source.parent / line.strip()).resolve()
                    for line in source.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            else:
                raise ValueError(f"Dataset {split} split is missing: {source}")
        splits[split] = sorted(set(images))
        if not splits[split] or any(not image.is_file() for image in splits[split]):
            raise ValueError(f"Dataset {split} split is empty or has missing images.")
    return DetectionDataset(names, splits)


def load_boxes(label_path: Path, class_count: int) -> list[tuple[int, list[float]]]:
    """Read YOLO class IDs and normalized center/size coordinates."""
    if not label_path.is_file():
        return []
    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        try:
            class_id, *coordinates = line.split()
            class_id = int(class_id)
            x, y, width, height = map(float, coordinates)
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO box in {label_path}") from exc
        if not (0 <= class_id < class_count and all(math.isfinite(value) for value in (x, y, width, height))
                and width > 0 and height > 0 and 0 <= x <= 1 and 0 <= y <= 1 and width <= 1 and height <= 1):
            raise ValueError(f"Invalid YOLO box in {label_path}")
        boxes.append((class_id, [x - width / 2, y - height / 2, x + width / 2, y + height / 2]))
    return boxes


def validate_holdout(dataset: DetectionDataset) -> dict[Path, list[tuple[int, list[float]]]]:
    test_images = dataset.splits["test"]
    used_digests = {file_digest(image) for image in dataset.splits["train"] + dataset.splits["val"]}
    test_digests = {file_digest(image) for image in test_images}
    if used_digests & test_digests:
        raise ValueError("Held-out test images overlap with train or validation images.")
    if len(test_digests) != len(test_images):
        raise ValueError("Held-out test images contain duplicate content.")

    label_paths = [Path(path) for path in img2label_paths([str(image) for image in test_images])]
    missing_labels = [path for path in label_paths if not path.is_file()]
    if missing_labels:
        raise ValueError(f"Held-out label is missing: {missing_labels[0]}. Use an empty label file for a reviewed clean frame.")
    annotations = {
        image: load_boxes(label_path, len(dataset.names))
        for image, label_path in zip(test_images, label_paths)
    }
    classes_seen = {class_id for boxes in annotations.values() for class_id, _ in boxes}
    missing = [name for class_id, name in enumerate(dataset.names) if class_id not in classes_seen]
    if missing:
        raise ValueError("Held-out test split needs labeled examples for " + ", ".join(missing))
    return annotations


@dataclass(frozen=True)
class ModelMeasurements:
    map50: float
    map50_95: float
    p95_ms: float
    recall: float
    per_class_recall: dict[str, float]
    clean_frame_detection_rate: float | None = None


@dataclass(frozen=True)
class GateResult:
    champion: ModelMeasurements
    candidate: ModelMeasurements
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


def iou(box: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    intersection = np.maximum(np.minimum(box[2:], eligible[:, 2:]) - np.maximum(box[:2], eligible[:, :2]), 0)
    overlap = intersection.prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (eligible[:, 2:] - eligible[:, :2]).prod(axis=1) - overlap
    return overlap / np.maximum(union, 1e-9)


def measure_model(path: Path, dataset_path: Path, names: tuple[str, ...], annotations: dict,
                  device: str, confidence: float, imgsz: int) -> ModelMeasurements:
    model = YOLO(str(path), task="detect")
    if class_names(model.names) != names:
        raise ValueError(f"Checkpoint classes do not match the dataset: {path}")
    validation = model.val(data=str(dataset_path), split="test", device=device, imgsz=imgsz,
                           batch=1, workers=0, plots=False, project=str(dataset_path.parent / "validation"),
                           verbose=False)
    ground_truth = Counter()
    matched = Counter()
    latencies = []
    clean_frames = {image for image, labels in annotations.items() if not labels}
    clean_detections = 0
    for image, labels in annotations.items():
        frame = cv2.imread(str(image))
        if frame is None:
            raise ValueError(f"Could not decode held-out frame: {image}")
        predict_options = {"device": device, "conf": confidence, "imgsz": imgsz, "verbose": False}
        if not latencies:
            for _ in range(5):
                model.predict(frame, **predict_options)
        started = time.perf_counter()
        predictions = model.predict(frame, **predict_options)[0].boxes.cpu()
        latencies.append((time.perf_counter() - started) * 1000)
        if image in clean_frames and len(predictions):
            clean_detections += 1

        ground_truth.update(class_id for class_id, _ in labels)
        remaining = list(labels)
        for index in np.argsort(-predictions.conf.numpy()):
            class_id = int(predictions.cls[index])
            eligible = [i for i, (target_class, _) in enumerate(remaining) if target_class == class_id]
            if not eligible:
                continue
            overlaps = iou(predictions.xyxyn[index].numpy(), np.array([remaining[i][1] for i in eligible]))
            best = int(np.argmax(overlaps))
            if overlaps[best] >= 0.50:
                matched[class_id] += 1
                remaining.pop(eligible[best])
    return ModelMeasurements(
        map50=float(validation.box.map50),
        map50_95=float(validation.box.map),
        p95_ms=float(np.percentile(latencies, 95)),
        recall=sum(matched.values()) / sum(ground_truth.values()),
        per_class_recall={name: matched[class_id] / ground_truth[class_id] for class_id, name in enumerate(names)},
        clean_frame_detection_rate=clean_detections / len(clean_frames) if clean_frames else None,
    )


def run_model_gate(champion: Path, candidate: Path, data: Path, *, max_latency_ms: float,
                   device: str = "cpu", confidence: float = 0.50, imgsz: int = 640,
                   min_map50: float = 0.70, max_regression: float = 0.02) -> GateResult:
    for checkpoint in (champion, candidate):
        if not checkpoint.is_file():
            raise ValueError(f"Model checkpoint is missing: {checkpoint}")
        if checkpoint.suffix not in {".pt", ".onnx"}:
            raise ValueError(f"Unsupported model checkpoint extension: {checkpoint.suffix}")
    if file_digest(champion) == file_digest(candidate):
        raise ValueError("Candidate and champion must be distinct checkpoint artifacts.")
    if not math.isfinite(max_latency_ms) or max_latency_ms <= 0:
        raise ValueError("The P95 latency budget must be positive and finite.")
    if not 0 < confidence <= 1 or imgsz <= 0 or not 0 <= min_map50 <= 1 or not 0 <= max_regression <= 1:
        raise ValueError("Confidence, image size, or gate threshold is out of range.")

    dataset = load_dataset(data)
    annotations = validate_holdout(dataset)
    with tempfile.TemporaryDirectory(prefix="factoryeye-gate-") as directory:
        dataset_path = dataset.write(Path(directory))
        baseline = measure_model(champion, dataset_path, dataset.names, annotations, device, confidence, imgsz)
        challenger = measure_model(candidate, dataset_path, dataset.names, annotations, device, confidence, imgsz)

    if not all(math.isfinite(value) for measurements in (baseline, challenger)
               for value in (measurements.map50, measurements.map50_95, measurements.p95_ms, measurements.recall)):
        raise ValueError("Model evaluation produced non-finite metrics.")
    failures = []
    # Allow for floating-point rounding at exact percentage-point thresholds.
    regression_limit = max_regression + 1e-12
    if challenger.map50 < min_map50:
        failures.append(f"Candidate mAP50 is below {min_map50:.2f}.")
    if baseline.map50_95 - challenger.map50_95 > regression_limit:
        failures.append("Candidate mAP50–95 regressed beyond its limit.")
    regressed = [name for name in dataset.names
                 if baseline.per_class_recall[name] - challenger.per_class_recall[name] > regression_limit]
    if regressed:
        failures.append("Candidate recall regressed for " + ", ".join(regressed) + ".")
    if (baseline.clean_frame_detection_rate is not None and challenger.clean_frame_detection_rate is not None
            and challenger.clean_frame_detection_rate - baseline.clean_frame_detection_rate > regression_limit):
        failures.append("Candidate produced more clean-frame detections than allowed.")
    if challenger.p95_ms > max_latency_ms:
        failures.append(f"Candidate P95 latency exceeds {max_latency_ms:.2f} ms.")
    return GateResult(baseline, challenger, tuple(failures))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Local YOLO dataset YAML with a held-out test split.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.50)
    parser.add_argument("--max-latency", type=float, default=30.0)
    parser.add_argument("--min-map50", type=float, default=0.70)
    parser.add_argument("--max-regression", type=float, default=0.02)
    args = parser.parse_args()

    try:
        result = run_model_gate(args.champion, args.challenger, args.data, device=args.device,
                                confidence=args.confidence, max_latency_ms=args.max_latency,
                                min_map50=args.min_map50, max_regression=args.max_regression)
    except Exception as error:
        print(f"Model gate failed: {error}")
        return 1

    for role, m in (("Champion", result.champion), ("Candidate", result.candidate)):
        print(f"{role}  mAP50 {m.map50:.4f}  mAP50–95 {m.map50_95:.4f}  Recall {m.recall:.4f}  P95 {m.p95_ms:.2f} ms")
        print("  Per-class recall  " + ", ".join(f"{name} {recall:.4f}" for name, recall in m.per_class_recall.items()))
        if m.clean_frame_detection_rate is not None:
            print(f"  Clean-frame detection rate  {m.clean_frame_detection_rate:.4f}")
    for failure in result.failures:
        print(failure)
    print("Model gate passed" if result.passed else "Model gate failed")
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
