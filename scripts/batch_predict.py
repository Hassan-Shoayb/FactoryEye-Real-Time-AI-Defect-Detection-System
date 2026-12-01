#!/usr/bin/env python3
"""
FactoryEye — High-Throughput Offline Batch Prediction CLI
Processes folders of inspection images/videos, exports JSON metrics and annotated frames.
"""
import argparse
import sys
import time
import json
from pathlib import Path
import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.config import CONFIDENCE_THRESHOLD, MODEL_PATH
from api.inference import ModelUnavailableError, YOLOInferenceEngine, engine

def run_batch_inference(input_dir: str, output_dir: str, weights: str, conf: float = CONFIDENCE_THRESHOLD):
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    weights_path = Path(weights)
    model = engine if weights_path.resolve() == Path(MODEL_PATH).resolve() else YOLOInferenceEngine(str(weights_path))
    if not model.model_loaded:
        raise ModelUnavailableError(f"Inspection checkpoint is unavailable: {weights_path}")
    annotated_dir = out_path / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    print("═" * 65)
    print("         FACTORYEYE OFFLINE BATCH INFERENCE PROCESSOR             ")
    print("═" * 65)
    print(f" • Input Directory:   {in_path.resolve()}")
    print(f" • Output Directory:  {out_path.resolve()}")
    print(f" • Model Weights:     {weights_path.resolve()}")
    print(f" • Confidence Gate:   {conf}")
    print("═" * 65)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = [p for p in in_path.rglob("*") if p.suffix.lower() in image_extensions]

    if not image_files:
        print(f"⚠️ No image files found in {in_path}")
        return

    summary = {
        "timestamp_utc": time.time(),
        "total_images": len(image_files),
        "defective_images": 0,
        "clean_images": 0,
        "total_defects": 0,
        "model_sha256": model.model_sha256,
        "total_inference_ms": 0.0,
        "results": []
    }

    print(f"\nProcessing {len(image_files)} images...")
    t0 = time.perf_counter()

    for idx, img_path in enumerate(image_files, 1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        annotated_frame, boxes, inf_ms = model.run_inference(frame, conf)
        summary["total_inference_ms"] += inf_ms
        detections = [box.model_dump() for box in boxes]

        defect_count = len(detections)
        summary["total_defects"] += defect_count
        if defect_count > 0:
            summary["defective_images"] += 1
        else:
            summary["clean_images"] += 1

        # Save annotated image
        out_img_path = annotated_dir / f"annotated_{img_path.name}"
        cv2.imwrite(str(out_img_path), annotated_frame)

        summary["results"].append({
            "filename": img_path.name,
            "defect_count": defect_count,
            "inference_ms": inf_ms,
            "detections": detections
        })

        print(f" [{idx:03d}/{len(image_files):03d}] {img_path.name:<24} -> Defects: {defect_count} ({inf_ms} ms)")

    total_duration_sec = round(time.perf_counter() - t0, 2)
    summary["total_duration_sec"] = total_duration_sec
    summary["mean_inference_ms"] = round(summary["total_inference_ms"] / len(image_files), 2)
    summary["defect_rate_percent"] = round((summary["defective_images"] / len(image_files)) * 100, 2)

    # Save JSON report
    report_file = out_path / "batch_inspection_report.json"
    with open(report_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "═" * 65)
    print("                     BATCH RUN COMPLETED                          ")
    print("═" * 65)
    print(f"  • Total Processed:    {summary['total_images']} images in {total_duration_sec}s")
    print(f"  • Defect Rate:        {summary['defect_rate_percent']}% ({summary['defective_images']} defective)")
    print(f"  • Mean Latency:       {summary['mean_inference_ms']} ms/image")
    print(f"  • JSON Report Saved:  {report_file}")
    print(f"  • Annotated Images:   {annotated_dir}")
    print("═" * 65)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="data/samples", help="Input directory")
    parser.add_argument("--output-dir", default="data/batch_results", help="Output directory")
    parser.add_argument("--weights", default=MODEL_PATH, help="Weights path")
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD, help="Confidence threshold")
    args = parser.parse_args()

    try:
        run_batch_inference(args.input_dir, args.output_dir, args.weights, args.conf)
    except ModelUnavailableError as exc:
        parser.exit(1, f"{exc}\n")
