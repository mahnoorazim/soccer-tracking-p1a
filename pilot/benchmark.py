#!/usr/bin/env python3
"""Reproducible minimal causal soccer player tracking benchmark.

Runs pretrained YOLO + ByteTrack and YOLO + BoT-SORT on the same video.
Records *measured* tracking throughput, frame-processing times, and optionally
lag in a 25-FPS paced replay. It does NOT calculate HOTA/IDF1 without labels.
"""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True, help="Local .mp4/.mkv video file")
    p.add_argument("--model", default="yolo11n.pt", help="Ultralytics model name or path")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO model input image size")
    p.add_argument("--max-frames", type=int, default=750, help="Cap frames per tracker")
    p.add_argument("--input-fps", type=float, default=25.0, help="Expected live frame rate")
    p.add_argument("--simulate-live", action="store_true", help="Pace offline file frames to the input FPS and measure schedule-to-output lag")
    p.add_argument("--trackers", nargs="+", choices=["bytetrack", "botsort"], default=["bytetrack", "botsort"])
    p.add_argument("--save-video", action="store_true", help="Write annotated clips (excluded from inference timing)")
    p.add_argument("--outdir", type=Path, default=Path("baseline_results"))
    p.add_argument("--conf", type=float, default=0.20, help="Detector confidence threshold")
    p.add_argument("--device", default="auto", help="auto, cpu, or CUDA index e.g. 0")
    return p


def percentile(values, q):
    if not values:
        return None
    x = sorted(values)
    pos = (len(x) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(x) - 1)
    return round(x[lo] + (x[hi] - x[lo]) * (pos - lo), 3)


def run_one(cfg, tracker, cv2, torch, YOLO, device):
    model = YOLO(cfg.model)  # Downloads pretrained model on the user's machine if needed.
    cap = cv2.VideoCapture(str(cfg.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot read video: {cfg.video}")
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Warm up only the detector.  Tracking begins with a completely fresh tracker state.
    ok, first = cap.read()
    if not ok:
        raise RuntimeError("Video contains no decodable frames")
    model.predict(first, imgsz=cfg.imgsz, device=device, conf=cfg.conf, classes=[0], verbose=False)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    video_writer = None
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    if cfg.save_video:
        path = cfg.outdir / f"{tracker}_annotated.mp4"
        video_writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), cfg.input_fps, (width, height))
        if not video_writer.isOpened():
            raise RuntimeError(f"Could not open output video writer: {path}")
    timings = []
    delivered_lag = []
    unique_ids = set()
    detections = 0
    n = 0
    mot_path = cfg.outdir / f"{tracker}_mot_predictions.csv"
    t_start = time.perf_counter()
    with open(mot_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        while n < cfg.max_frames:
            # This scheduling represents an offline video replay, not live capture timestamp measurement.
            expected_arrival = t_start + n / cfg.input_fps
            if cfg.simulate_live:
                delay = expected_arrival - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            t_begin = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            result = model.track(
                frame, persist=True, tracker=f"{tracker}.yaml",
                imgsz=cfg.imgsz, device=device, conf=cfg.conf,
                classes=[0], verbose=False,
            )[0]
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t_finished = time.perf_counter()
            timings.append((t_finished - t_begin) * 1000)
            if cfg.simulate_live:
                delivered_lag.append(max(0.0, (t_finished - expected_arrival) * 1000))
            if result.boxes is not None and result.boxes.id is not None:
                ids = result.boxes.id.int().cpu().tolist()
                xywh = result.boxes.xywh.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()
                for idx, (x, y, w, h), score in zip(ids, xywh, scores):
                    unique_ids.add(int(idx))
                    detections += 1
                    writer.writerow([n + 1, idx, x - w / 2, y - h / 2, w, h, score, -1, -1, -1])
            if video_writer is not None:
                video_writer.write(result.plot())
            n += 1
    elapsed = time.perf_counter() - t_start
    cap.release()
    if video_writer is not None:
        video_writer.release()
    if n == 0:
        raise RuntimeError("No frames processed")
    device_name = (torch.cuda.get_device_name(0) if device != "cpu" and torch.cuda.is_available() else "CPU")
    return {
        "tracker": tracker,
        "model": cfg.model,
        "device": device_name,
        "video": str(cfg.video),
        "source_fps": source_fps,
        "input_fps_target": cfg.input_fps,
        "width": width,
        "height": height,
        "imgsz": cfg.imgsz,
        "frames": n,
        "wall_fps": round(n / elapsed, 3),
        "processing_fps_excluding_pacing": round(n / (sum(timings) / 1000), 3),
        "processing_ms_p50": percentile(timings, 50),
        "processing_ms_p95": percentile(timings, 95),
        "processing_ms_mean": round(statistics.mean(timings), 3),
        "replay_delivery_lag_ms_p95": percentile(delivered_lag, 95),
        "target_25fps_compute_met": (n / (sum(timings) / 1000) >= cfg.input_fps),
        "target_250ms_replay_lag_met": (percentile(delivered_lag, 95) <= 250 if delivered_lag else None),
        "simulated_live": cfg.simulate_live,
        "tracked_boxes_total": detections,
        "unique_track_ids_observed_not_identity_accuracy": len(unique_ids),
        "peak_cuda_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2) if device != "cpu" and torch.cuda.is_available() else None,
        "HOTA": "Not measured: ground-truth tracking labels required",
        "IDF1": "Not measured: ground-truth tracking labels required",
        "pitch_coordinates": "Not implemented in this detection/tracking baseline",
        "replay_filter": "Not implemented in this detection/tracking baseline",
    }


def main():
    cfg = args_parser().parse_args()
    if not cfg.video.is_file():
        sys.exit(f"Video not found: {cfg.video}")
    try:
        import cv2
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        sys.exit(f"Missing dependency: {e}. Install with: pip install -r requirements.txt")
    device = ("0" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device
    print(f"Device: {device}. Video: {cfg.video}. Model: {cfg.model}", flush=True)
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    records = []
    for tracker in cfg.trackers:
        print(f"Running YOLO + {tracker}...", flush=True)
        record = run_one(cfg, tracker, cv2, torch, YOLO, device)
        records.append(record)
        print(json.dumps(record, indent=2), flush=True)
    with open(cfg.outdir / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    with open(cfg.outdir / "baseline_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    print(f"Saved results in {cfg.outdir.resolve()}")


if __name__ == "__main__":
    main()
