"""Paced replay of 25 FPS SoccerNet JPEG sequences. Run from ~/soccer_tracking.
Python uses absolute scheduled arrival times. Late frames wait in order, with
no deliberate drops. Only frames selected by the configuration are decoded.
Latency ends after a per-frame JSON line is written and flushed locally.
No broadcast decoder, network, calibration, team labels or replay gate included.
"""
import argparse
import configparser
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np

CONFIG = {"B": ("yolo11n", 960, 1), "D": ("yolo11s", 640, 1), "E": ("yolo11n", 960, 2)}
DEFAULT = ["SNMOT-071", "SNMOT-112", "SNMOT-076", "SNMOT-105", "SNMOT-067"]
ROOT = Path("data/tracking/train")


def source(clip):
    folder = ROOT / clip
    ini = configparser.ConfigParser()
    ini.read(folder / "seqinfo.ini")
    s = ini["Sequence"]
    files = sorted((folder / s["imDir"]).glob("*"+s["imExt"]), key=lambda p: int(p.stem))
    if float(s["frameRate"]) != 25 or [int(p.stem) for p in files] != list(range(1, int(s["seqLength"])+1)):
        raise ValueError(f"{clip}: expected 25 FPS with consecutive frames from 1")
    return files, (int(s["imHeight"]), int(s["imWidth"]), 3)


def tracker(config, shape):
    import cv2
    import torch
    from ultralytics import YOLO
    name, size, _ = CONFIG[config]
    weights = Path("models") / (name + ".pt")
    if not weights.exists():
        raise FileNotFoundError(weights)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check your VM virtual environment.")
    model = YOLO(str(weights))
    # Warm up the detector without looking at any future frame or creating a track.
    blank = np.zeros(shape, dtype=np.uint8)
    for _ in range(5):
        model.predict(blank, imgsz=size, device=0, verbose=False)
    torch.cuda.synchronize()

    def infer(path):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode {path}")
        b = model.track(image, persist=True, tracker="bytetrack.yaml",
                        imgsz=size, conf=0.10, classes=[0], device=0, verbose=False)[0].boxes
        tracks = []
        if b.id is not None:
            for xyxy, tid, conf in zip(b.xyxy.cpu().tolist(), b.id.int().cpu().tolist(),
                                        b.conf.cpu().tolist()):
                tracks.append([tid, *xyxy, conf])
        torch.cuda.synchronize()
        return tracks
    return infer


def replay(files, stride, infer, stream, clock=time.perf_counter, sleep=time.sleep):
    rows = []
    start = clock()
    prev = start
    for i in range(0, len(files), stride):
        target = start + i/25
        wait = target - clock()
        if wait > 0:
            sleep(wait)
        began = clock()
        tracks = infer(files[i])
        stream.write(json.dumps({"frame": i+1, "video_s": i/25,
                                 "tracks_id_x1_y1_x2_y2_conf": tracks})+"\n")
        stream.flush()
        done = clock()
        rows.append(dict(frame=i+1, scheduled_s=i/25, output_s=done-start,
                         start_delay_ms=1000*(began-target), processing_ms=1000*(done-began),
                         latency_ms=1000*(done-target), gap_ms=1000*(done-prev),
                         people=len(tracks)))
        prev = done
    return rows


def summary(rows, duration):
    lag = np.array([r["latency_ms"] for r in rows])
    end = max(duration, rows[-1]["output_s"])
    times = np.array([r["output_s"] for r in rows])
    counts = np.histogram(times[times < math.floor(duration)], bins=np.arange(math.floor(duration)+1))[0]
    return dict(outputs=len(rows), rate_hz=round(len(rows)/end, 3),
                min_outputs_per_full_second=int(counts.min()) if len(counts) else None,
                start_delay_p95_ms=round(float(np.percentile([r["start_delay_ms"] for r in rows],95)),2),
                processing_p95_ms=round(float(np.percentile([r["processing_ms"] for r in rows],95)),2),
                p50_ms=round(float(np.median(lag)),2), p95_ms=round(float(np.percentile(lag,95)),2),
                max_ms=round(float(max(lag)),2), over_2s=int((lag>2000).sum()),
                max_gap_ms=round(max(r["gap_ms"] for r in rows[1:]),2) if len(rows)>1 else None)


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", choices=CONFIG, default="D")
    p.add_argument("--clips", nargs="+", default=DEFAULT)
    args = p.parse_args()
    if len(set(args.clips)) != len(args.clips):
        p.error("Use unique clips.")
    folder = Path("results") / datetime.now().strftime(f"paced_{args.config}_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print("Saving to",folder,flush=True)
    results = []
    for clip in args.clips:
        print("Starting",clip,flush=True)
        files, shape = source(clip)
        infer = tracker(args.config, shape)
        stride = CONFIG[args.config][2]
        with (folder / (clip+".jsonl")).open("w") as stream:
            rows = replay(files, stride, infer, stream)
        del infer
        save(folder / (clip+".csv"),rows)
        result = dict(clip=clip, config=args.config, skipped_by_design=len(files)-len(rows),
                      **summary(rows,len(files)/25))
        results.append(result)
        save(folder / "summary.csv", results)
        print(result,flush=True)
    print((folder / "summary.csv").read_text())
    print("Saved",folder / "summary.csv")


if __name__ == "__main__":
    main()
