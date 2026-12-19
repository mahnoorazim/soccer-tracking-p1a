"""Run from ~/soccer_tracking with python -u src/batch_tracking.py.
Requires the existing .venv, weights, training data and src/score_tracking.py.
Each run has its own folder. Pass --resume results/batch_... to continue.
"""
import argparse
import configparser
import csv
import json
import random
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path("data/tracking/train")
SCORER = Path("src/score_tracking.py")
CONFIGS = {"B": ("yolo11n", 960, 1), "D": ("yolo11s", 640, 1),
           "E": ("yolo11n", 960, 2)}
PILOT = "SNMOT-165"


def game(seq):
    text = (seq / "gameinfo.ini").read_text(encoding="utf-8-sig")
    match = re.search(r"(?im)^\s*gameID\s*=\s*([^\s;]+)", text)
    if not match:
        raise ValueError(f"Missing gameID in {seq}")
    return match[1]


def choose():
    rng = random.Random(5118)
    groups = {}
    pilot_game = game(ROOT / PILOT)
    for seq in sorted(ROOT.glob("SNMOT-*")):
        if not seq.is_dir():
            continue
        gid = game(seq)
        if gid != pilot_game:
            groups.setdefault(gid, []).append(seq.name)
    selected = []
    games = sorted(groups)
    rng.shuffle(games)

    for g in games:
        rng.shuffle(groups[g])

    while len(selected) < 5:
        added = False
        for g in games:
            if groups[g] and len(selected) < 5:
                selected.append(groups[g].pop())
                added = True
        if not added:
            break

    if len(selected) < 5:
        raise ValueError("Insufficient sequences available")

    return selected


def frames_for(seq):
    info = configparser.ConfigParser()
    info.read(seq / "seqinfo.ini")
    s = info["Sequence"]
    files = sorted((seq / s["imDir"]).glob("*" + s["imExt"]), key=lambda p: int(p.stem))
    if len(files) != int(s["seqLength"]) or float(s["frameRate"]) != 25:
        raise ValueError(f"Check frames and FPS in {seq}")
    if [int(p.stem) for p in files] != list(range(1, len(files)+1)):
        raise ValueError(f"Check image numbering in {seq}")
    return files


def track(files, config, dest):
    import cv2
    import torch
    import numpy as np
    from ultralytics import YOLO
    name, size, stride = CONFIGS[config]
    # A fresh model ensures no tracker history carries across clips or runs.
    model = YOLO(str(Path("models") / (name + ".pt")))
    for _ in range(5):
        model.predict(str(files[0]), imgsz=size, device=0, verbose=False)
    torch.cuda.synchronize()
    timing = []
    tmp = dest.with_suffix(".partial")
    start = time.perf_counter()
    with tmp.open("w") as out:
        for i in range(0, len(files), stride):
            t = time.perf_counter()
            image = cv2.imread(str(files[i]))
            if image is None:
                raise ValueError(f"Cannot read {files[i]}")
            boxes = model.track(image, persist=True, tracker="bytetrack.yaml",
                                imgsz=size, conf=0.10, classes=[0], device=0,
                                verbose=False)[0].boxes
            if boxes.id is not None:
                for (x, y, r, b), tid, score in zip(boxes.xyxy.cpu().numpy(),
                        boxes.id.int().cpu().tolist(), boxes.conf.cpu().tolist()):
                    out.write(f"{i+1},{tid},{x:.2f},{y:.2f},{r-x:.2f},{b-y:.2f},{score:.4f},-1,-1,-1\n")
            torch.cuda.synchronize()
            timing.append((time.perf_counter()-t)*1000)
    elapsed = time.perf_counter()-start
    tmp.replace(dest)
    return {"seconds": round(elapsed, 3), "processed_fps": round(len(timing)/elapsed, 3),
            "p95_ms": round(float(np.percentile(timing, 95)), 3),
            "frames_processed": len(timing), "nominal_hz": 25 / stride}


def score(dest, stride):
    result = subprocess.run(["uv", "run", "--python", "3.12", str(SCORER),
                             str(dest), "--stride", str(stride)], stdout=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + f"Scoring failed for {dest}. See error above.")
    return json.loads(dest.with_suffix(f".stride{stride}.metrics.json").read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", type=Path)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    if args.resume:
        folder = args.resume
        clips = json.loads((folder / "clips.json").read_text())
    else:
        clips = choose()
        folder = Path("results") / datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    inputs = {c: frames_for(ROOT / c) for c in clips}
    for c in clips:
        print(c, "game", game(ROOT/c), "frames", len(inputs[c]))
    if args.preview:
        return
    for path in [SCORER, Path("models/yolo11n.pt"), Path("models/yolo11s.pt")]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.resume:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "clips.json").write_text(json.dumps(clips, indent=2))
    print("Results folder:", folder)
    print("To resume: python -u src/batch_tracking.py --resume", folder)
    rows = []
    for j, clip in enumerate(clips):
        order = list(CONFIGS)
        k = j % len(order)
        for config in order[k:] + order[:k]:
            dest = folder / config / (clip + ".txt")
            dest.parent.mkdir(exist_ok=True)
            timing_file = dest.with_suffix(".timing.json")
            print(f"[{len(rows)+1}/15] {clip} {config}", flush=True)
            if timing_file.exists() and dest.exists():
                times = json.loads(timing_file.read_text())
            else:
                times = track(inputs[clip], config, dest)
                timing_file.write_text(json.dumps(times, indent=2))
            # Native scores retained separately. Cross-config comparison uses only odd frames.
            if CONFIGS[config][2] == 1:
                score(dest, 1)
            m = score(dest, 2)
            row = {"clip": clip, "game": game(ROOT/clip), "config": config, **times,
                   "frames_scored": m["frames"], **{key: m[key] for key in
                    ("HOTA", "DetA", "AssA", "IDF1", "ID switches", "Precision (%)", "Recall (%)")}}
            rows.append(row)
            write_csv(folder / "per_clip.csv", rows)
            print("HOTA", m["HOTA"], "IDF1", m["IDF1"])
    summary = []
    for config in CONFIGS:
        group = [r for r in rows if r["config"] == config]
        summary.append({"config": config, "clips": len(group),
                        **{key: round(statistics.mean(r[key] for r in group), 2)
                           for key in ("seconds", "processed_fps", "p95_ms", "HOTA", "DetA",
                                       "AssA", "IDF1", "ID switches", "Precision (%)", "Recall (%)")}})
    write_csv(folder / "summary.csv", summary)
    print("Equal-weight clip averages, accuracy on common odd frames. Times cover each full clip.")
    print((folder / "summary.csv").read_text())
    print("Saved in", folder)


if __name__ == "__main__":
    main()
