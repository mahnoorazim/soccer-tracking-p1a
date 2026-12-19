# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["trackeval==1.3.0"]
# ///
"""Run from ~/soccer_tracking with uv run --python 3.12 src/score_tracking.py.
Optional positional argument: results/experiment_B/SNMOT-165.txt
Use --stride 2 for common odd frames only (1, 3, ...), on ALL runs compared.
"""
import argparse
import configparser
import json
import re
from pathlib import Path

import numpy as np
import trackeval
from trackeval.datasets._base_dataset import _BaseDataset


def load(path, frames):
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    if rows.size == 0:
        return np.empty((0, 7))
    if (rows.shape[1] < 7 or not np.isfinite(rows[:, :7]).all()
            or (rows[:, :2] % 1).any() or (rows[:, 0] < 1).any()
            or (rows[:, 0] > frames).any() or (rows[:, 4:6] <= 0).any()):
        raise ValueError(f"Invalid MOT rows in {path}")
    if len(np.unique(rows[:, :2], axis=0)) != len(rows):
        raise ValueError(f"Duplicate frame and identity pair in {path}")
    return rows


def evaluate(prediction, root, stride):
    seq = root / prediction.stem
    config = configparser.ConfigParser()
    config.read(seq / "seqinfo.ini")
    n = config.getint("Sequence", "seqLength")
    meta = (seq / "gameinfo.ini").read_text(encoding="utf-8-sig")
    labels = {int(k): v.strip().lower() for k, v in re.findall(
        r"(?im)^\s*trackletID_(\d+)[ \t]*=[ \t]*([^;\r\n]+)", meta)}
    gt = load(seq / "gt/gt.txt", n)
    pred = load(prediction, n)
    gt = gt[gt[:, 6] > 0]
    used = set(gt[:, 1].astype(int))
    people = {k for k, v in labels.items() if v == "other" or v.startswith(("player", "goalkeeper", "referee"))}
    balls = {k for k, v in labels.items() if v == "ball"}
    unknown = used - people - balls
    if unknown:
        raise ValueError(f"Review unexpected ground truth roles: {[(int(k), labels.get(k)) for k in unknown]}")
    gt = gt[np.isin(gt[:, 1], list(people))]
    frames = np.arange(1, n + 1, stride)
    data = {"num_timesteps": len(frames)}
    groups = []
    for name, rows in (("gt", gt), ("tracker", pred)):
        rows = rows[np.isin(rows[:, 0], frames)]
        ids, index = np.unique(rows[:, 1], return_inverse=True)
        data[f"num_{name}_ids"] = len(ids)
        data[f"num_{name}_dets"] = len(rows)
        data[f"{name}_ids"] = []
        boxes = []
        for frame in frames:
            mask = rows[:, 0] == frame
            data[f"{name}_ids"].append(index[mask])
            boxes.append(rows[mask, 2:6])
        groups.append(boxes)
    data["similarity_scores"] = [
        _BaseDataset._calculate_box_ious(a, b, box_format="xywh")
        for a, b in zip(*groups)]
    cfg = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
    hota = trackeval.metrics.HOTA().eval_sequence(data)
    ident = trackeval.metrics.Identity(dict(cfg)).eval_sequence(data)
    clear = trackeval.metrics.CLEAR(dict(cfg)).eval_sequence(data)
    scores = {key: round(float(np.mean(hota[key])) * 100, 2)
              for key in ("HOTA", "DetA", "AssA")}
    return {
        "scope": "Person-only image boxes, SoccerNet Tracking train, local evaluation",
        "predictions": str(prediction), "frames": len(frames), "stride": stride,
        "GT people per frame": round(data["num_gt_dets"] / len(frames), 2),
        "Predicted people per frame": round(data["num_tracker_dets"] / len(frames), 2),
        **scores, "IDF1": round(float(ident["IDF1"]) * 100, 2),
        "ID switches": int(clear["IDSW"]),
        "Matched boxes": int(clear["CLR_TP"]), "Missed boxes": int(clear["CLR_FN"]),
        "False positives": int(clear["CLR_FP"]),
        "Precision (%)": round(float(clear["CLR_Pr"]) * 100, 2),
        "Recall (%)": round(float(clear["CLR_Re"]) * 100, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, nargs="?", default=Path("results/experiment_A/SNMOT-165.txt"))
    parser.add_argument("--root", type=Path, default=Path("data/tracking/train"))
    parser.add_argument("--stride", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    result = evaluate(args.prediction, args.root, args.stride)
    output = args.prediction.with_suffix(f".stride{args.stride}.metrics.json")
    report = json.dumps(result, indent=2)
    output.write_text(report + "\n")
    print(report)
    print("Saved", output)
