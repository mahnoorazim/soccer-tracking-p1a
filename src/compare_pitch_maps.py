"""Compare fixed and refreshed pitch mappings on the 30 one-second SNGS-060 samples."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from kickoff_pitch_check import DEFAULT, fit_kickoff, project


def marking_constraints():
    # Standard 105 x 68 m SoccerNet template, with the origin at the center.
    straight = {"Middle line": (0, 0), "Side line top": (1, -34),
                "Side line bottom": (1, 34)}
    for side, sign in (("left", -1), ("right", 1)):
        straight[f"Side line {side}"] = (0, sign * 52.5)
        for box, depth, half_width in (("Big", 16.5, 20.16), ("Small", 5.5, 9.16)):
            name = f"{box} rect. {side}"
            straight[name + " main"] = (0, sign * (52.5-depth))
            straight[name + " top"] = (1, -half_width)
            straight[name + " bottom"] = (1, half_width)
    return straight


def refit(lines, previous):
    template = marking_constraints()
    marks = []
    for name, samples in lines.items():
        if name not in template and name != "Circle central":
            continue
        points = np.array([[s["x"], s["y"]] for s in samples]) - 0.5
        if len(points) >= 2:
            marks.append((name, points))

    def residual(h):
        errors = []
        for name, points in marks:
            # The horizon can enter the sky portion of the image as the camera tilts.
            # Enforce a positive denominator only on points labeled as pitch.
            depth = 1 + points @ h[6:]
            numerator = points @ h[:6].reshape(2, 3)[:, :2].T + h[[2, 5]]
            xy = numerator / np.maximum(depth, 1e-4)[:, None]
            if name == "Circle central":
                error = np.linalg.norm(xy, axis=1) - 9.15
            else:
                axis, coordinate = template[name]
                error = xy[:, axis] - coordinate
            errors.extend(error / np.sqrt(len(points)))
            errors.extend(100 * np.minimum(depth - 1e-4, 0) / np.sqrt(len(points)))
        return np.asarray(errors)

    if sum(len(points) for _, points in marks) < 8:
        return None
    fit = least_squares(residual, previous, x_scale="jac")
    if fit.success and np.linalg.matrix_rank(fit.jac) == 8:
        return fit.x
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=Path("results/pitch_pilot/map_comparison.csv"))
    args = parser.parse_args()
    data = json.loads(args.labels.read_text())
    if data["info"]["name"] != "SNGS-060":
        raise ValueError("This pilot assumes the SNGS-060 kickoff view.")
    by_image = defaultdict(list)
    for ann in data["annotations"]:
        by_image[str(ann["image_id"])].append(ann)
    images = sorted(data["images"], key=lambda im: int(Path(im["file_name"]).stem))
    fps = int(data["info"]["frame_rate"])
    rows = []
    for second, image in enumerate(images[::fps]):
        items = by_image[str(image["image_id"])]
        lines = next((a["lines"] for a in items if a.get("lines")), {})
        if second == 0:
            fixed = fit_kickoff(lines)
            previous = fixed
            updated = fixed
        else:
            updated = refit(lines, previous)
            if updated is not None:
                previous = updated
        points, targets = [], []
        for a in items:
            b, p = a.get("bbox_image"), a.get("bbox_pitch")
            if b and p:
                points.append([b["x"] + b["w"]/2, b["y"] + b["h"]])
                targets.append([p["x_bottom_middle"], p["y_bottom_middle"]])
        row = dict(second=second, frame=image["file_name"], people=len(points))
        for name, mapping in [("fixed", fixed), ("updated", updated)]:
            row[name] = None
            if mapping is not None and points:
                xy = np.asarray(points) / [image["width"], image["height"]] - 0.5
                errors = np.linalg.norm(project(xy, mapping) - targets, axis=1)
                row[name] = float(np.median(errors))
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    paired = [r for r in rows if r["updated"] is not None]
    print(f"Scored {len(paired)} of {len(rows)} sampled frames.")
    for name in ["fixed", "updated"]:
        if paired:
            print(f"{name} median of frame medians: {np.median([r[name] for r in paired]):.3f} m")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
