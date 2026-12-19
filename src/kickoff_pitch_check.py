"""One-frame geometry diagnostic for SNGS-060. Uses labeled markings and boxes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

DEFAULT = Path("data/gsr/pilot/SNGS-060/Labels-GameState.json")


def project(points, h):
    """Map centered, normalized image coordinates into pitch meters."""
    numerator = points @ h[[0, 1, 3, 4]].reshape(2, 2).T + h[[2, 5]]
    denominator = 1 + points @ h[6:]
    return numerator / denominator[:, None]


def fit_kickoff(lines):
    # SoccerNet's 105 x 68 m template is centered at halfway.
    names = ["Middle line", "Side line top", "Circle central"]
    marks = [np.array([[p["x"], p["y"]] for p in lines[name]]) - 0.5 for name in names]

    def residual(h):
        middle, top, circle = (project(points, h) for points in marks)
        errors = [middle[:, 0], top[:, 1] + 34, np.linalg.norm(circle, axis=1) - 9.15]
        return np.concatenate([e / np.sqrt(len(e)) for e in errors])

    # Kickoff view: x increases to camera-right and the far touchline is at y=-34.
    # Bounds select this orientation and keep denominators positive across the image.
    fit = least_squares(residual, [35, 0, 0, 0, 90, 0, 0, 1],
                        bounds=([1, -100, -40, -100, 1, -60, -0.3, -0.5],
                                [200, 100, 40, 100, 300, 60, 0.3, 1.6]), x_scale="jac")
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 8:
        raise ValueError("Could not recover a constrained mapping from these markings.")
    return fit.x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, nargs="?", default=DEFAULT)
    data = json.loads(parser.parse_args().labels.read_text())
    if data["info"]["name"] != "SNGS-060":
        raise ValueError("This pilot uses the opening frame of SNGS-060.")
    image = next(i for i in data["images"] if i["file_name"] == "000001.jpg")
    rows = [a for a in data["annotations"] if str(a["image_id"]) == str(image["image_id"])]
    h = fit_kickoff(next(a["lines"] for a in rows if a.get("lines")))
    errors = []
    for row in rows:
        box, ref = row.get("bbox_image"), row.get("bbox_pitch")
        if not box or not ref:
            continue
        foot = [box["x"] + box["w"] / 2, box["y"] + box["h"]]
        point = np.array([foot]) / [image["width"], image["height"]] - 0.5
        estimated = project(point, h)[0]
        reference = [ref["x_bottom_middle"], ref["y_bottom_middle"]]
        error = np.linalg.norm(estimated - reference)
        if not errors:
            print("First box foot (px):", foot)
            print("Estimated pitch (m):", np.round(estimated, 3))
            print("Reference pitch (m):", np.round(reference, 3))
            print(f"First position error: {error:.3f} m")
        errors.append(error)
    print(f"People: {len(errors)} | Median error: {np.median(errors):.3f} m | "
          f"Maximum error: {max(errors):.3f} m")


if __name__ == "__main__":
    main()
