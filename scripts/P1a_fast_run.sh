cd ~/soccer_tracking && .venv/bin/python -u - <<'PY'
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.distance import cdist
from ultralytics import YOLO

clip = Path("data/gsr/pilot/SNGS-060")
folder = Path("results/combined_pilot")
baseline = folder / "SNGS-060_D_pitch_tracks.jsonl"
weights = Path("models/yolo11s.pt")
labels = clip / "Labels-GameState.json"
for path in [weights, labels, baseline]:
    if not path.is_file():
        raise SystemExit(f"Missing {path}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable in this VM session.")
data = json.loads(labels.read_text())
images = sorted(data["images"], key=lambda im: int(Path(im["file_name"]).stem))
fps = int(data["info"]["frame_rate"])
if fps != 25 or [int(Path(im["file_name"]).stem) for im in images] != list(range(1, 751)):
    raise SystemExit("Expected SNGS-060 frames 1 through 750 at 25 FPS.")
files = [clip / "img1" / im["file_name"] for im in images[::2]]
if not all(p.is_file() for p in files):
    raise SystemExit("Some selected JPEGs are missing.")
key = "tracks_id_x_m_y_m_conf"
def load_tracks(path):
    with path.open() as f:
        return {r["frame"]: r[key] for r in map(json.loads, f)}

old = load_tracks(baseline)
if any(im["file_name"] not in old for im in images):
    raise SystemExit("The original combined predictions are incomplete.")

def kickoff(first):
    lines = next(a["lines"] for a in data["annotations"]
                 if str(a["image_id"]) == str(first["image_id"]) and a.get("lines"))
    marks = [np.array([[p["x"], p["y"]] for p in lines[name]]) - 0.5
             for name in ["Middle line", "Side line top", "Circle central"]]

    def residual(h):
        matrix = np.append(h, 1).reshape(3, 3)
        middle, top, circle = [cv2.perspectiveTransform(p[:, None], matrix)[:, 0] for p in marks]
        errors = [middle[:, 0], top[:, 1] + 34, np.linalg.norm(circle, axis=1) - 9.15]
        return np.concatenate([e / np.sqrt(len(e)) for e in errors])

    fit = least_squares(residual, [35, 0, 0, 0, 90, 0, 0, 1], x_scale="jac",
        bounds=([1, -100, -40, -100, 1, -60, -0.3, -0.5],
                [200, 100, 40, 100, 300, 60, 0.3, 1.6]))
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 8:
        raise ValueError("Kickoff map fit failed.")
    # Optical flow works directly in the reduced image coordinates.
    return np.append(fit.x, 1).reshape(3, 3) @ np.array(
        [[1/640, 0, -0.5], [0, 1/360, -0.5], [0, 0, 1]])

def step(prev, gray, current):
    hsv = cv2.cvtColor(prev, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (28, 40, 30), (95, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 115), (179, 85, 255))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(cv2.bitwise_and(white, cv2.dilate(grass, kernel)), kernel)
    points = cv2.goodFeaturesToTrack(gray, 500, 0.005, 4, mask=mask)
    if points is None or len(points) < 12:
        return None
    lk = dict(winSize=(21, 21), maxLevel=3)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(gray, current, points, None, **lk)
    if moved is None:
        return None
    back, valid, _ = cv2.calcOpticalFlowPyrLK(current, gray, moved, None, **lk)
    if back is None:
        return None
    good = (ok.ravel() == 1) & (valid.ravel() == 1)
    good &= np.linalg.norm((back - points)[:, 0], axis=1) < 1.0
    src, dst = points[good, 0], moved[good, 0]
    if len(src) < 12:
        return None
    transform, keep = cv2.findHomography(dst, src, cv2.RANSAC, 2.0)
    if transform is None or keep is None or not np.isfinite(transform).all():
        return None
    inliers = dst[keep.ravel() == 1]
    if len(inliers) < max(12, len(src)/2):
        return None
    if cv2.contourArea(cv2.convexHull(inliers)) < 0.015 * gray.size:
        return None
    return transform

def track(image, mapping):
    boxes = model.track(image, imgsz=640, conf=0.10, classes=[0], persist=True,
                        tracker="bytetrack.yaml", device=0, verbose=False)[0].boxes
    if boxes.id is None:
        return []
    height, width = image.shape[:2]
    rects = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().tolist()
    feet = np.column_stack([(rects[:, 0]+rects[:, 2])*320/width,
                            rects[:, 3]*360/height, np.ones(len(ids))])
    positions = []
    for tid, conf, (x, y, z) in zip(ids, boxes.conf.cpu().tolist(), feet @ mapping.T):
        if abs(z) > 1e-9 and np.isfinite([x, y, z]).all():
            positions.append([tid, round(float(x/z), 3), round(float(y/z), 3), round(conf, 4)])
    return positions

def score(predictions, refs):
    # Match as many people as possible within two meters, then minimize distance.
    matches = total = predicted = 0
    overlaps = Counter()
    identity_ok = True
    for im in images[::2]:
        people = refs[str(im["image_id"])]
        tracks = predictions[im["file_name"]]
        total += len(people)
        predicted += len(tracks)
        ref_ids = [r[0] for r in people]
        identity_ok &= None not in ref_ids and len(set(ref_ids)) == len(ref_ids)
        if not people or not tracks:
            continue
        distances = cdist([r[1:] for r in people], [t[1:3] for t in tracks])
        valid = distances <= 2.0
        cost = np.where(valid, distances, 2.0*(min(distances.shape)+1))
        i, j = linear_sum_assignment(cost)
        matches += int(valid[i, j].sum())
        for a, b in zip(*np.where(valid)):
            overlaps[ref_ids[a], tracks[b][0]] += 1
    if not total:
        raise ValueError("No pitch labels on selected frames.")
    result = dict(reference=total, predictions=predicted, matches=matches,
                  F1_2m=200*matches/(total+predicted))
    if identity_ok:
        # A single global one-to-one ID assignment across all 375 sample times.
        gt = {v:i for i,v in enumerate({pair[0] for pair in overlaps})}
        det = {v:i for i,v in enumerate({pair[1] for pair in overlaps})}
        counts = np.zeros((len(gt), len(det)), dtype=int)
        for (a,b), n in overlaps.items():
            counts[gt[a],det[b]] = n
        hits = int(counts[linear_sum_assignment(-counts)].sum()) if counts.size else 0
        result["IDF1_2m"] = 200*hits/(total+predicted)
    return result

print("Preparing D at stride 2 on", torch.cuda.get_device_name(0))
mapping = kickoff(images[0])
model = YOLO(str(weights))
blank = np.zeros((images[0]["height"], images[0]["width"], 3), np.uint8)
for _ in range(5):
    model.predict(blank, imgsz=640, device=0, verbose=False)
torch.cuda.synchronize()

out = Path(mkdtemp(prefix="fast_D_", dir=folder))
print("Saving to", out)
print("Starting paced run | 25 FPS input | 375 selected frames")
rows = []
previous = None
clock = time.perf_counter
with (out / "tracks.jsonl").open("w") as stream:
    start = clock()
    for index, path in enumerate(files):
        target = start + 2*index/fps
        delay = target-clock()
        if delay > 0:
            time.sleep(delay)
        began = clock()
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read {path}")
        decoded = clock()
        small = cv2.resize(image, (640,360), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        state = "kickoff"
        if previous is not None:
            state = "held"
            motion = step(previous, prev_gray, gray)
            if motion is not None:
                candidate = mapping @ motion
                scale = np.max(np.abs(candidate))
                if np.isfinite(scale) and scale > 0:
                    mapping = candidate/scale
                    state = "updated"
        previous, prev_gray = small, gray
        mapped = clock()
        positions = track(image, mapping)
        torch.cuda.synchronize()
        tracked = clock()
        stream.write(json.dumps(dict(frame=images[2*index]["file_name"], video_s=2*index/fps,
                                     map=state, **{key: positions})) + "\n")
        stream.flush()
        done = clock()
        rows.append(dict(frame=2*index+1, output_s=done-start, latency_ms=1000*(done-target),
            read_ms=1000*(decoded-began), flow_ms=1000*(mapped-decoded),
            track_project_ms=1000*(tracked-mapped), n=len(positions), map=state))
        if (index+1)%125 == 0:
            print(f"Processed {index+1}/375")

with (out / "timing.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

refs = defaultdict(list)
for a in data["annotations"]:
    p = a.get("bbox_pitch")
    if p and a.get("bbox_image"):
        refs[str(a["image_id"])].append((a.get("track_id"), p["x_bottom_middle"], p["y_bottom_middle"]))
scores = {"Original": score(old, refs), "Fast": score(load_tracks(out/"tracks.jsonl"), refs)}
latency = np.array([r["latency_ms"] for r in rows])
times = [r["output_s"] for r in rows if r["n"]]
bins = np.bincount([int(t) for t in times if t < 30], minlength=30)
rate = len(times)/max(30, rows[-1]["output_s"])
summary = dict(scores=scores, rate=rate, per_second=bins.tolist(), over_2s=int((latency>2000).sum()),
               p95_ms=float(np.percentile(latency,95)), max_ms=float(latency.max()))
(out/"summary.json").write_text(json.dumps(summary, indent=2))
print("FAST SUMMARY | SNGS-060")
print(f"Positions: {len(times)}/375 | map updates: {sum(r['map']=='updated' for r in rows)}/374")
print(f"Position rate: {rate:.2f} Hz | seconds with 10+ updates: {(bins>=10).sum()}/30")
print(f"Latency: p95 {summary['p95_ms']:.1f} ms | max {latency.max():.1f} ms | over 2s: {summary['over_2s']}/375")
for field in ["read_ms", "flow_ms", "track_project_ms"]:
    print(f"Median {field}: {np.median([r[field] for r in rows]):.1f}")
for name, values in scores.items():
    print(name, "on 375 common frames:", {k:round(v,2) for k,v in values.items()})
print("Saved", out)
PY
