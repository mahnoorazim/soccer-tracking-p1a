from ultralytics import YOLO
from pathlib import Path
import torch
import time
import numpy as np
import cv2

model = YOLO("models/yolo11n.pt")

frames = sorted(
    Path("data/tracking/train/SNMOT-165/img1").glob("*.jpg")
)

assert len(frames) == 750, f"Found {len(frames)} frames"

output = Path("results/experiment_E/SNMOT-165.txt")

latencies = []
track_counts = []

print("GPU:", torch.cuda.get_device_name(0))
print("Total frames:", len(frames))

# Warm up the GPU
for _ in range(5):
    model.predict(
        str(frames[0]),
        imgsz=960,
        device=0,
        verbose=False
    )

torch.cuda.synchronize()
start = time.perf_counter()

with output.open("w") as f:
    for frame_id, path in enumerate(frames, start=1):

        if frame_id % 2 == 0:
            continue

        t0 = time.perf_counter()

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot read {path}")

        result = model.track(
            image,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=960,
            conf=0.10,
            classes=[0],
            device=0,
            verbose=False
        )[0]

        count = 0

        if result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()

            count = len(ids)

            for box, tid, score in zip(boxes, ids, scores):
                x1, y1, x2, y2 = box
                w = x2 - x1
                h = y2 - y1

                f.write(
                    f"{frame_id},{tid},{x1:.2f},{y1:.2f},"
                    f"{w:.2f},{h:.2f},{score:.4f},-1,-1,-1\n"
                )

        torch.cuda.synchronize()

        latencies.append((time.perf_counter() - t0) * 1000)
        track_counts.append(count)

        if frame_id % 100 == 0:
            print(f"Processed {frame_id}/{len(frames)} frames")

elapsed = time.perf_counter() - start

print("\n----- EXPERIMENT E RESULTS -----")
print(f"Total time: {elapsed:.2f} seconds")
print(f"Processing FPS: {len(latencies)/elapsed:.2f}")
print(f"Mean processing latency: {np.mean(latencies):.2f} ms")
print(f"P50 processing latency: {np.percentile(latencies,50):.2f} ms")
print(f"P95 processing latency: {np.percentile(latencies,95):.2f} ms")
print(f"Average tracked people: {np.mean(track_counts):.2f}")
print(f"Predictions saved to: {output}")

print(f"Frames processed: {len(latencies)}")
print(f"Effective live output rate: 12.5 Hz")
print(f"Source video FPS capacity: {len(frames)/elapsed:.2f}")
