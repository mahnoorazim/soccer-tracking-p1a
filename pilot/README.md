# SoccerNet Tier-1 tracking baseline

This runs **YOLO + ByteTrack** and **YOLO + BoT-SORT** on exactly the same local soccer video, following the proposed project's detection/tracking methodology.

## Requirements

1. A local `.mp4` or `.mkv` soccer clip (for official accuracy metrics, use an authorized SoccerNet-Tracking clip and its corresponding annotations).
2. Python 3.10+ and, ideally, an NVIDIA GPU with working CUDA drivers.
3. Internet to install dependencies and download a pretrained YOLO model if you do not already have weights.

```bash
pip install -r requirements.txt
python benchmark.py --video path/to/clip.mp4 --model yolo11n.pt --imgsz 640 --max-frames 750 --save-video --simulate-live --input-fps 25
```

For a more accurate, but potentially slower detector:

```bash
python benchmark.py --video path/to/clip.mp4 --model yolo11s.pt --imgsz 640 --max-frames 750 --simulate-live
```

The script records separately for each tracker:
- **Wall FPS:** entire elapsed time divided into processed frames (capped to ~25 FPS if replay pacing is enabled)
- **Processing FPS:** measured tracking throughput excluding deliberate frame pacing
- **p50/p95 frame-processing time:** input frame read through completion of inference/tracking
- **p95 replay delivery lag:** from an assumed 25-FPS frame arrival schedule to the output, under `--simulate-live`; this is not a true live-camera end-to-end latency measurement
- Track ID statistics and MOT-formatted prediction CSV files (no ground-truth accuracy claims)

`baseline_comparison.csv` and `baseline_metrics.json` summarize actual results when the script runs.

**Scope:** Only image-space player/person detection and tracking. No homography, team recognition, GS-HOTA, ball tracking, replay filtering, HOTA, or IDF1 is computed. Accuracy metrics need benchmark annotations and the official evaluation toolkit.

**Important:** Standard COCO `person` class is selected by default. General YOLO weights may miss small broadcast players or misclassify referees. SoccerNet annotations and a specialized detector may improve results.

**Tracker comparison caveat:** BoT-SORT runs with package defaults; ReID is generally off by default unless explicitly enabled in a separate YAML configuration. A zero-reID comparison is not a test of appearance-based tracking.
