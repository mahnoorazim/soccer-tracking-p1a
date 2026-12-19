"""Run from ~/soccer_tracking with python -u src/heldout_tracking.py."""
import csv
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from statistics import mean
import subprocess
from zipfile import ZipFile

import paced_tracking as paced

DATA = Path("data/tracking")
DEV_GAMES = {4, 6, 9}
N_CLIPS = 5


def pick_and_extract(archive, root, manifest):
    groups = defaultdict(list)
    folders = {}
    for name in archive.namelist():
        match = re.fullmatch(r"(?:[^/]+/)*(SNMOT-\d+)/gameinfo\.ini", name)
        if not match or "__MACOSX/" in name:
            continue
        clip = match[1]
        metadata = archive.read(name).decode("utf-8-sig")
        game = re.search(r"(?im)^\s*gameID\s*=\s*(\d+)\s*$", metadata)
        if not game:
            raise ValueError(f"Missing gameID for {clip}")
        game = int(game[1])
        if game in DEV_GAMES:
            continue
        if clip in folders:
            raise ValueError(f"Duplicate clip in archive: {clip}")
        folders[clip] = name.removesuffix("gameinfo.ini")
        groups[game].append(clip)
    if sum(map(len, groups.values())) < N_CLIPS:
        raise ValueError(f"Too few eligible clips. Eligible game IDs: {sorted(groups)}")
    # Fixed order within each match. Rotate across matches before taking a second clip.
    for clips in groups.values():
        clips.sort(key=lambda c: sha256(("5118/" + c).encode()).digest())
    selected = []
    for index in range(max(map(len, groups.values()))):
        for game in sorted(groups):
            if index < len(groups[game]):
                selected.append({"clip": groups[game][index], "game": game})
        if len(selected) >= N_CLIPS:
            break
    selected = selected[:N_CLIPS]
    paced.save(manifest, selected)
    print("Frozen test clips:", selected, flush=True)
    members = archive.namelist()
    for row in selected:
        clip = row["clip"]
        prefix = folders[clip]
        for name in members:
            if not name.startswith(prefix):
                continue
            relative = name[len(prefix):]
            if not re.fullmatch(r"gameinfo\.ini|seqinfo\.ini|gt/gt\.txt|img1/\d+\.jpg", relative):
                continue
            out = root / clip / relative
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, out.open("wb") as dest:
                shutil.copyfileobj(src, dest)
        if not (root / clip / "gt/gt.txt").is_file():
            raise ValueError(f"Missing annotations for selected clip {clip}")
    return selected


def export_boxes(stream, prediction):
    with stream.open() as source, prediction.open("w") as dest:
        writer = csv.writer(dest)
        for line in source:
            record = json.loads(line)
            for track, x1, y1, x2, y2, conf in record["tracks_id_x1_y1_x2_y2_conf"]:
                writer.writerow([record["frame"], track, f"{x1:.2f}", f"{y1:.2f}",
                                 f"{x2-x1:.2f}", f"{y2-y1:.2f}", f"{conf:.4f}", -1, -1, -1])


def main():
    from huggingface_hub import hf_hub_download

    if paced.CONFIG["D"] != ("yolo11s", 640, 1):
        raise ValueError("Configuration D differs from the original run.")
    for needed in ("models/yolo11s.pt", "src/score_tracking.py"):
        if not Path(needed).is_file():
            raise FileNotFoundError(needed)
    archive = DATA / "test.zip"
    if not archive.exists():
        archive = Path(hf_hub_download(repo_id="SoccerNet/SN-Tracking-2023",
                       repo_type="dataset", filename="test.zip", local_dir=DATA))
    out = Path("results") / datetime.now().strftime("heldout_D_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    root = out / "test"
    print("Saving to", out, flush=True)
    with ZipFile(archive) as source:
        selected = pick_and_extract(source, root, out / "manifest.csv")
    paced.ROOT = root
    results = []
    for item in selected:
        clip = item["clip"]
        print("Running", clip, flush=True)
        files, shape = paced.source(clip)
        infer = paced.tracker("D", shape)
        stream = out / f"{clip}.jsonl"
        with stream.open("w") as dest:
            rows = paced.replay(files, 1, infer, dest)
        del infer
        paced.save(out / f"{clip}.timing.csv", rows)
        timing = paced.summary(rows, len(files)/25)
        prediction = out / f"{clip}.txt"
        export_boxes(stream, prediction)
        subprocess.run(["uv", "run", "--python", "3.12", "src/score_tracking.py",
                        str(prediction), "--root", str(root), "--stride", "2"], check=True)
        report = prediction.with_suffix(".stride2.metrics.json")
        metrics = json.loads(report.read_text())
        # The original scorer hardcodes "train" in its descriptive field.
        metrics["scope"] = "SoccerNet Tracking test subset, person-only image boxes, common odd frames"
        report.write_text(json.dumps(metrics, indent=2) + "\n")
        results.append({**item, "frames_scored": metrics["frames"], **timing,
                        **{k: metrics[k] for k in ("HOTA", "IDF1", "ID switches")}})
        paced.save(out / "per_clip.csv", results)
    summary = {"clips": len(results), "games": sorted({r["game"] for r in results}),
               "mean_clip_HOTA": round(mean(r["HOTA"] for r in results), 2),
               "mean_clip_IDF1": round(mean(r["IDF1"] for r in results), 2),
               "outputs": sum(r["outputs"] for r in results),
               "over_2s": sum(r["over_2s"] for r in results),
               "lowest_clip_rate_hz": min(r["rate_hz"] for r in results),
               "lowest_outputs_in_full_second": min(r["min_outputs_per_full_second"] for r in results),
               "worst_clip_p95_ms": max(r["p95_ms"] for r in results),
               "max_latency_ms": max(r["max_ms"] for r in results)}
    report = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(report + "\n")
    print("HELD-OUT SUMMARY\n" + report)
    print("Saved", out / "summary.json")


if __name__ == "__main__":
    main()
