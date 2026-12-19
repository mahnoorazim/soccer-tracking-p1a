# Reproducing the experiments

Run commands from the repository root. The [experiment guide](docs/EXPERIMENTS.md) links each report section to its scripts and results.

## Verify the archive

Python 3.10 or newer is sufficient for these checks. No video or GPU is required.

```bash
python3 -B verify.py
```

This checks file hashes, the experiment inventory and selected calculations from the aggregate tables. It cannot independently verify the original predictions or timing. To check the submitted PDF as well, add `--papers /path/to/folder` and place `p1a final.pdf` in that folder.

## Run the simulations

The identity and formation controls use synthetic scenes with known answers. They run on the CPU in a temporary directory and compare their outputs with the saved summaries.

```bash
python3.12 -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements-controls.txt
.venv-check/bin/python -B verify.py --controls
```

## Prepare video and dependencies

For a local video, follow the [baseline instructions](README.md#installation). Add `--simulate-live --input-fps 25` to pace playback. This pilot compares image trackers only.

The full experiments require authorized [SoccerNet Tracking](https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023), [SoccerNet GSR](https://huggingface.co/datasets/SoccerNet/SN-GSR-2024), broadcast footage and [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2). See the [download script](scripts/P1a_download.sh) for model weights and external software revisions.

The main Linux environment used CUDA, PyTorch, Ultralytics, OpenCV, NumPy and SciPy. See the [package snapshot](docs/vm-environment.txt). The separate [TrackLab setup](scripts/P1a_tracklab.sh) used PyTorch 1.13.1, TrackLab 1.3.24, sn-gamestate 0.2.0 and sn-trackeval 0.4.0.

## Restore and run the pipeline

Use a new directory outside the repository to restore shared Python modules to their original paths.

```bash
python3 -B tools/restore_sources.py ../p1a-restored
```

This recreates source files only. Full runs also require settings, data, weights and outputs from earlier experiments. Most launchers change directory to `$HOME/soccer_tracking`. Review their paths before running them in a separate working copy. Match generated folder names to the [run inventory](diagnostics/run_directories.csv).

1. Start with the [integrated pipeline](scripts/P1a_loose4_live.sh), then run the [pitch evaluation](scripts/P1a_frozen_gsr.sh) once its inputs are available.
2. Use the [final image evaluator](scripts/P1a_frozen_tracking_v2.sh) for players, goalkeepers and referees. The early scorer in `src/` also includes the label `other`.
3. Use the [broadcast evaluation](scripts/P1a_frozen_broadcast.sh) for continuous playback. The main configuration used Motion12, a 50-frame map limit and fixed 4-4-2 templates. Combo, extended map reuse and moving templates were tested separately.

## Interpret timing

The reported runs used an NVIDIA GeForce RTX 4070 Ti SUPER, 25 scheduled frames per second and a two-second deadline. Latency runs from scheduled arrival through the local JSONL flush. The [clock stub](src/clock_stub.py) records frame index and wall time. Deadline scoring keeps eligible references and excludes late predictions. Empty records contribute no position updates. See [quality by deadline](tables/Table_4b.csv) and [update availability](tables/Table_B1.csv).
