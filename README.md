# Causal Pipeline for Tracking Soccer Players

Mahnoor Azim and Raiqah Islam · Carleton University · COMP 5118 · P1-a

This project tracks players in soccer broadcasts and maps their positions onto the pitch. It also estimates teams and formation slots, filters replays and camera cutaways, and evaluates ball detection separately.

[Experiment guide](docs/EXPERIMENTS.md) · [Reproduction instructions](REPRODUCING.md)

## Repository structure

| Folder | Contents |
| --- | --- |
| [src](src/) and [pilot](pilot/) | Tracking baselines, scoring tools and a notebook |
| [experiments](experiments/) and [scripts](scripts/) | Python implementations and experiment launchers |
| [controls](controls/) | Identity and formation simulations |
| [tables](tables/), [diagnostics](diagnostics/) and [reported](reported/) | Aggregate results and checks |
| [docs](docs/) and [tools](tools/) | Experiment index and setup utilities |
| [historical](historical/) | Earlier implementations |

## Installation

For the local video baseline, run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r pilot/requirements.txt
```

## Usage

Replace the example path with a video you have permission to use.

```bash
python pilot/benchmark.py --video /path/to/clip.mp4 --model yolo11n.pt --max-frames 750
```

To verify the repository without a GPU or video, run `python3 -B verify.py`.

## Data access

The full experiments require authorized SoccerNet and SoccerTrack v2 data, model weights and prior run files. See the [experiment guide](docs/EXPERIMENTS.md) for sources and setup.
