# P1-a | Low-Latency Player Tracking in Soccer Broadcasts

The archived CSVs and script index retain the longer study’s numbering. Use the [experiment guide](docs/EXPERIMENTS.md) for the final report.

This companion contains the experiment launchers available for the project, the extended study’s 32 tables and table panels and two reproducible simulation studies. The main experiment uses Motion12, the 50-frame camera-map limit and the original 4-4-2 role rule. Combo, longer map propagation and paired formation placement are separate follow-ups. No run established their joint performance.

## Start here

Extract the ZIP and run these commands from the folder containing this file. Python 3.10 or later supports the checker. It works without a GPU or a network connection.

```bash
python3 -B verify.py
```

This verifies the packaged files against SHA-256 digests, checks the table and launcher inventories, calculates the role and replay totals and compares selected values in Tables 11, 12a–12c, D1 and D2 against companion data. The checks use the reported aggregates and local CPU experiments. The program does not independently validate the saved model predictions or their timing.

With NumPy and SciPy installed, rerun the two controlled studies in a temporary directory. This can take several minutes. The checker reports completion after each simulation run. The packaged summaries stay unchanged.

```bash
python3 -B verify.py --controls
```

The CPU verification environment used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Results may vary across numerical libraries. To check a separate copy of the submitted `p1a final.pdf`, supply its containing folder. Changing the PDF changes its checksum.

```bash
python3 -B verify.py --papers /path/to/report-folder
```

## Files and evidence

| Location | Use |
| --- | --- |
| tables/index.csv | Locate each table by number, caption and page in the extended study. Read any accompanying note before comparing rows. |
| tables/Table_*.csv | Exact text of the manuscript cells, including rounded values, units and denominators. Import as UTF-8 text to preserve fractions, times and leading zeros. Tables 4b and C4 give the plotted series in Figures 1 and 2. |
| diagnostics/index.csv | Index of 17 additional data files, including development settings, identity joins and cumulative switches. Section numbers follow the extended study. |
| reported/ | The 44-clip role test and second-broadcast aggregates transcribed from terminal output. The adjacent README explains the optional comparison with original VM tables. T4_pilot.csv contains selected fields from the initial 250-frame feasibility test. |
| controls/identity/ | Pilot and follow-up trials of immediate and confirmed ID exchanges. Truth is defined before measurement errors are introduced. Only the follow-up supplies Table D1. |
| controls/formation/ | Original role assignment, paired placement, a scene generator and expected results for eight known scenarios. Table D2 uses 16 trials per scenario. |
| src/ | Ten original VM scripts, a pitch comparison utility and the documented clock stub. Later code is embedded in shell scripts or assembled from prior runs. |
| scripts/ | 55 Bash launchers. Individual files can generate Python modules, modify intermediate files, fetch assets or start GPU jobs. Read them before use. |
| script_index.csv | Map each script to its section in the extended study. Fifty entries have an identified project path. Empty cells indicate that an output directory could not be confirmed. The literal names column lists selected run identifiers embedded in the script, including dependencies. File dates identify the archived scripts, not measured runtimes. |
| audit.md | P1-a objectives, open questions and interpretation of the reported results. |

## Recovering the VM experiments

See the [recovered Python index](experiments/) and [source restoration steps](docs/RECOVERY.md). The environment snapshot records packages found on the VM. It does not cover every experiment.

The launchers assume the original Linux project layout under ~/soccer_tracking. They are an archive of the work. A clean installation also needs the research datasets and permissions, the model weights and repositories, the project environment, earlier artifacts and compatible paths. Some launchers write a randomly named result directory and later scripts reference that exact directory. Use the script index to locate files. Its dates do not specify an execution order.

1. Review the source of each relevant script and its inputs. Use a separate working copy before rerunning any historical stage. Retain the original run directories for the comparisons and hash checks.
2. The main environment used PyTorch, Ultralytics, CUDA, OpenCV, NumPy, SciPy and tracking evaluators. The separate TrackLab environment used PyTorch 1.13.1, TrackLab 1.3.24, sn-gamestate 0.2.0, sn-trackeval 0.4.0, MMCV 2.0.1 and MMOCR 1.0.1. These packages describe an observed setup. The archive lacks a complete environment lock.
3. The primary branch proceeds through P1a_loose4_live.sh and P1a_frozen_gsr.sh. The corresponding image evaluation uses P1a_frozen_tracking_v2.sh. P1a_frozen_broadcast.sh processes the continuous broadcast. Related upstream scripts provide the gate, motion estimation, detector, calibration and team assignment. The v2 image evaluator records excluded classes.
4. For identity comparisons, inspect P1a_live_continuity.sh and P1a_ID_followup.sh. For the map and role experiments, follow the index from P1a_gap_check.sh through P1a_pair_transfer.sh. The latter combines the saved role comparison with the second broadcast. The earlier P1a_collect_evidence.sh snapshot predates those follow-ups.
5. The optional read-only comparison below needs roles_clips.csv, timing.csv, curve.csv and inserts.csv in the original run folder. It does not launch inference.

```bash
python3 -B reported/check.py "$HOME/soccer_tracking/results/p1a_pair_transfer_1f3DNCF1"
```

## Clock and timing

The stub in src/clock_stub.py exposes stamp(frame0). It returns a JSON-compatible dictionary with a zero-based frame index and wall_time_unix_ns sampled immediately before serialization. Preserve these keys if substituting the future S0.1 service. The wall time is distinct from the match clock. Latency uses a monotonic clock from scheduled arrival to the completed local JSONL flush. Capture, audio, network and downstream delivery were outside that interval.

The broadcast and benchmark measurements use an NVIDIA GeForce RTX 4070 Ti SUPER, 25 scheduled frames per second and a 2,000 ms deadline. See Figure 1 and Tables 4b, 5a, B1 and 12b for how accuracy or availability changes with the deadline. For the primary test, a late prediction is omitted and its reference remains eligible. A timely empty record never counts as a position update.

## Rights and scope

This package excludes video, original dataset labels, trajectories of identifiable real players, model binaries, login credentials and the private VM evidence archive. Access to restricted inputs remains subject to the provider’s conditions. Refer to the paper for attribution. No third-party data redistribution rights are implied.
