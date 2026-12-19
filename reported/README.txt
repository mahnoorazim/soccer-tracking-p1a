P1-a supplementary results

The five CSV files transcribe the two terminal summaries for p1a_pair_transfer_1f3DNCF1.
They contain reported aggregates only. This folder contains no footage or individual tracks.

Run python3 check.py to reproduce the arithmetic with the Python standard library.
The included arithmetic.txt shows the output on the transcribed values.

An optional read-only mode compares these values with the original VM tables.
After extracting this folder on the VM, run the following command from it.

python3 check.py "$HOME/soccer_tracking/results/p1a_pair_transfer_1f3DNCF1"

The optional mode reads roles_clips.csv, timing.csv, curve.csv and inserts.csv from the run.
The original tables must be present. The script never launches inference or changes a run.
Checking arithmetic or table consistency cannot establish correct tactical roles or label natural replays.

The validation study used 44 additional clips from games 2, 3 and 5. The 11 development clips
are excluded. Positions, team labels and clocks were shared. Columns ending in 1 or 10 count
seconds with at least ten timely frame emissions, each containing at least that many positioned
players or goalkeepers (pg), or at least that many assigned team and role slots (base, pair).
The denominator is all seconds unless explicitly restricted to pg10. Links refer to adjacent
outfield observations with a shared raw track ID, unchanged team and slots in both methods.

Timing refers to 25 Hz scheduled input through local JSONL flush on an NVIDIA GeForce
RTX 4070 Ti SUPER. Both role methods ran in the same pass. Timing columns and deadlines
are in ms, apart from hz and the count columns. The main deadline is 2000 ms.
Deadlines refer to the original 600 seconds of Crystal Palace vs Arsenal. The controlled
pass used a predetermined 6-second repeat and 4-second slate in each minute.
Insert counts describe frames. Flags and emitted positions measure different actions.
The conditional repeat percentage uses 646 frames with positions on the original showing
within the controlled pass. No actual broadcast player or tactical annotations were used.
