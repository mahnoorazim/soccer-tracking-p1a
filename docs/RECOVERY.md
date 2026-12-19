# VM source recovery

The VM export contained 1,083 files. Each file matched its recorded length and SHA-256 digest. The [source map](source-map.csv) records 297 project paths as 140 distinct files. The 10 scripts under the original `src/` directory and the environment snapshot are included. The other 286 paths belong to 51 experiment folders. The archive preserves different source versions even when their names match.

## Recreate the source layout

Run from the repository root with Python 3.10 or newer. The destination must be a new directory outside the repository.

```bash
python3 -B tools/restore_sources.py ../p1a-restored
```

This recreates the 297 paths under the new directory, including the copies of shared modules that each run imported. It checks every digest before writing. It does not download data or start jobs. Historical launchers may change directory to `$HOME/soccer_tracking`, write outputs or fetch software. Inspect their paths first. Keep the original VM separate from any reconstruction.

## Source versions

- `src/baseline.py` and `src/experiment_B.py` through `src/experiment_E.py` are the five original SNMOT-165 pilots. They expect the input frames, local weights and the relevant output directory under `results/experiment_A` through `experiment_E`. C and E skip even frames.
- The recovered [batch selector](../src/batch_tracking.py) can select multiple clips per game. The [earlier selector](../historical/pre_vm/batch_tracking.py) required five games.
- The VM [early scorer](../src/score_tracking.py) includes the label `other`. The [earlier copy](../historical/pre_vm/score_tracking.py) excludes it. Use the [frozen evaluator](../experiments/frozen_mot_8dezkhqe/run.py) for the paper's final image evaluation. It scores players, goalkeepers and referees, excluding non-target categories.
- [vm-environment.txt](vm-environment.txt) is the original requirements snapshot. Treat it as a historical record. Separate runs used different environments. See [REPRODUCING.md](../REPRODUCING.md).
- The [index](../experiments/README.md) includes development attempts. The [experiment guide](EXPERIMENTS.md) identifies the final evaluations. A source file alone does not establish that a run completed.

## External dependencies

786 files in nested dependency folders were excluded from redistribution. These include TrackLab-related source trees (`prt`, `bp`, `sn`), YOLOX/ByteTrack modules, Eagle's engine and the panoramic run's dependencies. See the [download manifest](../scripts/P1a_download.sh), [TrackLab setup](../scripts/P1a_tracklab.sh), [tracker setup](../scripts/P1a_darkmyter.sh), [Eagle setup](../scripts/P1a_eagle.sh) and [panoramic setup](../scripts/P1a_soccertrack_half.sh) for original acquisition and adaptation steps. Third-party licenses and dataset access conditions apply.

The export covered Python and shell sources and one requirements file. It omitted run settings in other formats, private inputs, model weights, original predictions and generated outputs. Reproducing the full GPU evaluation requires those inputs and the environment described in the experiment guide.
