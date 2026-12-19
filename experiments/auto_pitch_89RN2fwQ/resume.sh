#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
d=$(cd "$(dirname "$0")" && pwd)
pilot="$HOME/soccer_tracking/results/tracklab_gsr_8kfyvshr"
py="$pilot/sn/.venv/bin/python"
test -x "$py" || { echo "TrackLab interpreter missing: $py"; exit 1; }
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running in $d"; exit 1; }
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH CONDA_PREFIX
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PATH="$pilot/sn/.venv/bin:$PATH"
nohup "$py" -u "$d/run.py" >> "$d/run.log" 2>&1 < /dev/null &
pid=$!
echo "Automatic pitch pilot | PID $pid | Ctrl+C stops viewing only"
echo "Check progress with tail -n 18 $d/run.log"
echo "Resume after interruption with bash $d/resume.sh"
tail --pid="$pid" -n 2 -f "$d/run.log"
wait "$pid"
