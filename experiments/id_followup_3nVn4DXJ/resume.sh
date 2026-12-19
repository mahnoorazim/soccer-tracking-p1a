#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running. Check with tail -n 25 $d/run.log"; exit 1; }
touch "$d/run.log"
nohup results/tracklab_gsr_8kfyvshr/sn/.venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "P1a ID follow-up | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 36 $d/run.log"
echo "After interruption, resume the same folder with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
