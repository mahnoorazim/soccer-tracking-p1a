#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already active. See $d/run.log"; exit 1; }
touch "$d/run.log"
nohup .venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 26 $d/run.log"
echo "If interrupted, resume with bash $d/resume.sh"
tail --pid="$pid" -n 4 -f "$d/run.log"
wait "$pid"
