#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
d=$(cd "$(dirname "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 YOLO_AUTOINSTALL=false
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running in $d"; exit 1; }
nohup .venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 < /dev/null &
pid=$!
echo "M7 sensitivity and cost | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 45 $d/run.log"
echo "Resume or restart the interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
