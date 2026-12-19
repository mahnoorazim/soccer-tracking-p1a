#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already active. Check with tail -n 20 $d/run.log"; exit 1; }
touch "$d/run.log"
nohup .venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "P1a section 9 | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 12 $d/run.log"
echo "Summary: cat $d/summary.txt"
echo "If interrupted, restart the read-only scan with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
