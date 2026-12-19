#!/usr/bin/env bash
set -eu
umask 077
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already active. See $d/run.log"; exit 1; }
touch "$d/run.log"
nohup bash "$d/steps.sh" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "PID $pid | Ctrl+C stops log viewing only"
echo "Progress  tail -n 12 $d/run.log"
echo "Summary   cat $d/summary.txt"
echo "Resume    bash $d/resume.sh"
tail --pid="$pid" -n 5 -f "$d/run.log"
wait "$pid"
