set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Running already. See $d/run.log"; exit 1; }
nohup .venv/bin/python -u "$d/study.py" > "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "PID $pid | Ctrl+C stops viewing only | tail -n 20 $d/run.log"
tail -n 4 -f --pid="$pid" "$d/run.log"
wait "$pid"
