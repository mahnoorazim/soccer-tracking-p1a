#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
dest=$(dirname "$0")
touch "$dest/run.log"
exec 9>"$dest/active.lock"
flock -n 9 || { echo "Already running. See $dest/run.log"; exit 1; }
nohup .venv/bin/python -u "$dest/run.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Started PID $pid. Ctrl+C stops the display only."
echo "Check later with tail -n 20 ~/soccer_tracking/$dest/run.log"
echo "Resume after interruption with bash ~/soccer_tracking/$dest/resume.sh"
tail -n 2 --pid="$pid" -f "$dest/run.log"
wait "$pid"
