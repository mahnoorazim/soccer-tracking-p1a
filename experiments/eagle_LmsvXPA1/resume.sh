#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
dest=$(dirname "$0")
exec 9>"$dest/active.lock"
flock -n 9 || { echo "Already running. See $dest/run.log"; exit 1; }
nohup .venv/bin/python -u "$dest/run.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Eagle started with PID $pid"
echo "Check progress later with  tail -n 25 ~/soccer_tracking/$dest/run.log"
echo "Resume after an error with  bash ~/soccer_tracking/$dest/resume.sh"
echo "Ctrl+C stops viewing this log. To stop the experiment itself, use kill $pid while it is running."
tail -n 20 --pid="$pid" -f "$dest/run.log"
wait "$pid"
