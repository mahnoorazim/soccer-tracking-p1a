#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
dest=$(dirname "$0")
touch "$dest/run.log"
exec 9>"$dest/run.lock"
flock -n 9 || { echo "Already running. See $dest/run.log"; exit 1; }
nohup .venv/bin/python -u "$dest/watch.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "TrackLab started | PID $pid"
echo "Check later with  tail -n 35 ~/soccer_tracking/$dest/run.log"
echo "Retry after failure with  bash ~/soccer_tracking/$dest/resume.sh"
echo "Ctrl+C stops watching only. To stop this run while active use kill $pid"
tail --pid="$pid" -n 2 -f "$dest/run.log"
wait "$pid"
