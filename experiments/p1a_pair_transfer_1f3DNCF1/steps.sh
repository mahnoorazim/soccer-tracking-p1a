#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
echo "1/2 Verifying 44 saved validation clips. No inference in this stage."
ok=1
if [ ! -s "$d/replication.txt" ]; then
    .venv/bin/python -u "$d/broadcast.py" validation || { echo "Saved replay needs attention. Continuing the separate paced test."; ok=0; }
fi
echo "2/2 Loading one different first half via the existing approved VM login, then two 10-minute passes."
.venv/bin/python -u "$d/broadcast.py" run
{
    if [ -s "$d/replication.txt" ]; then cat "$d/replication.txt"; else echo "Stage 1 needs attention. See run.log"; fi
    cat "$d/broadcast.txt"
    echo "Saved $d"
} > "$d/summary.txt"
echo "Complete. Both summaries available with cat $d/summary.txt"
if [ "$ok" -ne 1 ]; then echo "Check the stage 1 error above."; exit 1; fi
