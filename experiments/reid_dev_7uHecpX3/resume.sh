#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
d=$(cd "$(dirname "$0")" && pwd)
p="$PWD/results/tracklab_gsr_8kfyvshr"
py="$p/sn/.venv/bin/python"
test -x "$py" || { echo "Missing pilot interpreter $py"; exit 1; }
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
export PATH="$p/sn/.venv/bin:$PATH" TORCH_HOME="$p/torch" YOLO_CONFIG_DIR="$p/yolo"
export WANDB_MODE=disabled MPLBACKEND=Agg HYDRA_FULL_ERROR=1 YOLO_AUTOINSTALL=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
if ! "$py" -c 'import importlib.util as u,sys;sys.exit(0 if u.find_spec("torchreid") and u.find_spec("prtreid") else 1)'; then
  export PYTHONPATH="$p/bp:$p/prt"
fi
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running in $d"; exit 1; }
nohup "$py" -u "$d/run.py" >> "$d/run.log" 2>&1 < /dev/null &
pid=$!
echo "Appearance comparison | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 20 $d/run.log"
echo "Resume interrupted run with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
