import subprocess, os, sys, time, signal
from pathlib import Path
out=Path(__file__).resolve().parent
path=out/"details.log"
def summary():
    return path.read_bytes()[-10000:].decode("utf-8","replace").splitlines()
with path.open("wb") as log:
    proc=subprocess.Popen([sys.executable,"-u",str(out/"run.py")],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
def stop(*args):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
signal.signal(signal.SIGTERM,stop)
start=time.monotonic()
print("Running TrackLab | updates every 30 seconds")
while proc.poll() is None:
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        lines=[s.strip() for s in summary() if s.strip()]
        line=lines[-1] if lines else "Preparing environment"
        print("Running |",round(time.monotonic()-start),"seconds |",line[:160])
lines=summary()
if proc.returncode or not (out/"summary.json").is_file():
    print("=== TRACKLAB STOPPED ===")
    print("\n".join(lines[-22:]))
    print("Details",path)
    sys.exit(1)
print("=== TRACKLAB GSR SUMMARY ===")
print((out/"summary.json").read_text().strip())
print("Saved",out)
