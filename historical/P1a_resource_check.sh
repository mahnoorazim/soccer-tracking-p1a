#!/usr/bin/env bash
(
  cd "$HOME/soccer_tracking" || exit 1
  export YOLO_AUTOINSTALL=false UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
  .venv/bin/python -B -u - <<'PY'
from pathlib import Path
import ast, configparser, importlib.util as iu, json, shutil, subprocess, sys, zipfile
print("=== P1-A RESOURCE SUMMARY ===")
print("Python",sys.version.split()[0],"| disk free %.1f GiB"%(shutil.disk_usage(".").free/2**30))
def show(name,ok):
    print(name, "OK" if ok else "CHECK")
    return ok
checks=[]
try:
    import torch
    gpu=torch.cuda.is_available()
    if gpu:
        print("GPU",torch.cuda.get_device_name(0),"| total VRAM %.1f GiB"%(torch.cuda.get_device_properties(0).total_memory/2**30))
    checks.append(show("CUDA",gpu))
except Exception as e:
    print("GPU check failed",str(e)[:150]);checks.append(False)
for name in ["cv2","numpy","yaml","ultralytics","lap","SoccerNet","tracklab","sn_gamestate","trackeval"]:
    try: spec=iu.find_spec(name)
    except Exception: spec=None
    print(name,"found" if spec else "not found in .venv")
    if name in ["cv2","numpy","yaml","ultralytics","lap"]: checks.append(bool(spec))
    if name=="ultralytics" and spec and spec.origin:
        for cfg in ("bytetrack.yaml","botsort.yaml"):
            checks.append(show(cfg,(Path(spec.origin).parent/"cfg/trackers"/cfg).is_file()))
for name in ["src/paced_tracking.py","src/score_tracking.py","models/yolo11s.pt","models/yolo11n.pt"]:
    path=Path(name)
    present=show(name,path.is_file() and path.stat().st_size>0)
    if "yolo11n" not in name: checks.append(present)
try:
    cmd=["uv","run","--offline","--no-project","--python","3.12","src/score_tracking.py","--help"]
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
    checks.append(show("Offline uv scorer import",r.returncode==0))
    if r.returncode: print("Offline check inconclusive:",r.stderr.strip()[-240:])
except Exception as e:
    print("uv check:",str(e)[:130]);checks.append(False)
data=Path("data")
train=data/"tracking/train"
print("Train clip folders",sum(p.is_dir() for p in train.glob("SNMOT-*")))
def seq(text):
    ini=configparser.ConfigParser(interpolation=None)
    ini.read_string(text)
    return ini["Sequence"]
try:
    tree=ast.parse(Path("src/paced_tracking.py").read_text())
    names=next(ast.literal_eval(a.value) for a in tree.body if isinstance(a,ast.Assign) and any(getattr(t,"id",None)=="DEFAULT" for t in a.targets))
    checks.append(len(names)==len(set(names))==5)
    for n in names:
        try:
            p=train/n
            info=seq((p/"seqinfo.ini").read_text(encoding="utf-8-sig"))
            ids=sorted(int(f.stem) for f in (p/info["imDir"]).glob("*"+info["imExt"]) if f.stat().st_size)
            labels=all(f.is_file() and f.stat().st_size for f in (p/"gt/gt.txt",p/"gameinfo.ini"))
            ok=labels and float(info["frameRate"])==25 and len(ids)>0 and ids==list(range(1,int(info["seqLength"])+1))
            checks.append(show(f"{n} | {len(ids)} frames | annotation files {labels}",ok))
        except Exception as e: print(n,"CHECK",str(e)[:120]);checks.append(False)
except Exception as e: print("Check development list:",str(e)[:120]);checks.append(False)
print("Comparison preflight:", "basic checks passed" if all(checks) else "review checks above")
gsr=list(data.rglob("Labels-GameState.json"))
print("GSR label files",len(gsr),"| SNGS-060 present",any("SNGS-060" in str(f) for f in gsr))
print("Camera label files",len(list(data.rglob("Labels-cameras*.json"))),"| broadcast selection",(data/"broadcast_pilot/selection.json").is_file())
vids=[x for x in data.rglob("*") if x.suffix.lower() in {".mkv",".mp4",".avi"}]
print("Broadcast/video files",len(vids))
for f in vids[:3]:
    if not shutil.which("ffprobe"):
        print(f.name,"audio and fps unchecked (ffprobe unavailable)");break
    try:
        r=subprocess.run(["ffprobe","-v","error","-show_entries","stream=codec_type,avg_frame_rate:format=duration","-of","json",str(f)],capture_output=True,text=True,timeout=20,check=True)
        d=json.loads(r.stdout);streams=d.get("streams",[])
        print(f.name,"duration s",d.get("format",{}).get("duration"),"video rates",[s.get("avg_frame_rate") for s in streams if s.get("codec_type")=="video"],"audio",any(s.get("codec_type")=="audio" for s in streams))
    except Exception: print(f.name,"media metadata unavailable")
long=[]
def inspect(text,name,gt):
    s=seq(text);count=int(s["seqLength"]);fps=float(s["frameRate"])
    if count>10000 or count/fps>=2400:long.append((name,round(count/fps/60,1),gt))
for f in data.rglob("seqinfo.ini"):
    try:
        gt=f.parent/"gt/gt.txt"
        inspect(f.read_text(encoding="utf-8-sig"),str(f.parent),gt.is_file() and gt.stat().st_size>0)
    except Exception: print("Could not verify",f)
for f in data.rglob("*.zip"):
    try:
        with zipfile.ZipFile(f) as z:
            members={i.filename:i for i in z.infolist()}
            for n,item in members.items():
                if n.endswith("seqinfo.ini") and "__MACOSX" not in n and item.file_size<100000:
                    gt=members.get(n.removesuffix("seqinfo.ini")+"gt/gt.txt")
                    inspect(z.read(n).decode("utf-8-sig"),str(f)+"!"+n,bool(gt and gt.file_size))
    except Exception as e: print("Could not fully check",f,type(e).__name__)
print("Long sequences (source, minutes, nonempty GT file):",long or "none found via seqinfo.ini in data or local ZIPs")
print("A GT file still needs review for continuous reference IDs.")
print("=== END RESOURCE SUMMARY ===")
PY
)
