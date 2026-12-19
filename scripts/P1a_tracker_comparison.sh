#!/usr/bin/env bash
(
  set -e
  cd "$HOME/soccer_tracking"
  mkdir -p results
  run_dir=$(mktemp -d results/tracker_pair_XXXXXXXX)
  cat > "$run_dir/run.py" <<'PY'
"""Matched development comparison. Run from the project root. Re-run this file to resume."""
import csv, gc, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, BadZipFile

out = Path(__file__).resolve().parent
print("Run folder:",out)
print("Resume from ~/soccer_tracking with: .venv/bin/python -u",out/"run.py")
def save(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Check the parts of the resource inventory that were not visible in the pasted output.
import torch
print("=== RESOURCE CHECK ===")
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU available. Check the VM session.")
gpu=torch.cuda.get_device_name(0)
free=shutil.disk_usage(".").free/2**30
print("GPU:",gpu,"| free disk GiB:",round(free,1))
if free<0.5:
    raise SystemExit("Less than 0.5 GiB free for new outputs.")
data=Path("data")
train=data/"tracking/train"
print("Extracted train sequences:",sum(p.is_dir() for p in train.glob("SNMOT-*")))
print("GSR label files:",sum(1 for p in data.rglob("Labels-GameState.json")))
candidates=[]
def check_ini(text,name,gt):
    m=re.search(r"(?im)^\s*seqLength\s*=\s*(\d+)",text)
    if m and int(m[1])>10000:
        candidates.append(dict(source=name,frames=int(m[1]),gt_file_present=gt))
for path in data.rglob("seqinfo.ini"):
    check_ini(path.read_text(errors="replace"),str(path),(path.parent/"gt/gt.txt").is_file())
for path in (data/"tracking").rglob("*.zip"):
    try:
        with ZipFile(path) as arc:
            names=set(arc.namelist())
            for n in sorted(names):
                if n.endswith("seqinfo.ini") and "__MACOSX" not in n:
                    check_ini(arc.read(n).decode(errors="replace"),f"{path}!{n}",n[:-11]+"gt/gt.txt" in names)
    except (OSError,BadZipFile,RuntimeError) as e:
        print("Archive not checked:",path,e)
print("Long sequence candidates (verify duration and IDs):",candidates or "none found in local metadata")
save(out/"long_sequences.json",candidates)
if not shutil.which("uv"):
    raise SystemExit("uv is unavailable in this shell. Send the resource check and this message.")
os.environ["YOLO_AUTOINSTALL"]="false"
import cv2, numpy as np, ultralytics, yaml
from ultralytics import YOLO
for name in ["paced_tracking.py","score_tracking.py"]:
    if not (out/name).exists():
        shutil.copyfile(Path("src")/name,out/name)
sys.path.insert(0,str(out))
import paced_tracking as paced
scorer=["uv","run","--python","3.12",str(out/"score_tracking.py")]
print("Checking TrackEval with the earlier uv command...")
subprocess.run(scorer+["--help"],check=True,stdout=subprocess.DEVNULL)
print("TrackEval scorer ready")
clips=list(paced.DEFAULT)
if len(clips)!=5 or len(set(clips))!=5 or paced.CONFIG["D"]!=("yolo11s",640,1):
    raise SystemExit(f"Inspect paced defaults: {clips}, {paced.CONFIG}")
prior=Path("results/batch_20261208_155920/clips.json")
if prior.exists() and set(json.loads(prior.read_text()))!=set(clips):
    print("NOTE: Dec 8 batch differs. Using the five paced development clips only.")
inputs={}
manifest=[]
for clip in clips:
    files,shape=paced.source(clip)
    base=train/clip
    if not (base/"gt/gt.txt").is_file():
        raise SystemExit(f"Missing ground truth for {clip}")
    meta=(base/"gameinfo.ini").read_text(encoding="utf-8-sig")
    match=re.search(r"(?im)^\s*gameID\s*=\s*([^\s;]+)",meta)
    manifest.append(dict(clip=clip,game=match[1] if match else "unknown",frames=len(files),
                         gt_sha256=digest(base/"gt/gt.txt")))
    inputs[clip]=(files,shape)
print("Development clips:",[(r["clip"],r["game"]) for r in manifest])
weights=Path("models/yolo11s.pt")
trackers=["bytetrack","botsort"]
configs={}
for name in trackers:
    src=Path(ultralytics.__file__).resolve().parent/"cfg/trackers"/(name+".yaml")
    opts=yaml.safe_load(src.read_text())
    if opts["tracker_type"]!=name:
        raise SystemExit(f"Check tracker file {src}")
    if name=="botsort":
        opts["with_reid"]=False
    configs[name]=opts
settings=dict(clips=manifest,gpu=gpu,ultralytics=str(ultralytics.__version__),torch=str(torch.__version__),
    cv2=cv2.__version__,weight_sha256=digest(weights),detector="yolo11s",imgsz=640,conf=0.1,
    classes=[0],stride=1,source_fps=25,trackers=configs,scorer_sha256=digest(out/"score_tracking.py"),
    description="Individual image-space tracker runs. No pitch mapping, live gate or appearance ReID.")
if (out/"settings.json").exists() and json.loads((out/"settings.json").read_text())!=settings:
    raise SystemExit("Run inputs changed. Start a new comparison rather than mixing runs.")
save(out/"settings.json",settings)
for name in trackers:
    (out/(name+".yaml")).write_text(yaml.safe_dump(configs[name]))

def make_tracker(name,shape):
    model=YOLO(str(weights))
    blank=np.zeros(shape,dtype=np.uint8)
    for _ in range(5):
        model.predict(blank,imgsz=640,device=0,verbose=False)
    torch.cuda.synchronize()
    def infer(path):
        im=cv2.imread(str(path))
        if im is None:
            raise ValueError(f"Could not read {path}")
        boxes=model.track(im,persist=True,tracker=str(out/(name+".yaml")),imgsz=640,
                          conf=0.10,classes=[0],device=0,verbose=False)[0].boxes
        tracks=[]
        if boxes.id is not None:
            for box,tid,conf in zip(boxes.xyxy.cpu().tolist(),boxes.id.int().cpu().tolist(),boxes.conf.cpu().tolist()):
                tracks.append([tid,*box,conf])
        torch.cuda.synchronize()
        return tracks
    return infer

def export(source,dest):
    with source.open() as f,dest.open("w") as g:
        w=csv.writer(g)
        for line in f:
            record=json.loads(line)
            for tid,x,y,r,b,conf in record["tracks_id_x1_y1_x2_y2_conf"]:
                w.writerow([record["frame"],tid,f"{x:.2f}",f"{y:.2f}",f"{r-x:.2f}",f"{b-y:.2f}",f"{conf:.4f}",-1,-1,-1])

metrics=["HOTA","IDF1","DetA","AssA","ID switches","Precision (%)","Recall (%)","Predicted people per frame"]
rows=[]
print("Running 10 paced clips | YOLO11s 640 | no ReID | fresh tracker per clip")
for i,item in enumerate(manifest):
    clip=item["clip"]
    files,shape=inputs[clip]
    for name in (trackers if i%2==0 else trackers[::-1]):
        dest=out/name
        dest.mkdir(exist_ok=True)
        print(f"[{len(rows)+1}/10] {clip} {name}",flush=True)
        stream=dest/(clip+".jsonl")
        timing=dest/(clip+".timing.json")
        if not (timing.exists() and stream.exists()):
            infer=make_tracker(name,shape)
            with stream.open("w") as f:
                times=paced.replay(files,1,infer,f)
            del infer
            gc.collect()
            torch.cuda.empty_cache()
            if len(times)!=len(files):
                raise RuntimeError("Incomplete replay")
            paced.save(dest/(clip+".timing.csv"),times)
            t=paced.summary(times,len(files)/25)
            t["nonempty_frames"]=sum(r["people"]>0 for r in times)
            save(timing,t)
        else:
            print("Using saved replay")
            t=json.loads(timing.read_text())
        pred=dest/(clip+".txt")
        export(stream,pred)
        scores={}
        for stride in [1,2]:
            subprocess.run(scorer+[str(pred),"--root",str(train),"--stride",str(stride)],
                           check=True,stdout=subprocess.DEVNULL)
            m=json.loads(pred.with_suffix(f".stride{stride}.metrics.json").read_text())
            if m["frames"]!=len(files[::stride]):
                raise RuntimeError("Score frame count mismatch")
            scores[stride]=m
        row=dict(clip=clip,game=item["game"],tracker=name,**t,**{k:scores[1][k] for k in metrics},
                 odd_HOTA=scores[2]["HOTA"],odd_IDF1=scores[2]["IDF1"])
        rows.append(row)
        paced.save(out/"per_clip.csv",rows)
        print(f"  HOTA {row['HOTA']} | IDF1 {row['IDF1']} | p95 {t['p95_ms']} ms | late {t['over_2s']}")
summary=[]
for name in trackers:
    r=[x for x in rows if x["tracker"]==name]
    keys=metrics+["odd_HOTA","odd_IDF1","rate_hz","processing_p95_ms","p95_ms"]
    summary.append(dict(tracker=name,clips=len(r),**{"mean_"+k:round(mean(x[k] for x in r),3) for k in keys},
        worst_ms=max(x["max_ms"] for x in r),late_total=sum(x["over_2s"] for x in r),
        outputs=sum(x["outputs"] for x in r),nonempty=sum(x["nonempty_frames"] for x in r),
        id_switches_total=sum(x["ID switches"] for x in r)))
paced.save(out/"summary.csv",summary)
print("\n=== TRACKER COMPARISON SUMMARY ===")
print("GPU",gpu,"| disk GiB at start",round(free,1),"| long sequence candidates",candidates or "none found")
print("Person boxes | 5 train clips | equal clip means | all frames except odd_*")
print((out/"summary.csv").read_text().strip())
for clip in clips:
    pair={x["tracker"]:x for x in rows if x["clip"]==clip}
    print(clip,"BoT-SORT minus ByteTrack",*(f"{k} {pair['botsort'][k]-pair['bytetrack'][k]:+.2f}" for k in ["HOTA","IDF1","ID switches"]))
print("Saved",out)
PY
  .venv/bin/python -u "$run_dir/run.py"
)
