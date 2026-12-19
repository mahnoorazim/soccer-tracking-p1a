#!/usr/bin/env bash
(
  set -e
  cd "$HOME/soccer_tracking"
  dest=$(mktemp -d results/hussain_m_XXXXXXXX)
  cat > "$dest/run.py" <<'PY'
"""Adaptation of Inara Hussain's COMP 4900 notebook, cell 9, commit 36e15bc86ff3f53a81ac407a811b8f7703c3c2e1.
Same model and tracking options. Paced JPEGs, local person-only scores and frame deadlines.
"""
import csv, gc, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
from statistics import mean
os.environ['YOLO_AUTOINSTALL']='false'
import cv2, numpy as np, torch, ultralytics, yaml
from ultralytics import YOLO
out=Path(__file__).resolve().parent
pair=Path("results/tracker_pair_cQNGNMyA")
print("Run folder",out)
print("Resume from ~/soccer_tracking with .venv/bin/python -u",out/"run.py")
def save(p,obj):
    tmp=p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(p)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
if not torch.cuda.is_available(): raise SystemExit("CUDA unavailable")
weights=Path("resources/p1a_dec13/assets/yolo/yolo11m.pt")
if not weights.is_file() or sha(weights)!="d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95":
    raise SystemExit(f"Check downloaded YOLO11m weights at {weights}")
old=json.loads((pair/"settings.json").read_text())
for n in ("paced_tracking.py","score_tracking.py"):
    if not (out/n).exists():shutil.copyfile(pair/n,out/n)
sys.path.insert(0,str(out))
import paced_tracking as paced
if sha(out/"score_tracking.py")!=old["scorer_sha256"]:raise SystemExit("Prior scorer changed")
inputs={}
for item in old["clips"]:
    c=item["clip"]
    inputs[c]=paced.source(c)
    if len(inputs[c][0])!=item["frames"] or sha(paced.ROOT/c/"gt/gt.txt")!=item["gt_sha256"]:
        raise SystemExit("Prior clip or reference mismatch "+c)
if len(inputs)!=5:raise SystemExit("Expected the same five development clips")
uv=["uv","run","--python","3.12",str(out/"score_tracking.py")]
subprocess.run(uv+["--help"],check=True,stdout=subprocess.DEVNULL)
cfg=yaml.safe_load((Path(ultralytics.__file__).resolve().parent/"cfg/trackers/botsort.yaml").read_text())
cfg.update(track_high_thresh=0.33824964456239337,new_track_thresh=0.21144301345190655,
           track_buffer=60,match_thresh=0.22734550911325851,proximity_thresh=0.5945380911899254,
           appearance_thresh=0.4818211117541298,cmc_method="sparseOptFlow",frame_rate=30,
           lambda_=0.9896143462366406,conf_thres=0.3501265956918775,with_reid=True)
yamlpath=out/"hussain_botsort.yaml"
yamlpath.write_text(yaml.safe_dump(cfg))
det=dict(imgsz=1280,conf=0.30,iou=0.40,max_det=300,device=0,verbose=False,save=False)
gpu=torch.cuda.get_device_name(0)
settings=dict(pair=str(pair),gpu=gpu,ultralytics=ultralytics.__version__,torch=torch.__version__,
              cv2=cv2.__version__,model=str(weights),sha256=sha(weights),detector=det,config=cfg,
              source_fps=25,clips=old["clips"],stride=1,deadline_ms=2000,
              notes="25 FPS replay. Preserved notebook YAML including frame_rate=30. Track all classes, retain COCO person boxes. Local late-output scoring keeps every reference frame.")
if (out/"settings.json").is_file() and json.loads((out/"settings.json").read_text())!=settings:
    raise SystemExit("Settings changed. Start a separate run.")
save(out/"settings.json",settings)
if gpu!=old["gpu"] or ultralytics.__version__!=old["ultralytics"]:
    print("WARNING hardware or Ultralytics version differs from the first comparison")
def make_infer(shape,clip):
    model=YOLO(str(weights))
    blank=np.zeros(shape,np.uint8)
    for _ in range(5):
        model.predict(blank,imgsz=1280,device=0,verbose=False)
    torch.cuda.synchronize()
    count=0
    def infer(path):
        nonlocal count
        im=cv2.imread(str(path))
        if im is None:raise ValueError(f"Could not read {path}")
        res=model.track(im,tracker=str(yamlpath),persist=True,vid_stride=1,**det)[0]
        b=res.boxes
        tracks=[]
        if b is not None and b.id is not None:
            for row in b.data.cpu().tolist():
                x,y,r,bot,tid,conf,cls=row
                if int(cls)==0:
                    tracks.append([int(tid),x,y,r,bot,conf])
        torch.cuda.synchronize()
        count+=1
        if count==1:
            tr=model.predictor.trackers[0]
            encoder=getattr(tr,"encoder",None)
            if not getattr(tr.args,"with_reid",False) or encoder is None:
                raise RuntimeError("Requested BoT-SORT ReID encoder unavailable. Stopping to preserve the comparison.")
        if count%250==0: print(" ",clip,count,"frames")
        return tracks
    return infer
def replay(clip,files,shape):
    dest=out/"yolo11m"
    dest.mkdir(exist_ok=True)
    stream=dest/(clip+".jsonl")
    timing=dest/(clip+".timing.csv")
    pred=dest/(clip+".txt")
    marker=dest/(clip+".complete")
    if marker.exists() and timing.exists() and pred.exists():return
    infer=make_infer(shape,clip)
    with stream.open("w") as f:
        times=paced.replay(files,1,infer,f)
    del infer
    gc.collect()
    torch.cuda.empty_cache()
    paced.save(timing,times)
    with stream.open() as f,pred.open("w") as g:
        w=csv.writer(g)
        for line in f:
            r=json.loads(line)
            for tid,x,y,right,bottom,conf in r["tracks_id_x1_y1_x2_y2_conf"]:
                w.writerow([r["frame"],tid,f"{x:.2f}",f"{y:.2f}",f"{right-x:.2f}",f"{bottom-y:.2f}",f"{conf:.4f}",-1,-1,-1])
    marker.touch()
def evaluate(path,n):
    subprocess.run(uv+[str(path),"--stride","1"],stdout=subprocess.DEVNULL,check=True)
    metrics=json.loads(path.with_suffix(".stride1.metrics.json").read_text())
    if metrics["frames"]!=n:raise RuntimeError("Scored frame count mismatch")
    return metrics
def score_run(label,clip):
    d=(out if label=="yolo11m" else pair)/label
    n=len(inputs[clip][0])
    with (d/(clip+".timing.csv")).open() as f: times=list(csv.DictReader(f))
    if [int(t["frame"]) for t in times]!=list(range(1,n+1)):raise ValueError("Missing timing records")
    late={int(t["frame"]) for t in times if float(t["latency_ms"])>2000}
    pred=d/(clip+".txt")
    if label=="yolo11m":
        m=evaluate(pred,n)
    else:
        m=json.loads(pred.with_suffix(".stride1.metrics.json").read_text())
        if m["frames"]!=n:raise ValueError("Old score is not on every frame")
    if late:
        folder=out/"deadline"/label
        folder.mkdir(parents=True,exist_ok=True)
        p=folder/pred.name
        with pred.open() as a,p.open("w") as b:
            for line in a:
                if int(line.split(",",1)[0]) not in late:b.write(line)
        live=evaluate(p,n)
    else:live=m
    lag=[float(t["latency_ms"]) for t in times]
    return dict(run=label,clip=clip,frames=n,nonempty=sum(int(t["people"])>0 for t in times),
        rate=n/max(n/25,float(times[-1]["output_s"])),p95_ms=float(np.percentile(lag,95)),
        max_ms=max(lag),late=len(late),HOTA=m["HOTA"],IDF1=m["IDF1"],
        switches=m["ID switches"],DetA=m["DetA"],AssA=m["AssA"],precision=m["Precision (%)"],
        recall=m["Recall (%)"],HOTA_2s=live["HOTA"],IDF1_2s=live["IDF1"])
runs=["bytetrack","botsort","yolo11m"]
rows=[]
print("GPU",gpu,"| YOLO11m + BoT-SORT ReID | 25 FPS | 5 clips")
for i,(clip,(files,shape)) in enumerate(inputs.items(),1):
    print(f"[{i}/5] {clip}")
    replay(clip,files,shape)
    for label in runs:
        rows.append(score_run(label,clip))
    paced.save(out/"per_clip.csv",rows)
    print("HOTA",rows[-1]["HOTA"],"IDF1",rows[-1]["IDF1"],"late",rows[-1]["late"])
summary=[]
for label in runs:
    vals=[r for r in rows if r["run"]==label]
    summary.append({"run":label,**{k:round(mean(r[k] for r in vals),3) for k in
        ("HOTA","IDF1","HOTA_2s","IDF1_2s","rate","p95_ms","DetA","AssA","precision","recall")},
        "max_ms":round(max(r["max_ms"] for r in vals),2),
        **{k:sum(r[k] for r in vals) for k in ("late","frames","nonempty","switches")}})
paced.save(out/"summary.csv",summary)
print("\n=== YOLO11M SUMMARY ===")
print("5 equal-weight clip means. 2s scores keep all reference frames and omit late predictions.")
print((out/"summary.csv").read_text())
print("Saved",out)
PY
  nohup .venv/bin/python -u "$dest/run.py" > "$dest/run.log" 2>&1 < /dev/null &
  pid=$!
  echo "Log: $dest/run.log"
  echo "To check later: tail -n 25 ~/soccer_tracking/$dest/run.log"
  tail -n +1 --pid="$pid" -f "$dest/run.log"
  wait "$pid"
)
