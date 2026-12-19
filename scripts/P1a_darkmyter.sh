#!/usr/bin/env bash
(
  set -e
  cd "$HOME/soccer_tracking"
  dest=$(mktemp -d results/darkmyter_XXXXXXXX)
  cat > "$dest/run.py" <<'PY'
"""Hussain COMP 4900 notebook, cell 7, adapted to paced SoccerNet-Tracking JPEGs.
All classes enter the original ByteTrack. Only people enter MOT scoring.
No downloads, package changes or changes to old runs.
"""
import csv, gc, hashlib, json, os, re, shutil, sys, subprocess, zipfile
from pathlib import Path
from collections import Counter
from statistics import mean, median
from types import SimpleNamespace
os.environ["YOLO_AUTOINSTALL"]="false"
import numpy as np
out=Path(__file__).resolve().parent
print("Results",out)
print("Resume from ~/soccer_tracking with .venv/bin/python -u",out/"run.py")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,x):
    tmp=p.with_name(p.name+".part")
    tmp.write_text(json.dumps(x,indent=2))
    tmp.replace(p)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def check(test,msg):
    if not test:raise ValueError(msg)
pair=Path("results/tracker_pair_cQNGNMyA")
if not (out/"prior.json").exists():
    options=[p for p in Path("results").glob("hussain_m_*") if (p/"summary.csv").is_file() and
             (p/"settings.json").is_file() and read(p/"settings.json").get("pair")==str(pair)]
    check(options,"No completed matching YOLO11m comparison")
    save(out/"prior.json",str(max(options,key=lambda p:(p/"summary.csv").stat().st_mtime)))
prior=Path(read(out/"prior.json"))
print("Using",prior)
settings=read(pair/"settings.json")
check(read(prior/"settings.json")["clips"]==settings["clips"],"Clip mismatch")
for filename in ["paced_tracking.py","score_tracking.py"]:
    if not (out/filename).exists():shutil.copyfile(pair/filename,out/filename)
sys.path.insert(0,str(out))
import paced_tracking as paced
check(sha(out/"score_tracking.py")==settings["scorer_sha256"],"Scorer changed")
clips={}
for item in settings["clips"]:
    c=item["clip"]
    clips[c]=paced.source(c)
    check(len(clips[c][0])==item["frames"] and sha(paced.ROOT/c/"gt/gt.txt")==item["gt_sha256"],"Check "+c)
check(len(clips)==5,"Expected 5 clips")
def audit(folder,clip):
    n=len(clips[clip][0])
    times=rows(folder/(clip+".timing.csv"))
    check([int(t["frame"]) for t in times]==list(range(1,n+1)),"Timing mismatch "+clip)
    ids=[set() for _ in range(n)]
    with (folder/(clip+".txt")).open() as f:
        for row in csv.reader(f):
            frame,tid=int(row[0]),int(row[1])
            check(1<=frame<=n and tid not in ids[frame-1],"Duplicate ID or bad frame")
            ids[frame-1].add(tid)
    with (folder/(clip+".jsonl")).open() as f:
        seen=0
        for i,line in enumerate(f):
            v=json.loads(line)
            raw=[t[0] for t in v["tracks_id_x1_y1_x2_y2_conf"]]
            check(v["frame"]==i+1 and set(raw)==ids[i] and len(raw)==len(ids[i])==int(times[i]["people"]),
                  f"JSON/MOT/count mismatch {clip} at {i+1}")
            seen+=1
    check(seen==n,"Missing frames")
    lengths=Counter(i for frame in ids for i in frame)
    m=read(folder/(clip+".stride1.metrics.json"))
    check(m["frames"]==n,"Score length mismatch")
    return dict(run=folder.name,clip=clip,IDSW=m["ID switches"],unique_ids=len(lengths),
        observations=sum(lengths.values()),median_frames_per_id=median(lengths.values()) if lengths else 0,
        one_frame_ids=sum(x==1 for x in lengths.values()),
        all_ids_changed=sum(bool(a and b and not (a & b)) for a,b in zip(ids,ids[1:])),
        late=sum(float(t["latency_ms"])>2000 for t in times))
previous=rows(prior/"summary.csv")
audits=[]
def describe(label,group):
    print(label,"switches",sum(a["IDSW"] for a in group),"| IDs across clips",sum(a["unique_ids"] for a in group),
          "| median of clip medians (frames/ID)",median(a["median_frames_per_id"] for a in group),
          "| full ID changes",sum(a["all_ids_changed"] for a in group))
print("=== SAVED TRACK CHECK ===")
for r in previous:
    label=r["run"]
    folder=(prior if label=="yolo11m" else pair)/label
    group=[audit(folder,c) for c in clips]
    check(sum(a["IDSW"] for a in group)==int(r["switches"]) and sum(a["late"] for a in group)==int(r["late"]),"Totals differ from prior summary")
    describe(label,group)
    if label=="yolo11m":print("Per-clip switches",[(a["clip"],a["IDSW"]) for a in group])
    audits+=group
paced.save(out/"ids.csv",audits)
print("Saved frame IDs, counts and totals agree.")
import cv2, torch, ultralytics
from ultralytics import YOLO
check(torch.cuda.is_available(),"No CUDA device")
assets=Path("resources/p1a_dec13")
weights=assets/"assets/darkmyter/yolov8l-football-players.pt"
check(sha(weights)=="232b4aef4267ff84ae0880e17b9a71dd6cdbe6249efc8563d44c9d748456f439","Unexpected football weights")
# Load only the four verified tracker modules. Preserve the downloaded archive.
hashes={"basetrack":"c938afcf7c516bba4a77155c2499fcae6f926df7a2faa6f73a4be1b073f9bb2d",
"byte_tracker":"7cecdcdd7998103969a4ba1772f4c9fb5560fd5eef05ca03e0d2df28346ca50b",
"kalman_filter":"9842d0dd9957c97e312d42e5789441add55082066d87cc051ac768143a46eb39",
"matching":"2f54bf0c183f577087391901562ae2bcd3c01633a3e077bd5d4168fafbd899a6"}
lib=out/"yolox/tracker"
lib.mkdir(parents=True,exist_ok=True)
for d in (lib,lib.parent):(d/"__init__.py").touch()
with zipfile.ZipFile(assets/"sources/ByteTrack.zip") as z:
    for name,h in hashes.items():
        raw=z.read(next(k for k in z.namelist() if k.endswith("/yolox/tracker/"+name+".py")))
        check(hashlib.sha256(raw).hexdigest()==h,"ByteTrack source mismatch "+name)
        code=re.sub(r"np\.float\b","float",raw.decode())
        code=code.replace("from cython_bbox import bbox_overlaps as bbox_ious","from .overlap import bbox_ious")
        (lib/(name+".py")).write_text(code)
# Inclusive pixel coordinates for ByteTrack, continuous coordinates for notebook reassignment.
(lib/"overlap.py").write_text("""import numpy as np
def bbox_ious(a,b,pad=1.0):
    lo=np.maximum(a[:,None,:2],b[None,:,:2])
    hi=np.minimum(a[:,None,2:],b[None,:,2:])
    overlap=np.maximum(hi-lo+pad,0).prod(axis=2)
    aa=np.maximum(a[:,2:]-a[:,:2]+pad,0).prod(axis=1)
    ab=np.maximum(b[:,2:]-b[:,:2]+pad,0).prod(axis=1)
    return overlap/np.maximum(aa[:,None]+ab[None,:]-overlap,1e-12)
""")
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracker.basetrack import BaseTrack
from yolox.tracker.overlap import bbox_ious
args=SimpleNamespace(track_thresh=.25,track_buffer=30,match_thresh=.8,aspect_ratio_thresh=3.,min_box_area=1.,mot20=False)
gpu=torch.cuda.get_device_name(0)
params=dict(weights=str(weights),gpu=gpu,torch=str(torch.__version__),ultralytics=ultralytics.__version__,
    cv2=cv2.__version__,frames="25 FPS, every frame",config=vars(args),clips=settings["clips"],imgsz=640,
    conf=.25,iou=.7,deadline_ms=2000,scoring="People only. Keep GT when late.",source="d1bf0191adff59bc8fcfeaa0b33d3d1642552a99",
    changes="NumPy overlap, detector boxes mapped by best IoU, paced JPEG input, per-frame JSON output")
if (out/"settings.json").exists():check(read(out/"settings.json")==params,"Settings changed")
save(out/"settings.json",params)
if gpu!=settings["gpu"] or ultralytics.__version__!=settings["ultralytics"]:print("WARNING: GPU or Ultralytics differs from previous run")
uv=["uv","run","--python","3.12",str(out/"score_tracking.py")]
subprocess.run(uv+["--help"],check=True,stdout=subprocess.DEVNULL)
folder=out/"darkmyter"
folder.mkdir(exist_ok=True)
def make_infer(shape):
    model=YOLO(str(weights))
    names={str(v).lower().strip():int(k) for k,v in model.names.items()}
    print("Model classes",names)
    check(all(k in names for k in ["player","goalkeeper","referee","ball"]),"Review checkpoint class list")
    people={names[k] for k in ("player","goalkeeper","referee")}
    def detect(im):return model.predict(im,imgsz=640,device=0,verbose=False,conf=.25,iou=.7)[0].boxes.data.cpu().numpy()
    for _ in range(5):detect(np.zeros(shape,np.uint8))
    BaseTrack._count=0
    tracker=BYTETracker(args,frame_rate=25)
    torch.cuda.synchronize()
    index=0
    def infer(path):
        nonlocal index
        image=cv2.imread(str(path))
        if image is None:raise ValueError(str(path))
        boxes=detect(image)
        found={}
        if len(boxes):
            arr=boxes[:,:5].astype(float)
            arr[:,:4]=np.trunc(arr[:,:4])
            active=tracker.update(arr,image.shape,image.shape)
            if active:
                matrix=bbox_ious(np.asarray([obj.tlbr for obj in active]),arr[:,:4],0)
                for i,j in enumerate(matrix.argmax(axis=1)):
                    if matrix[i,j]>0:found[j]=int(active[i].track_id)
        tracks=[[tid,*boxes[j,:5].tolist()] for j,tid in found.items() if int(boxes[j,5]) in people]
        torch.cuda.synchronize()
        index+=1
        if index%250==0:print("  processed",index)
        return tracks
    return infer
def score(file):
    subprocess.run(uv+[str(file),"--stride","1"],check=True,stdout=subprocess.DEVNULL)
    return read(file.with_suffix(".stride1.metrics.json"))
results=[]
for number,(clip,(files,shape)) in enumerate(clips.items(),1):
    print(f"[{number}/5] {clip}")
    log=folder/(clip+".jsonl")
    timing=folder/(clip+".timing.csv")
    if not (timing.exists() and log.exists()):
        infer=make_infer(shape)
        with log.open("w") as stream:times=paced.replay(files,1,infer,stream)
        del infer
        gc.collect()
        torch.cuda.empty_cache()
        tmp=timing.with_suffix(".tmp")
        paced.save(tmp,times)
        tmp.replace(timing)
    times=rows(timing)
    late={int(r["frame"]) for r in times if float(r["latency_ms"])>2000}
    pred=folder/(clip+".txt")
    due=out/"deadline"/pred.name
    due.parent.mkdir(exist_ok=True)
    with log.open() as src,pred.open("w") as fp,due.open("w") as fl:
        full,live=csv.writer(fp),csv.writer(fl)
        for line in src:
            r=json.loads(line)
            for tid,x,y,right,bottom,conf in r["tracks_id_x1_y1_x2_y2_conf"]:
                row=[r["frame"],tid,f"{x:.2f}",f"{y:.2f}",f"{right-x:.2f}",f"{bottom-y:.2f}",f"{conf:.4f}",-1,-1,-1]
                full.writerow(row)
                if r["frame"] not in late:live.writerow(row)
    q=score(pred)
    live=score(due) if late else q
    check(q["frames"]==live["frames"]==len(files),"Scoring frames changed")
    a=audit(folder,clip)
    audits.append(a)
    lag=[float(r["latency_ms"]) for r in times]
    results.append(dict(clip=clip,HOTA=q["HOTA"],IDF1=q["IDF1"],HOTA_2s=live["HOTA"],IDF1_2s=live["IDF1"],
        rate=len(files)/max(len(files)/25,float(times[-1]["output_s"])),p95_ms=float(np.percentile(lag,95)),
        DetA=q["DetA"],AssA=q["AssA"],precision=q["Precision (%)"],recall=q["Recall (%)"],max_ms=max(lag),
        late=len(late),frames=len(files),nonempty=sum(int(t["people"])>0 for t in times),switches=q["ID switches"]))
    paced.save(out/"ids.csv",audits)
    paced.save(out/"per_clip.csv",results)
    print("HOTA",q["HOTA"],"IDF1",q["IDF1"],"late",len(late))
summary={"run":"darkmyter"}
for k in previous[0]:
    if k=="run":continue
    v=[r[k] for r in results]
    summary[k]=sum(v) if k in ("frames","switches","late","nonempty") else round(max(v) if k=="max_ms" else mean(v),3)
paced.save(out/"summary.csv",previous+[summary])
print("\n=== DARKMYTER SUMMARY ===")
for name in [r["run"] for r in previous]+["darkmyter"]:
    group=[a for a in audits if a["run"]==name]
    describe(name,group)
    if name=="yolo11m":print("YOLO11m switches by clip",[(a["clip"],a["IDSW"]) for a in group])
print((out/"summary.csv").read_text())
print("Saved",out)
PY
  nohup .venv/bin/python -u "$dest/run.py" > "$dest/run.log" 2>&1 < /dev/null &
  pid=$!
  echo "To check later: tail -n 25 ~/soccer_tracking/$dest/run.log"
  tail -n +1 --pid="$pid" -f "$dest/run.log"
  wait "$pid"
)
