#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/broadcast_pair_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Offline video source replayed at 25 FPS. Both trackers use current and past frames only.
Label groups are used for measurement after inference. No model training or downloads.
"""
import bisect,csv,gc,hashlib,json,os,re,shutil,sys,time,zipfile
from pathlib import Path
from types import SimpleNamespace
os.environ["YOLO_AUTOINSTALL"]="false"
import cv2,numpy as np,torch,ultralytics
from ultralytics import YOLO
out=Path(__file__).resolve().parent
print("Run directory",out)
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(file,rows):
    tmp=file.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(file)
def dump(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")
check(torch.cuda.is_available(),"CUDA unavailable")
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
def make_dark(shape):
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
    def infer(image):
        nonlocal index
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
        return tracks
    return infer

yolo=Path("models/yolo11s.pt")
check(yolo.is_file(),"Missing YOLO11s checkpoint")
tracker_cfg=Path(ultralytics.__file__).resolve().parent/"cfg/trackers/bytetrack.yaml"
shutil.copyfile(tracker_cfg,out/"bytetrack.yaml")
def make_byte(shape):
    model=YOLO(str(yolo))
    blank=np.zeros(shape,np.uint8)
    for _ in range(5):
        model.predict(blank,imgsz=640,device=0,verbose=False)
    torch.cuda.synchronize()
    def infer(im):
        b=model.track(im,persist=True,tracker=str(out/"bytetrack.yaml"),imgsz=640,conf=.10,classes=[0],device=0,verbose=False)[0].boxes
        tracks=[]
        if b.id is not None:
            for xy,tid,conf in zip(b.xyxy.cpu().tolist(),b.id.int().cpu().tolist(),b.conf.cpu().tolist()):
                tracks.append([int(tid),*xy,float(conf)])
        torch.cuda.synchronize()
        return tracks
    return infer
# Score the visually different broadcast views separately. All comparisons are on
# identical tracked outputs, with the wide-view rule applied only at emission.
FPS=25
START=240*FPS
N=180*FPS
groups=["live_center","replay","staff","live_closeup","other"]
def load_intervals(label_file):
    a=[x for x in json.loads(label_file.read_text(encoding="utf-8-sig"))["annotations"]
       if x["gameTime"].strip().split(" - ")[0]=="1"]
    a.sort(key=lambda x:int(x["position"]))
    ends=[int(x["position"]) for x in a]
    check(ends[0]<START*40 and ends[-1]>=(START+N)*40,"Incomplete annotation window")
    def group(x):
        if x.get("replay")=="replay":return "replay"
        if x.get("replay")!="real-time":return "other"
        return {"Main camera center":"live_center","Close-up side staff":"staff",
                "Close-up player or field referee":"live_closeup"}.get(x["label"],"other")
    # SoccerNet replay intervals run from the preceding change to this annotation.
    return [group(a[bisect.bisect_right(ends,40*(START+i))]) for i in range(N)]
def measurements(image,tracks):
    thumb=cv2.resize(image,(192,108),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(thumb,cv2.COLOR_BGR2HSV)
    green=float(np.mean(cv2.inRange(hsv,(30,35,30),(90,255,255))>0))
    heights=[(b[4]-b[2])/image.shape[0] for b in tracks]
    med=float(np.median(heights)) if heights else 0.
    keep=len(tracks)>=6 and green>=.30 and med<=.25
    return green,med,keep
def replay(name,make,video):
    timing=out/(name+"_timing.csv")
    log=out/(name+".jsonl")
    if timing.exists() and log.exists():
        with timing.open() as f:
            rows=list(csv.DictReader(f))
        check(len(rows)==N,"Unexpected checkpoint length")
        print(name,"reusing completed run")
        return rows
    cap=cv2.VideoCapture(str(video))
    check(cap.isOpened(),"Video did not open")
    check(abs(cap.get(cv2.CAP_PROP_FPS)-FPS)<.01,"Expected 25 FPS video")
    h,w=(int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_WIDTH))
    check(cap.set(cv2.CAP_PROP_POS_FRAMES,START) and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-START)<.5,"Could not seek to 04:00")
    print(name,"warming up on blank frames at",w,"x",h)
    infer=make((h,w,3))
    rows=[]
    print(name,"starting 180 seconds at 25 FPS")
    with log.open("w") as f:
        start=time.perf_counter()
        for i in range(N):
            target=start+i/FPS
            wait=target-time.perf_counter()
            if wait>0:time.sleep(wait)
            begin=time.perf_counter()
            ok,im=cap.read()
            check(ok,f"Could not decode frame {i+START}")
            pts=float(cap.get(cv2.CAP_PROP_POS_MSEC))
            expected=(START+i)*40
            if np.isfinite(pts) and pts>0 and abs(pts-expected)>120:
                raise RuntimeError(f"Video time mismatch at {i}: {pts} vs {expected} ms")
            tracks=infer(im)
            green,med,keep=measurements(im,tracks)
            f.write(json.dumps(dict(frame0=i+START,time_ms=expected,keep=keep,tracks=tracks))+"\n")
            f.flush()
            done=time.perf_counter()
            rows.append(dict(frame0=i+START,pts_ms=pts,people=len(tracks),green=green,median_height=med,keep=int(keep),
                output_s=done-start,latency_ms=1000*(done-target),processing_ms=1000*(done-begin)))
            if (i+1)%750==0:print(name,i+1,"/",N,"frames | elapsed",round(done-start,1),"s")
    cap.release()
    del infer
    gc.collect()
    torch.cuda.empty_cache()
    save(timing,rows)
    return rows
def score(name,rows,tags):
    check(len(tags)==len(rows)==N and all(int(row["frame0"])==START+i for i,row in enumerate(rows)),"Frame mismatch")
    lag=np.array([float(row["latency_ms"]) for row in rows])
    raw=np.array([int(row["people"])>0 for row in rows])
    filtered=np.array([bool(int(row["keep"])) for row in rows])
    shown=[]
    for label in groups:
        mask=np.asarray(tags)==label
        n=int(mask.sum())
        if n==0:continue
        def rate(x):return round(100*float(x[mask].mean()),2)
        shown.append(dict(method=name,group=label,frames=n,raw_count=int(raw[mask].sum()),filtered_count=int(filtered[mask].sum()),
            raw_pct=rate(raw),filtered_pct=rate(filtered),filtered_within_2s_pct=rate(filtered&(lag<=2000))))
    assert sum(s["frames"] for s in shown)==N
    info=dict(method=name,frames=N,rate_hz=round(N/max(N/FPS,float(rows[-1]["output_s"])),3),
        p95_ms=round(float(np.percentile(lag,95)),1),max_ms=round(float(lag.max()),1),over_2s=int(sum(lag>2000)))
    return info,shown

def main():
    path=Path("data/broadcast_pilot/videos")
    videos=[p for p in path.rglob("1_720p.mkv") if "chelsea" in str(p).lower() and "burnley" in str(p).lower()]
    check(len(videos)==1,"Expected one Chelsea-Burnley half 1 under "+str(path))
    video=videos[0]
    label_file=assets/"assets/broadcast/chelsea_burnley/Labels-cameras.json"
    check(sha(label_file)=="8c6bd7f346a7c951cd514ae2a76ae604547cf8c07c580b337bd4542e98765148","Unexpected camera labels")
    settings=dict(video=str(video),label_file=str(label_file),labels_sha256=sha(label_file),fps=FPS,start_s=START/FPS,frames=N,
        gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),ultralytics=ultralytics.__version__,opencv=cv2.__version__,
        byte_sha256=sha(yolo),darkmyter_sha256=sha(weights),tracker_sha256=sha(tracker_cfg),darkmyter_tracker=vars(args),
        gate="Current output requires >=6 people, >=30% green, median box height <=25% of image height.",
        timing="25 Hz paced source with decode, tracking, rule, JSON flush. Seek and blank detector warmup excluded.",
        scope="Development excerpt. No tracking ground truth. No track resets. The rule filters output after inference.",
        convention="First-half camera labels describe [previous position, position) in milliseconds. Source frame 0 starts at zero.")
    if (out/"settings.json").exists():
        check(json.loads((out/"settings.json").read_text())==settings,"Run settings changed")
    dump(out/"settings.json",settings)
    runs={}
    for name,make in [("yolo11s_byte",make_byte),("darkmyter",make_dark)]:
        runs[name]=replay(name,make,video)
    tags=load_intervals(label_file)
    save(out/"groups.csv",[dict(frame0=START+i,group=t) for i,t in enumerate(tags)])
    timing=[]
    scored=[]
    for name,rows in runs.items():
        clock,counts=score(name,rows,tags)
        timing.append(clock)
        scored.extend(counts)
    save(out/"summary.csv",timing)
    save(out/"emissions.csv",scored)
    print("=== BROADCAST PAIR SUMMARY ===")
    print("Chelsea-Burnley, first half, 04:00 to 07:00 | wide view rule after tracking")
    for p in ("summary.csv","emissions.csv"):
        print((out/p).read_text().strip())
    print("Percentages count frames with at least one track. Live center is a retention proxy.")
    print("Saved",out)
if __name__=="__main__":main()
PY
touch "$dest/run.log"
nohup .venv/bin/python -u "$dest/run.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Broadcast comparison started, PID $pid"
echo "Check later with tail -n 25 ~/soccer_tracking/$dest/run.log"
echo "Ctrl+C stops the display only"
tail --pid="$pid" -n +1 -f "$dest/run.log"
wait "$pid"
)
