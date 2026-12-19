#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/logo_paced_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Paced comparison of a fixed replay logo detector with the same view and cut gate."""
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
    def infer(image,reset=False):
        nonlocal index,tracker
        if reset:
            tracker=BYTETracker(args,frame_rate=25)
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


def measurements(image,tracks):
    thumb=cv2.resize(image,(192,108),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(thumb,cv2.COLOR_BGR2HSV)
    green=float(np.mean(cv2.inRange(hsv,(30,35,30),(90,255,255))>0))
    heights=[(b[4]-b[2])/image.shape[0] for b in tracks]
    med=float(np.median(heights)) if heights else 0.
    keep=len(tracks)>=6 and green>=.30 and med<=.25
    return green,med,keep

FPS=25
FIT=240*FPS
NFIT=180*FPS
START=780*FPS
N=360*FPS

def labels(path,start,n):
    a=sorted((x for x in json.loads(path.read_text(encoding="utf-8-sig"))["annotations"]
              if x["gameTime"].strip().split(" - ")[0]=="1"),key=lambda x:int(x["position"]))
    ends=[int(x["position"]) for x in a]
    check(ends[0]<start*40 and ends[-1]>=(start+n)*40,"Incomplete camera labels")
    def group(x):
        if x["replay"]=="replay":return "replay"
        if x["replay"]!="real-time":return "other"
        return {"Main camera center":"live_center","Close-up side staff":"staff",
            "Close-up player or field referee":"live_closeup","Main camera left":"live_side",
            "Main camera right":"live_side"}.get(x["label"],"other")
    return [group(a[bisect.bisect_right(ends,40*i)]) for i in range(start,start+n)],ends

def open_at(path,first):
    cap=cv2.VideoCapture(str(path))
    check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-FPS)<.01,"Expected 25 FPS input")
    check(cap.set(cv2.CAP_PROP_POS_FRAMES,first) and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-first)<.5,"Seek failed")
    return cap
def decode(cap,index):
    ok,im=cap.read()
    check(ok,"Could not decode "+str(index))
    pts=cap.get(cv2.CAP_PROP_POS_MSEC)
    if np.isfinite(pts) and pts>0:
        check(abs(pts-40*index)<=120,"Unexpected frame time at "+str(index))
    return im
def edge(im):
    small=cv2.resize(im,(96,54),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).astype(np.float32)
    v=(gray-cv2.GaussianBlur(gray,(7,7),1.4))[3:-3,7:-7].ravel()
    return v/max(float(np.linalg.norm(v)),1.)
class Gate:
    def __init__(self,model):
        self.model=model
        self.in_replay=False
        self.last_logo=-1000
        self.previous=None
        self.run=0
        self.gap=0
        self.reset=False
        self.last_cut=-100
    def step(self,im,i):
        thumb=cv2.resize(im,(192,108),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(thumb,cv2.COLOR_BGR2HSV)
        turf=cv2.inRange(hsv,(30,35,30),(90,255,255))
        fraction=cv2.countNonZero(turf)/turf.size
        # Detect abrupt view changes with change in pixels and in color distribution.
        hist=cv2.calcHist([hsv],[0,1],None,[18,8],[0,180,0,256])/float(turf.size)
        cut=False
        if self.previous is not None:
            old,old_hist=self.previous
            delta=float(cv2.absdiff(old,thumb).mean())
            distance=cv2.compareHist(hist,old_hist,cv2.HISTCMP_BHATTACHARYYA)
            cut=i-self.last_cut>=6 and (delta>48 or (delta>22 and distance>.24))
        self.previous=(thumb,hist)
        if cut:
            self.last_cut=i
            self.reset=True
            self.run=0
        score=0.
        hit=False
        if self.model is not None:
            template,threshold=self.model
            score=float(edge(im)@template)
            hit=score>=threshold and i-self.last_logo>=FPS
            if self.in_replay and i-self.last_logo>=60*FPS:self.in_replay=False
            if hit:
                self.in_replay=not self.in_replay
                self.last_logo=i
                self.reset=True
                self.run=0
        if self.in_replay:
            state="suspected_replay"
        elif fraction<.30 or float(np.mean(turf[50:]>0))<.33:
            state="other_view"
        elif cut:
            state="transition"
        else:
            state="candidate"
        self.run=self.run+1 if state=="candidate" else 0
        if self.run>=3:state="live"
        self.gap=0 if state=="live" else self.gap+1
        if self.gap>=8:self.reset=True
        reset=state=="live" and self.reset
        if reset:self.reset=False
        return state,cut,reset,score,fraction,hit

def stream(name,video,model,START,N):
    path=out/(name+".csv")
    if path.exists():
        with path.open() as f:rows=list(csv.DictReader(f))
        check(len(rows)==N,"Wrong checkpoint length")
        print("Reusing",name)
        return rows
    cap=open_at(video,START)
    shape=(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),3)
    print("Starting",name,"| blank detector warmup")
    infer=make_dark(shape)
    gate=Gate(model)
    rows=[]
    epoch=0
    with (out/(name+".jsonl")).open("w") as f:
        t0=time.perf_counter()
        for i in range(N):
            target=t0+i/FPS
            delay=target-time.perf_counter()
            if delay>0:time.sleep(delay)
            im=decode(cap,START+i)
            state,cut,reset,conf,green,hit=gate.step(im,i)
            if reset:epoch+=1
            passed=state=="live"
            tracks=infer(im,reset) if passed else []
            if passed:green,_,keep=measurements(im,tracks)
            else:keep=False
            f.write(json.dumps(dict(frame0=START+i,state=state,epoch=epoch,tracks=tracks if keep else []))+"\n")
            f.flush()
            done=time.perf_counter()
            rows.append(dict(frame0=START+i,latency_ms=1000*(done-target),output_s=done-t0,people=len(tracks),emit=int(keep),
                passed=int(passed),state=state,cut=int(cut),reset=int(reset),logo_hit=int(hit),graphic=round(conf,5),green=round(green,4)))
            if (i+1)%1500==0:print(name,i+1,"/",N,"| elapsed",round(done-t0,1),"s")
    cap.release()
    del infer
    gc.collect()
    torch.cuda.empty_cache()
    save(path,rows)
    return rows

def report(part,first,runs,ann):
    n=len(runs["logo"])
    tags,ends=labels(ann,first,n)
    g=np.array(tags)
    timing=[];groups=[];episodes=[]
    replay=g=="replay"
    begins=np.flatnonzero(replay & ~np.r_[False,replay[:-1]])
    stops=np.flatnonzero(replay & ~np.r_[replay[1:],False])+1
    for name,rows in runs.items():
        check(len(rows)==n and all(int(r["frame0"])==first+i for i,r in enumerate(rows)),"Frame mismatch "+name)
        def flag(key):return np.array([int(r.get(key,0))>0 for r in rows])
        lag=np.array([float(r["latency_ms"]) for r in rows])
        emit=flag("emit")
        passed=flag("passed")
        blocked=np.array([r["state"]=="suspected_replay" for r in rows])
        late=lag>2000
        timing.append(dict(run=name,frames=n,fps=round(n/max(n/FPS,float(rows[-1]["output_s"])),3),
            p95_ms=round(float(np.percentile(lag,95)),1),max_ms=round(float(lag.max()),1),late=int(late.sum()),
            tracked=int(passed.sum()),resets=int(flag("reset").sum()),logo_hits=int(flag("logo_hit").sum())))
        for k in ("live_center","live_side","replay","live_closeup","staff","other"):
            m=g==k
            if not m.any():continue
            def pct(x):return round(100*float(x[m].mean()),2)
            groups.append(dict(run=name,group=k,frames=int(m.sum()),flagged_pct=pct(blocked),passed_pct=pct(passed),
                emitted=int(emit[m].sum()),emitted_pct=pct(emit),by_2s_pct=pct(emit&~late)))
        for a,b in zip(begins,stops):
            m=slice(a,b)
            episodes.append(dict(run=name,start_s=round((first+int(a))/FPS,2),frames=int(b-a),
                flagged=int(blocked[m].sum()),emitted=int(emit[m].sum())))
        if name=="logo":
            events=[dict(frame0=first+int(i),video_s=(first+int(i))/FPS,ref=tags[i],state=rows[i]["state"],
                         score=rows[i]["graphic"]) for i in np.flatnonzero(flag("logo_hit"))]
            dump(out/(part+"_events.json"),events)
    save(out/(part+"_timing.csv"),timing)
    save(out/(part+"_rates.csv"),groups)
    if episodes:save(out/(part+"_episodes.csv"),episodes)
    leaking=sum(x["emitted"]>0 for x in episodes if x["run"]=="logo")
    return [part+" | replay stretches with any logo-run emission "+str(leaking)+"/"+str(len(begins)),
        (out/(part+"_timing.csv")).read_text().strip(),(out/(part+"_rates.csv")).read_text().strip()]

def main():
    old=Path("results/broadcast_gate_a0NYrBzM")
    cues=Path("results/replay_cues_r1P8ftIM")
    prev=json.loads((old/"settings.json").read_text())
    video=Path(prev["video"])
    ann=assets/"assets/broadcast/chelsea_burnley/Labels-cameras.json"
    check(sha(ann)=="8c6bd7f346a7c951cd514ae2a76ae604547cf8c07c580b337bd4542e98765148","Camera label file changed")
    check(not json.loads((old/"graphic_status.json").read_text())["graphic_enabled"],"Unexpected original gate")
    with np.load(cues/"cues.npz",allow_pickle=False) as z:
        template=z["template"].copy()
        threshold=float(z["logo_threshold"])
    check(template.shape==(48*82,) and abs(threshold-.583)<.001 and np.isfinite(template).all(),"Wrong logo calibration")
    model=template,threshold
    with (old/"gate.csv").open() as f:cached=list(csv.DictReader(f))
    check(len(cached)==9000 and int(cached[0]["frame0"])==19500,"Wrong development run")
    cap=open_at(video,19*60*FPS)
    frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    stop=min(45*60*FPS,frames) if frames>0 else 45*60*FPS
    start=19*60*FPS
    n=stop-start
    check(n>0,"No later frames in video")
    cfg=dict(video=str(video),start_s=1140,stop_s=stop/FPS,development_s=[780,1140],fps=25,fit_s=[240,420],
        source=sha(Path(__file__)),model=sha(cues/"cues.npz"),threshold=threshold,cooldown_s=1,max_replay_s=60,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cv2=cv2.__version__,ultralytics=ultralytics.__version__,
        baseline="Darkmyter + previous view and cut checks + output rule. No stable edge filter.",
        logo="Toggle before tracking on a matching logo. Reset tracker when returning to play. Identical output rule.",
        timing="25 Hz arrival to flushed frame record. No model load, seek, warmup or evaluation. 2000 ms deadline.",
        scope="Camera-label emission rates only. Same match. 13-19 min baseline reused, two new later runs.")
    if (out/"settings.json").exists():check(json.loads((out/"settings.json").read_text())==cfg,"Settings differ from checkpoint")
    dump(out/"settings.json",cfg)
    print("Frozen template threshold",round(threshold,4),"| later frames per run",n)
    print("1/3 | 13:00-19:00, integrated logo check against the saved view-only run")
    dev=stream("development_logo",video,model,19500,9000)
    first=report("development",19500,{"view_saved":cached,"logo":dev},ann)
    print("\n".join(first))
    del dev,cached
    print("2/3 | later footage, view gate only")
    base=stream("later_view",video,None,start,n)
    print("3/3 | same later footage, view gate plus frozen logo detector")
    logo=stream("later_logo",video,model,start,n)
    later=report("later",start,{"view":base,"logo":logo},ann)
    lines=["=== PACED LOGO SUMMARY ===","Chelsea-Burnley, first half | development 13-19 min | later 19 min to "+str(stop/FPS)+" s",*first,*later,"Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
dest=$(dirname "$0")
touch "$dest/run.log"
exec 9>"$dest/active.lock"
flock -n 9 || { echo "Already running. See $dest/run.log"; exit 1; }
nohup .venv/bin/python -u "$dest/run.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Started PID $pid. Ctrl+C stops the display only."
echo "Check later with tail -n 32 ~/soccer_tracking/$dest/run.log"
echo "Resume after interruption with bash ~/soccer_tracking/$dest/resume.sh"
tail -n 2 --pid="$pid" -f "$dest/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
