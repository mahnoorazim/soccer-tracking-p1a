#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/broadcast_gate_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Darkmyter broadcast pilot. Use early labels for fitting and later labels only for scoring."""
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
def overlay(im):
    top=cv2.resize(im[:im.shape[0]//4],(640,90),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(top,cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray,65,155)>0
def learn(stack,tags):
    x=np.stack(stack)
    positive=np.array(tags)=="live_center"
    negative=np.array(tags)=="replay"
    check(positive.sum()>20 and negative.sum()>20,"Insufficient reference examples")
    live=x[positive].mean(0)
    replay=x[negative].mean(0)
    mask=(live>=.55)&(live-replay>=.32)
    # Keep persistent edge clusters. This reduces the effect of transient pitch markings.
    mask &= cv2.boxFilter(mask.astype(np.float32),-1,(17,11),normalize=False)>=7
    enabled=int(mask.sum())>=35
    threshold=0.
    if enabled:
        vals=x[:,mask].mean(axis=1)
        lo=float(np.quantile(vals[positive],.03))
        mid=float(np.median(vals[negative]))
        threshold=max(0.,.70*lo+.30*mid)
        enabled=lo-mid>=.10
    return mask,float(threshold if enabled else 0.),bool(enabled)
def fit(video,annotations):
    path=out/"graphic_model.npz"
    if path.exists():
        with np.load(path) as z:return z["mask"],float(z["threshold"]),bool(z["enabled"])
    tags,_=labels(annotations,FIT,NFIT)
    cap=open_at(video,FIT)
    stack=[]
    selected=[]
    for i in range(NFIT):
        if i%5 or tags[i] not in ("live_center","replay"):
            check(cap.grab(),"Frame skip failed")
        else:
            stack.append(overlay(decode(cap,FIT+i)))
            selected.append(tags[i])
        if (i+1)%1500==0:print("Fitting graphics rule",i+1,"/",NFIT)
    cap.release()
    mask,threshold,enabled=learn(stack,selected)
    np.savez_compressed(out/"temp.npz",mask=mask,threshold=threshold,enabled=enabled)
    (out/"temp.npz").replace(path)
    return mask,threshold,enabled

class Gate:
    def __init__(self,model):
        self.mask,self.threshold,self.enabled=model
        self.previous=None
        self.run=0
        self.gap=0
        self.reset=False
        self.missing=0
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
        score=float(overlay(im)[self.mask].mean()) if self.enabled else 1.
        self.missing=self.missing+1 if score<self.threshold else 0
        if self.missing>=2:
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
        return state,cut,reset,score,fraction

def stream(name,video,model):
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
    gate=Gate(model) if name=="gate" else None
    rows=[]
    epoch=0
    with (out/(name+".jsonl")).open("w") as f:
        t0=time.perf_counter()
        for i in range(N):
            target=t0+i/FPS
            delay=target-time.perf_counter()
            if delay>0:time.sleep(delay)
            im=decode(cap,START+i)
            state,cut,reset,conf,green=gate.step(im,i) if gate else ("live",False,False,1.,0.)
            if reset:epoch+=1
            passed=state=="live"
            tracks=infer(im,reset) if passed else []
            if passed:green,_,keep=measurements(im,tracks)
            else:keep=False
            f.write(json.dumps(dict(frame0=START+i,state=state,epoch=epoch,tracks=tracks if keep else []))+"\n")
            f.flush()
            done=time.perf_counter()
            rows.append(dict(frame0=START+i,latency_ms=1000*(done-target),output_s=done-t0,people=len(tracks),emit=int(keep),
                passed=int(passed),state=state,cut=int(cut),reset=int(reset),graphic=round(conf,4),green=round(green,4)))
            if (i+1)%750==0:print(name,i+1,"/",N,"| elapsed",round(done-t0,1),"s")
    cap.release()
    del infer
    gc.collect()
    torch.cuda.empty_cache()
    save(path,rows)
    return rows

def summarize(runs,tags,ends):
    groups=np.asarray(tags)
    rates=[]
    detail=[]
    for name,rows in runs.items():
        check(len(rows)==N==len(tags) and all(int(x["frame0"])==START+i for i,x in enumerate(rows)),"Frame mismatch")
        lag=np.array([float(r["latency_ms"]) for r in rows])
        def flag(k):return np.array([int(r[k])>0 for r in rows])
        emit=flag("emit")
        passed=flag("passed")
        timely=emit&(lag<=2000)
        replay_state=np.array([r["state"]=="suspected_replay" for r in rows])
        rates.append(dict(run=name,input_fps=round(N/max(N/FPS,float(rows[-1]["output_s"])),3),p95_ms=round(float(np.percentile(lag,95)),1),
            max_ms=round(float(lag.max()),1),late=int((lag>2000).sum()),tracked_frames=int(passed.sum()),skipped=N-int(passed.sum()),
            cuts=int(flag("cut").sum()),resets=int(flag("reset").sum())))
        for group in ["live_center","replay","staff","live_closeup","live_side","other"]:
            ix=groups==group
            if not ix.any():continue
            pct=lambda x: round(100*float(x[ix].mean()),2)
            detail.append(dict(run=name,group=group,frames=int(ix.sum()),passed_pct=pct(passed),replay_flag_pct=pct(replay_state),
                    emitted=int(emit[ix].sum()),emitted_pct=pct(emit),timely_emitted_pct=pct(timely)))
    save(out/"timing.csv",rates)
    save(out/"groups.csv",detail)
    gate=runs["gate"]
    cuts=[40*(i+START) for i,r in enumerate(gate) if int(r["cut"])]
    truth=[v for v in ends if START*40<v<(START+N)*40]
    left=list(truth)
    hits=0
    for t in cuts:
        if not left:break
        closest=min(left,key=lambda v:abs(t-v))
        if abs(closest-t)<=200:
            hits+=1
            left.remove(closest)
    result=dict(reference_boundaries=len(truth),predicted_cuts=len(cuts),matches_within_200ms=hits)
    dump(out/"cuts.json",result)
    return result

def main():
    videos=[p for p in Path("data/broadcast_pilot/videos").rglob("1_720p.mkv") if "chelsea" in str(p).lower() and "burnley" in str(p).lower()]
    check(len(videos)==1,"Expected Chelsea-Burnley half 1")
    video=videos[0]
    ann=assets/"assets/broadcast/chelsea_burnley/Labels-cameras.json"
    check(sha(ann)=="8c6bd7f346a7c951cd514ae2a76ae604547cf8c07c580b337bd4542e98765148","Unexpected label file")
    cfg=dict(video=str(video),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),ultralytics=ultralytics.__version__,
             cv2=cv2.__version__,train_s=[240,420],evaluation_s=[780,1140],fps=25,tracker=vars(args),source=sha(Path(__file__)),
             baseline="Darkmyter with output wide-view rule",gate="Same with causal graphics, view check, cut detection and resets before tracking",
             timing="Source at 25 Hz, includes decode to local output. Excludes fitting, initial seek, model setup and scoring. Late >2s.")
    if (out/"settings.json").exists():check(json.loads((out/"settings.json").read_text())==cfg,"Settings changed")
    dump(out/"settings.json",cfg)
    print("Learning from 04:00 to 07:00. Test 13:00 to 19:00. Two separate paced runs.")
    model=fit(video,ann)
    status=dict(graphic_enabled=model[2],stable_edge_pixels=int(model[0].sum()),threshold=round(model[1],3))
    print(status)
    print("If graphic_enabled is False, only the view and cut checks are active.")
    dump(out/"graphic_status.json",status)
    runs={name:stream(name,video,model) for name in ["baseline","gate"]}
    tags,ends=labels(ann,START,N)
    cuts=summarize(runs,tags,ends)
    print("=== BROADCAST GATE SUMMARY ===")
    print("Chelsea-Burnley | same-match temporal evaluation | first half 13:00-19:00")
    print(status)
    print(cuts)
    for p in ["timing.csv","groups.csv"]:print((out/p).read_text().strip())
    print("Saved",out)
if __name__=="__main__":main()
PY
touch "$dest/run.log"
nohup .venv/bin/python -u "$dest/run.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Started broadcast comparison, PID $pid"
echo "Check later with tail -n 25 ~/soccer_tracking/$dest/run.log"
echo "Ctrl+C stops viewing the log only."
tail --pid="$pid" -n +1 -f "$dest/run.log"
wait "$pid"
)
