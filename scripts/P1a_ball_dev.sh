#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/ball_dev_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Ball-only development replay. 25 Hz. Never use labels for inference."""
from pathlib import Path
import csv,configparser,gc,hashlib,json,math,os,re,time
from collections import defaultdict
import numpy as np
out=Path(__file__).resolve().parent
root=Path("data/tracking/train")
spec={"yolo11s":Path("models/yolo11s.pt"),
      "darkmyter":Path("resources/p1a_dec13/assets/darkmyter/yolov8l-football-players.pt")}
clips=["SNMOT-"+c for c in ("165","071","112","076","105","067")]
variants=("top25","top10","motion","coast3")
def check(v,m):
    if not v:raise RuntimeError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(file,rows):
    p=out/file
    t=p.with_suffix(".tmp")
    with t.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    t.replace(p)
def pct(a,b):return round(100*a/b,2) if b else "NA"

def source(c):
    p=root/c
    ini=configparser.ConfigParser()
    ini.read(p/"seqinfo.ini",encoding="utf-8-sig")
    s=ini["Sequence"]
    files=sorted((p/s["imDir"]).glob("*"+s["imExt"]),key=lambda x:int(x.stem))
    n=int(s["seqLength"])
    check(n==750 and float(s["frameRate"])==25 and [int(f.stem) for f in files]==list(range(1,n+1)),c+" unexpected sequence")
    desc=(p/"gameinfo.ini").read_text(encoding="utf-8-sig")
    labels={int(i):v.strip().lower() for i,v in re.findall(r"(?im)^\s*trackletID_(\d+)[ \t]*=[ \t]*([^;\r\n]+)",desc)}
    roles={k for k,v in labels.items() if v=="ball"}
    gt=[[] for _ in files]
    for row in np.loadtxt(p/"gt/gt.txt",delimiter=",",ndmin=2):
        f,tid,x,y,w,h,flag=row[:7]
        if flag<=0:continue
        check(int(tid) in labels,c+" unknown ground truth ID")
        if int(tid) not in roles:continue
        check(f==int(f) and 1<=f<=n and w>0 and h>0 and np.isfinite(row[:7]).all(),c+" invalid label")
        gt[int(f)-1].append([float(x),float(y),float(x+w),float(y+h)])
    print(c,"ball IDs",sorted(roles),"labeled frames",sum(map(bool,gt)),flush=True)
    return files,(int(s["imHeight"]),int(s["imWidth"]),3),gt

def center(b):return ((b[0]+b[2])/2,(b[1]+b[3])/2)
class Motion:
    # Last two underlying observations, smoothed image-plane velocity, no lookahead.
    # Advance only on actual detections. Never feed predicted boxes back in.
    def __init__(self,shape):
        self.h,self.w=shape[:2]
        self.diag=math.hypot(self.h,self.w)
        self.last=None
        self.v=(0.,0.)
        self.hits=0
    def step(self,i,cands):
        prev=self.last
        dt=100 if prev is None else i-prev[0]
        active=dt<=4
        if active:
            x,y=center(prev[1]);vx,vy=self.v
            expected=(x+vx*dt,y+vy*dt)
        def rank(b):
            if not active:return b[4]
            d=math.dist(center(b),expected)
            return b[4]+.25*math.exp(-.5*(d/(.017*self.diag*math.sqrt(dt)))**2)
        best=max(cands,key=rank,default=None)
        if best is not None:
            a,b=center(best)
            if active and math.dist((a,b),expected)<=.05*self.diag*dt:
                self.v=(.6*(a-x)/dt+.4*vx,.6*(b-y)/dt+.4*vy)
                self.hits+=1
            else:
                self.v=(0.,0.);self.hits=1
            self.last=(i,best)
            return best[:4],best[:4]
        if self.hits>=2 and dt<=3:
            xx,yy=expected
            if 0<=xx<self.w and 0<=yy<self.h:
                l,t,r,b=prev[1][:4]
                return None,[l+vx*dt,t+vy*dt,r+vx*dt,b+vy*dt]
        return None,None

def replay(c,files,shape,tag,size,model,idx):
    path=out/f"{c}_{tag}_{size}.jsonl"
    if path.is_file():
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        check(len(rows)==len(files) and all(i==s["frame0"] for i,s in enumerate(rows)),str(path)+" incomplete")
        print("Reusing",path.name)
        return rows
    def detect(im):
        res=model.predict(im,device=0,imgsz=size,conf=.10,iou=.70,verbose=False)[0].boxes.data.cpu().numpy()
        return sorted([r[:5].tolist() for r in res if int(r[5])==idx],key=lambda x:-x[4])
    for _ in range(5):detect(np.zeros(shape,dtype=np.uint8))
    torch.cuda.synchronize()
    tracker=Motion(shape)
    timings=[]
    tmp=path.with_suffix(".part")
    with tmp.open("w") as f:
        t0=time.perf_counter()
        for i,file in enumerate(files):
            due=t0+i/25
            pause=due-time.perf_counter()
            if pause>0:time.sleep(pause)
            im=cv2.imread(str(file))
            check(im is not None and im.shape==shape,"Read failed "+str(file))
            a=time.perf_counter()
            cand=detect(im)
            b=time.perf_counter()
            top=cand[0][:4] if cand else None
            raw=top if cand and cand[0][4]>=.25 else None
            observed,extended=tracker.step(i,cand)
            pred=dict(top25=raw,top10=top,motion=observed,coast3=extended)
            data=dict(frame0=i,wall_time_unix_ns=time.time_ns(),candidates=cand,pred=pred,detect_ms=(b-a)*1000)
            # Timed output ends at the flush of all four alternatives. Timing metadata is logged separately.
            f.write(json.dumps(data,allow_nan=False)+"\n")
            f.flush()
            end=time.perf_counter()
            timings.append(((end-due)*1000,end-t0))
            if (i+1)%250==0:print(c,tag,size,i+1,"/ 750 | elapsed",round(end-t0,1),"s",flush=True)
    records=[]
    with tmp.open() as inp,path.with_suffix(".next").open("w") as fout:
        for j,line in enumerate(inp):
            r=json.loads(line)
            r["lag_ms"],r["output_s"]=timings[j]
            fout.write(json.dumps(r)+"\n");records.append(r)
    check(len(records)==len(files),"Incomplete run")
    path.with_suffix(".next").replace(path)
    tmp.unlink()
    return records

def iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda z:(z[2]-z[0])*(z[3]-z[1])
    return w*h/max(1e-8,area(a)+area(b)-w*h)
def counts(gt,records,method,deadline):
    ref=tp=fp=unlabeled=close=gap=longest=filled=fill_hits=0
    for g,r in zip(gt,records):
        b=r["pred"][method] if r["lag_ms"]<=deadline else None
        if not g:
            gap=0
            unlabeled+=int(b is not None)
            continue
        ref+=len(g)
        hit=b is not None and max(iou(a,b) for a in g)>=.50
        if b is not None:
            close+=int(any(math.dist(center(a),center(b))<=.5*math.hypot(a[2]-a[0],a[3]-a[1]) for a in g))
            if method=="coast3" and r["pred"]["motion"] is None:
                filled+=1;fill_hits+=int(hit)
        tp+=int(hit);fp+=int(b is not None and not hit)
        gap=0 if hit else gap+1
        longest=max(longest,gap)
    return dict(ref=ref,tp=tp,fp=fp,near=close,longest=longest,filled=filled,fill_hits=fill_hits,unlabeled_outputs=unlabeled)

def summarize(v):
    n={k:sum(r[k] for r in v) for k in ("ref","tp","fp","near","filled","fill_hits","unlabeled_outputs")}
    tp=n["tp"];total=n["ref"];pred=tp+n["fp"]
    return dict(**n,miss=total-tp,precision=pct(tp,pred),recall=pct(tp,total),F1=pct(2*tp,total+pred) if total else "NA",
        near_recall=pct(n["near"],total),max_gap_s=max(r["longest"] for r in v)/25 if total else "NA")

def report(scores,times):
    pooled=[]
    lines=["=== BALL DEVELOPMENT SUMMARY ===","Five comparison clips pooled. IoU >= 0.50. Percentages on ball-labeled frames.",
           "detector,size,method,precision,recall,F1,F1_by2s,near_recall,max_gap_s,filled,fill_hits"]
    timing=[]
    for name in spec:
        for size in (640,960):
            group=[r for r in scores if r["detector"]==name and r["size"]==size]
            for m in variants:
                a,b=[summarize([r for r in group if r["method"]==m and r["scope"]==k and r["clip"]!=clips[0]]) for k in ("all","by2s")]
                pooled.append(dict(detector=name,size=size,method=m,**a,F1_by2s=b["F1"]))
                lines.append(",".join(map(str,[name,size,m,a["precision"],a["recall"],a["F1"],b["F1"],a["near_recall"],a["max_gap_s"],a["filled"],a["fill_hits"]])))
            v=[t for t in times if t["clip"]!=clips[0] and t["detector"]==name and t["size"]==size]
            timing.append(f"{name} {size} | {np.mean([t['p95_ms'] for t in v]):.1f} | {max(t['max_ms'] for t in v):.1f} | {sum(t['late'] for t in v)}")
    lines+=["Timing on five clips | mean clip p95 ms | max ms | late / 3750",*timing,
        "Separate SNMOT-165 pilot | F1 in order top25, top10, motion, coast3"]
    for name in spec:
        for size in (640,960):
            v=[r for r in scores if r["clip"]==clips[0] and r["scope"]=="all" and r["detector"]==name and r["size"]==size]
            lines.append(f"{name} {size} | "+str([r["F1"] for r in v]))
    lines+=["Near = centre within half a reference diagonal. All methods share one timed detector pass per size and clip.",
            "Ball-only image coordinates. No pitch, player pipeline or generalization claim.","Saved "+str(out)]
    save("pooled.csv",pooled)
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
def main():
    global cv2,torch
    import cv2,torch,ultralytics
    from ultralytics import YOLO
    cv2.setNumThreads(2)
    check(torch.cuda.is_available(),"Need GPU")
    for p in spec.values():check(p.is_file(),"Missing "+str(p))
    check(sha(spec["darkmyter"])=="232b4aef4267ff84ae0880e17b9a71dd6cdbe6249efc8563d44c9d748456f439","Different checkpoint")
    data={c:source(c) for c in clips}
    check(any(any(data[c][2]) for c in clips[1:]),"No ball labels on comparison set")
    cfg=dict(clips=clips,code=sha(Path(__file__)),weights={k:sha(p) for k,p in spec.items()},
        truth={c:[sha(root/c/f) for f in ("gameinfo.ini","gt/gt.txt")] for c in clips},
        torch=str(torch.__version__),ultralytics=ultralytics.__version__,device=torch.cuda.get_device_name(0),
        protocol="25 Hz JPEG replay. All-class inference conf .10, NMS IoU .70. At most one ball per frame. IoU .50. Exclude unlabeled frames from accuracy, keep all for timing. Late predictions omitted at 2s while preserving reference. SNMOT-165 separate.")
    p=out/"settings.json"
    if p.exists():check(json.loads(p.read_text())==cfg,"Inputs changed")
    p.write_text(json.dumps(cfg,indent=2))
    scores=[];times=[]
    for tag,path in spec.items():
        model=YOLO(str(path))
        labels={str(v).lower().strip():int(k) for k,v in model.names.items()}
        name="sports ball" if tag=="yolo11s" else "ball"
        check(name in labels,"Missing class "+name)
        print("Detector",tag,"|",name,labels[name],flush=True)
        for j,c in enumerate(clips):
            files,shape,gt=data[c]
            for size in ((640,960) if j%2==0 else (960,640)):
                records=replay(c,files,shape,tag,size,model,labels[name])
                lag=np.array([r["lag_ms"] for r in records])
                times.append(dict(clip=c,detector=tag,size=size,p95_ms=round(float(np.percentile(lag,95)),2),
                    max_ms=round(float(max(lag)),2),late=int((lag>2000).sum()),det_med_ms=round(float(np.median([r["detect_ms"] for r in records])),3),
                    rate=round(750/max(30,records[-1]["output_s"]),3)))
                for method in variants:
                    for scope,deadline in (("all",math.inf),("by2s",2000)):
                        v=counts(gt,records,method,deadline)
                        scores.append(dict(clip=c,detector=tag,size=size,method=method,scope=scope,longest=v["longest"],**summarize([v])))
                save("per_clip.csv",scores);save("timing.csv",times)
        del model
        gc.collect();torch.cuda.empty_cache()
    report(scores,times)
if __name__=="__main__":main()
PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
d=$(cd "$(dirname "$0")" && pwd)
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 YOLO_AUTOINSTALL=false
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running in $d"; exit 1; }
nohup .venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 < /dev/null &
pid=$!
echo "Ball comparison | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 34 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

