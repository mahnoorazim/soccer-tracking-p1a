#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/panorama_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1-a supplementary image-space study. SoccerTrack v2 M7, fixed first-half selection."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json,os,shutil,subprocess,sys,time
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
source=Path("results/frozen_gsr_V8T97i35")
repo="atomscott/soccertrack-v2"
revision="v1.2"
data=Path("data/soccertrack_v2")/revision
vid="videos/128057/128057_panorama_1st_half.mp4"
lab="gsr/128057/128057_1st.json"
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4194304),b""):h.update(b)
    return h.hexdigest()
def write(p,s):
    t=p.with_suffix(".tmp")
    t.write_text(s)
    t.replace(p)
def dump(p,r):write(p,json.dumps(r,indent=2,allow_nan=False))
def save(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def heartbeat(done,stage):
    start=time.monotonic()
    while not done.wait(45):
        print(stage,"| still running",int(time.monotonic()-start),"s",flush=True)
def fetch():
    import threading
    from huggingface_hub import hf_hub_download
    print("SoccerTrack v2 M7 first half | access check and download | about 6 GB uncached")
    data.mkdir(parents=True,exist_ok=True)
    missing=sum(k for name,k in [(lab,3),(vid,4)] if not (data/name).is_file())
    check(shutil.disk_usage(data).free>(missing+3)*1024**3,"Insufficient free disk")
    files=[]
    for name in (lab,vid):
        print("Fetching",name,flush=True)
        done=threading.Event()
        threading.Thread(target=heartbeat,args=(done,name),daemon=True).start()
        try:
            p=hf_hub_download(repo_id=repo,filename=name,repo_type="dataset",revision=revision,local_dir=str(data))
        except Exception as e:
            status=getattr(getattr(e,"response",None),"status_code",None)
            if status in (401,403) or "gated" in str(e).lower():
                raise SystemExit("ACCESS NEEDED | Review dataset conditions at https://huggingface.co/datasets/"+repo+
                    "\nUse your approved account in the VM (.venv/bin/hf auth whoami). Then run bash "+str(out/"resume.sh"))
            print("Download failure",type(e).__name__,"HTTP",status)
            raise SystemExit("Retry with bash "+str(out/"resume.sh"))
        finally:done.set()
        files.append(Path(p))
        print("Available",name,round(Path(p).stat().st_size/1e9,3),"GB")
    return files

def parser():
    sys.path.insert(0,str(out/"deps"))
    try:import ijson
    except ImportError:
        tool=["uv","pip","install","--python",sys.executable] if shutil.which("uv") else [sys.executable,"-m","pip","install"]
        subprocess.run(tool+["--target",str(out/"deps"),"--no-deps","ijson==3.6.0"],check=True)
        import importlib
        importlib.invalidate_caches()
        import ijson
    return ijson

def reference(path,n,w,h):
    ij=parser()
    print("Reading image IDs and annotations in bounded batches")
    with path.open("rb") as f:
        ims=[(int(im["image_id"]),im.get("has_labeled_person",True),im.get("is_labeled",True)) for im in ij.items(f,"images.item",use_float=True)]
    ims.sort()
    print("Images",len(ims),"| video frames",n,"| first/last",ims[:1],ims[-1:])
    check(len(ims)==n and all(k==ims[0][0]+i for i,(k,_,_) in enumerate(ims)),"Frame alignment needs review")
    base=ims[0][0]
    people=[[] for _ in range(n)]
    roles=Counter();bad=missing=0
    player_ids={};track_ids={}
    with path.open("rb") as f:
        for a in ij.items(f,"annotations.item",use_float=True):
            if a.get("supercategory")!="object":continue
            attr=a.get("attributes") or {}
            role=str(attr.get("role","")).lower()
            roles[role]+=1
            if roles[role]%250000==0:print("Parsed",roles[role],role,"records",flush=True)
            if role not in ("player","goalkeeper"):continue
            i=int(a["image_id"])-base
            check(0<=i<n,"Unrecognized image ID")
            b=a.get("bbox_image")
            if not b or any(b.get(k) is None for k in ("x","y","w","h")):
                missing+=1;continue
            x,y,bw,bh=[float(b[k]) for k in ("x","y","w","h")]
            if not (bw>0 and bh>0 and x<w and y<h and x+bw>0 and y+bh>0 and np.isfinite(x+y+bw+bh)):
                bad+=1;continue
            def index(ids,k):
                return -1 if k is None or str(k).strip().lower() in ("","none","nan","-1","null") else ids.setdefault(str(k),len(ids))
            pid=index(player_ids,attr.get("player_id"))
            tid=index(track_ids,a.get("track_id"))
            people[i].append((pid,tid,(x,y,x+bw,y+bh)))
    valid=np.array([bool(ps) and flag!=False and label!=False for ps,(_,flag,label) in zip(people,ims)])
    print("Roles",dict(roles),"| player IDs",len(player_ids),"| track IDs",len(track_ids),"| frames with usable labels",int(valid.sum()),"of",n,"| missing/invalid boxes",missing,bad)
    check(valid.sum()>0,"No usable player boxes. Review annotation schema.")
    def complete(col):
        return all(len({p[col] for p in ps})==len(ps) and all(p[col]>=0 for p in ps) for ps,v in zip(people,valid) if v)
    col=0 if complete(0) else 1
    check(complete(col),"Missing or duplicate reference IDs. Review before scoring.")
    kind=("player_id","track_id")[col]
    print("Identity key",kind,"| visibility proxy = valid reference box")
    gt=[[(p[col],p[2]) for p in ps] if v else [] for ps,v in zip(people,valid)]
    info=dict(role_counts=dict(roles),frames=n,scored_frames=int(valid.sum()),key=kind,missing_boxes=missing,invalid_boxes=bad,
              unique_ids=len(set(g for frame in gt for g,b in frame)),image_id0=base,ijson=str(ij.__version__))
    dump(out/"label_audit.json",info)
    return gt,info

def track(video,n,shape):
    import tracker,clock_stub
    target=out/"tracks.jsonl"
    if target.exists():
        print("Reusing completed uninterrupted predictions")
        return target
    cv2.setRNGSeed(0)
    cap=cv2.VideoCapture(str(video))
    check(cap.isOpened(),"Video open failed")
    infer=tracker.make_dark(shape)
    temp=out/"tracks.part"
    print("One uninterrupted pass | Darkmyter 640 + ByteTrack | no replay or pitch modules")
    start=time.perf_counter()
    try:
        with temp.open("w") as f:
            for i in range(n):
                ok,im=cap.read()
                check(ok and im.shape==shape,"Video decode problem at "+str(i))
                pred=infer(im,False)
                r=dict(tracks=[list(map(float,p)) for p in pred],**clock_stub.stamp(i))
                f.write(json.dumps(r,allow_nan=False)+"\n")
                if (i+1)%1500==0:
                    f.flush()
                    elapsed=time.perf_counter()-start
                    print(i+1,"/",n,"| elapsed",round(elapsed,1),"s | est remaining",round(elapsed*(n-i-1)/(i+1)/60,1),"min")
            check(not cap.read()[0],"Decoded more frames than announced")
    finally:cap.release()
    elapsed=time.perf_counter()-start
    dump(out/"runtime.json",dict(seconds=round(elapsed,3),offline_fps=round(n/elapsed,3)))
    temp.replace(target)
    return target

def pair(refs,tracks,previous):
    if not refs or not tracks:return [],[]
    a=np.array([b for g,b in refs])[:,None,:]
    b=np.array([b for p,b in tracks])[None,:,:]
    overlap=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    u=(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-overlap
    iou=overlap/np.maximum(u,1e-12)
    ok=iou>=.5
    gids=np.array([g for g,b in refs])
    pids=np.array([p for p,b in tracks])
    bonus=np.array([previous.get(g,-1) for g in gids])[:,None]==pids[None,:]
    ii,jj=linear_sum_assignment(-np.where(ok,1000*bonus+iou,0.))
    def pairs(i,j):return [(int(gids[x]),int(pids[y])) for x,y in zip(i,j) if ok[x,y]]
    return pairs(ii,jj),pairs(*np.where(ok))

def pct(a,b):return round(100*a/b,2) if b else "NA"
def score(gt,path,fps):
    n=len(gt);block=int(300*fps)
    potential=Counter();last={};prev={};predids=set()
    ids=sorted(set(g for frame in gt for g,b in frame))
    index={g:i for i,g in enumerate(ids)}
    check(len(ids)<=150,"Check long-term GT identity key")
    # -2 absent, -1 present but unmatched. Keep all windows in one identity namespace.
    hist=np.full((len(ids),n),-2,dtype=np.int64)
    valid=np.array([bool(x) for x in gt])
    bins=[Counter() for _ in range((n+block-1)//block)]
    count=0
    with path.open() as f:
        for i,line in enumerate(f):
            count+=1
            r=json.loads(line)
            check(i<n and r["frame0"]==i,"Record mismatch")
            ref=gt[i]
            if not ref:prev={};continue
            pr=[(int(p[0]),p[1:5]) for p in r["tracks"] if int(p[6]) in (1,2)]
            check(len({p for p,b in pr})==len(pr) and all(p>=0 for p,b in pr),"Tracker identity error")
            predids.update(p for p,b in pr)
            b=bins[i//block];b["frames"]+=1;b["ref"]+=len(ref);b["pred"]+=len(pr)
            for g,box in ref:hist[index[g],i]=-1
            pairs,allowed=pair(ref,pr,prev)
            potential.update(allowed)
            b["matched"]+=len(pairs)
            prev=dict(pairs)
            for g,p in pairs:
                hist[index[g],i]=p
                if g in last and last[g]!=p:b["switch"]+=1
                last[g]=p
    check(count==n,"Incomplete predictions")
    total=sum(bins,Counter())
    # Global one-to-one identity matching, using all IoU-qualified co-occurrences.
    # At most one detection per ID per frame. Unpaired predictions and references remain in denominators.
    active={p:j for j,p in enumerate(sorted({p for g,p in potential}))}
    mat=np.zeros((len(ids),len(active)),dtype=np.int64)
    for (g,p),v in potential.items():mat[index[g],active[p]]=v
    idtp=int(mat[linear_sum_assignment(-mat)].sum()) if active else 0
    metrics=dict(ref=total["ref"],pred=total["pred"],matched=total["matched"],pred_ids=len(predids),
        IDF1=pct(2*idtp,total["ref"]+total["pred"]),switches=total["switch"],precision=pct(total["matched"],total["pred"]),
        recall=pct(total["matched"],total["ref"]))
    windows=[];cum=0
    for j,r in enumerate(bins):
        cum+=r["switch"]
        windows.append(dict(end_min=round(min((j+1)*block,n)/(fps*60),2),frames=r["frames"],refs=r["ref"],matched=r["matched"],
                recall=pct(r["matched"],r["ref"]),switches=r["switch"],cumulative=cum))
    save(out/"switches.csv",windows)
    drift=[]
    for sec in (1,10,30,60,300,600,1200):
        k=int(fps*sec)
        if k>=n:continue
        a=hist[:,:-k];b=hist[:,k:]
        both=(a>=0)&(b>=0)
        same=int(((a==b)&both).sum());den=int(both.sum())
        drift.append(dict(lag_s=sec,visible_pairs=int(((a!=-2)&(b!=-2)).sum()),matched_pairs=den,same_id=same,same_pct=pct(same,den)))
    if drift:save(out/"persistence.csv",drift)
    # Gap proxy. Require consecutive scorable frames around and throughout each gap.
    gaps=eligible=recovered=same=0
    for row in hist:
        seen=np.flatnonzero(row!=-2)
        for j in np.flatnonzero(np.diff(seen)>=fps+1):
            a,b=seen[j],seen[j+1]
            if not valid[a:b+1].all():continue
            gaps+=1
            if row[a]<0 or b+fps>n or not valid[b:b+fps].all():continue
            eligible+=1
            for p in row[b:b+fps]:
                if p==-2:break
                if p>=0:
                    recovered+=1;same+=int(p==row[a]);break
    metrics.update(gaps=gaps,eligible=eligible,rematched_1s=recovered,same_id_1s=same,same_pct=pct(same,eligible))
    dump(out/"metrics.json",metrics)
    return metrics,drift

def main():
    cfg=json.loads((source/"settings.json").read_text())
    for k in ("tracker.py","clock_stub.py"):
        check(sha(source/k)==cfg["code"][k],"Changed source "+k)
        shutil.copyfile(source/k,out/k)
    cv2.setNumThreads(2)
    label,video=fetch()
    cap=cv2.VideoCapture(str(video))
    check(cap.isOpened(),"Cannot open video")
    fps=cap.get(cv2.CAP_PROP_FPS)
    w,h,n=[int(cap.get(x)) for x in [cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_COUNT]]
    cap.release()
    print("M7 |",w,h,"| FPS",fps,"| frames",n,"| minutes",round(n/max(1,fps)/60,2))
    check(abs(fps-25)<.01 and n>0,"Unexpected timebase, inspect before continuing")
    info=dict(repo=repo,revision=revision,video=vid,annotations=lab,video_sha=sha(video),annotation_sha=sha(label),
        code={k:sha(out/k) for k in ("tracker.py","clock_stub.py","run.py")},fps=fps,width=w,height=h,frames=n,
        source=str(source),attribution="SoccerTrack v2, Scott et al., https://huggingface.co/datasets/atomscott/soccertrack-v2, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Derived image-box and identity metrics.",
        method="First test match by ID, first half, native frames. Frozen detector and raw ByteTrack IDs only. No tactical-camera adaptation. Global IDF1 via one-to-one trajectory assignment. Local switch count uses continuity priority then IoU>=0.50 and last matched ID. Only frames labeled with valid player or goalkeeper boxes. Annotation gaps >=1 s are proxies, not confirmed field exits.")
    p=out/"settings.json"
    if p.exists():check(info==json.loads(p.read_text()),"Files changed since last run")
    dump(p,info)
    gt,audit=reference(label,n,w,h)
    result=track(video,n,(h,w,3))
    print("Scoring one identity mapping for the complete half")
    stats,drift=score(gt,result,25)
    runtime=json.loads((out/"runtime.json").read_text())
    lines=["=== SOCCERTRACK HALF SUMMARY ===","SoccerTrack v2 M7 first half | fixed panoramic | supplementary | tracker only",
        f"{n} frames | {n/1500:.2f} min | {w}x{h} | 25 fps | offline pass {runtime}",
        f"Reference key {audit['key']} | IDs {audit['unique_ids']} | scored frames {audit['scored_frames']}/{n} | missing boxes {audit['missing_boxes']} | invalid {audit['invalid_boxes']}",
        "Player and goalkeeper image boxes | IoU >= 0.50 | IDF1 global | ID switches local",str(stats),
        (out/"switches.csv").read_text().strip()]
    if drift:lines.append((out/"persistence.csv").read_text().strip())
    lines+=["Persistence conditional on matches at both endpoints. Gaps are reference absences >=1s. NA means no eligible observations.",
        "No broadcast, full-pipeline latency or pitch-accuracy claim.","Saved "+str(out)]
    write(out/"summary.txt","\n".join(lines)+"\n")
    print("\n".join(lines))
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
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=120
nohup .venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 < /dev/null &
pid=$!
echo "SoccerTrack M7 | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 45 $d/run.log"
echo "Resume or restart the interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

