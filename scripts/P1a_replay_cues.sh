#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/replay_cues_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Replay cues from past and current frames only. Offline diagnostics on frozen tracks."""
import bisect,csv,hashlib,json,time
from pathlib import Path
import cv2,numpy as np
cv2.setNumThreads(2)
out=Path(__file__).resolve().parent
src=Path("results/broadcast_gate_a0NYrBzM")
settings=json.loads((src/"settings.json").read_text())
video=Path(settings["video"])
ann=Path("resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json")
FIT,NFIT,START,N,FPS=6000,4500,19500,9000,25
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

def top(im):
    return cv2.resize(im[:im.shape[0]//4],(320,45),interpolation=cv2.INTER_AREA)
def edge(im):
    small=cv2.resize(im,(96,54),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).astype(np.float32)
    v=(gray-cv2.GaussianBlur(gray,(7,7),1.4))[3:-3,7:-7].ravel()
    return v/max(float(np.linalg.norm(v)),1.)
def fit_color(samples,tags):
    x=np.stack(samples).astype(np.float32)
    live=np.array(tags)=="live_center"
    rep=np.array(tags)=="replay"
    ref=np.median(x[live],axis=0)
    similar=np.abs(x-ref).max(-1)<24
    a=similar[live].mean(0)
    b=similar[rep].mean(0)
    mask=(a>=.76)&(a-b>=.42)
    mask &= cv2.boxFilter(mask.astype(np.float32),-1,(11,7),normalize=False)>=9
    y,z=np.where(mask)
    count=len(y)
    ref=ref[mask]
    if count<15:return (y,z,ref,0.),dict(pixels=count,enabled=False,threshold=0.)
    v=similar[:,mask].mean(1)
    # Accept a training live-center loss of at most 2%. Do not force a weak cue on.
    limit=float(np.quantile(v[live],.02))
    middle=float(np.median(v[rep]))
    th=(limit+middle)/2 if limit-middle>=.12 else 0.
    return (y,z,ref,th),dict(pixels=count,live_p02=round(limit,3),replay_median=round(middle,3),threshold=round(th,3),enabled=th>0)
def fit_logo(x,events):
    # Look for a common image during replay transitions in the early excerpt.
    # Choose the candidate with the best worst similarity in the other windows.
    windows=[np.arange(t-25,t+26) for t in events if 25<=t<len(x)-26]
    check(len(windows)>=2,"Insufficient early transitions")
    indexes=np.concatenate(windows)
    cand=x[indexes]
    scores=np.einsum("ij,kj->ik",cand,cand,optimize=True)
    best=scores.reshape(len(cand),len(windows),-1).max(2)
    repeat=np.sort(best,axis=1)[:,0]
    # Repetitive channel watermarks and fixed camera shots should not trigger.
    outside=np.ones(len(x),bool)
    for t in events:outside[max(0,t-35):t+36]=False
    neg=np.einsum("ij,kj->ik",cand,x[outside][::4],optimize=True).max(1)
    k=int(np.argmax(repeat-neg))
    template=cand[k]
    v=x@template
    bg=float(v[outside].max())
    sig=float(repeat[k])
    th=(sig+bg)*.5 if sig>=.27 and sig-bg>=.09 else 1.1
    return (template,th),dict(early_transitions=len(windows),weakest_repeat=round(sig,3),
        max_background=round(bg,3),threshold=round(th,3),enabled=th<=1)
def fit():
    tags,_=labels(ann,FIT,NFIT)
    samples=[];sample_tags=[];edges=[];prior_scores=[]
    with np.load(src/"graphic_model.npz") as z:mask=z["mask"].astype(bool)
    cap=open_at(video,FIT)
    for i in range(NFIT):
        im=decode(cap,FIT+i)
        edges.append(edge(im))
        if i%5==0 and tags[i] in ("live_center","replay"):
            prior_scores.append(float(overlay(im)[mask].mean()) if mask.any() else 0.)
            samples.append(top(im))
            sample_tags.append(tags[i])
        if (i+1)%1500==0:print("Early excerpt",i+1,"/",NFIT)
    cap.release()
    old=np.array(prior_scores)
    lo=float(np.quantile(old[np.array(sample_tags)=="live_center"],.03))
    mid=float(np.median(old[np.array(sample_tags)=="replay"]))
    early=dict(stable_pixels=int(mask.sum()),live_p03=round(lo,3),replay_median=round(mid,3),gap=round(lo-mid,3),required=.10)
    events=[i for i in range(1,NFIT) if (tags[i]=="replay")!=(tags[i-1]=="replay")]
    color,color_info=fit_color(samples,sample_tags)
    logo,logo_info=fit_logo(np.stack(edges),events)
    np.savez_compressed(out/"cues.npz",y=color[0],x=color[1],ref=color[2],color_threshold=color[3],
                        template=logo[0],logo_threshold=logo[1])
    info=dict(old_edges=early,color=color_info,logo=logo_info)
    dump(out/"calibration.json",info)
    return color,logo,info
class Cues:
    def __init__(self,color,logo):
        self.y,self.x,self.ref,self.threshold=color
        self.template,self.trigger=logo
        self.miss=self.seen=0
        self.lost=False
        self.last=-1000
        self.in_replay=False
    def step(self,im,i):
        if self.threshold>0:
            diff=np.abs(top(im)[self.y,self.x].astype(np.float32)-self.ref).max(1)
            value=float(np.mean(diff<24))
        else:value=1.
        self.miss=self.miss+1 if value<self.threshold else 0
        self.seen=self.seen+1 if value>=self.threshold else 0
        if self.miss>=4:self.lost=True
        if self.seen>=2:self.lost=False
        strength=float(edge(im)@self.template)
        hit=strength>=self.trigger and i-self.last>=FPS
        if self.in_replay and i-self.last>=60*FPS:self.in_replay=False
        if hit:
            self.in_replay=not self.in_replay
            self.last=i
        return dict(frame0=i+START,color_value=round(value,4),logo_strength=round(strength,4),
                    logo_hit=int(hit),color=int(self.lost),logo=int(self.in_replay))
def score(rows,base,tags,info):
    groups=np.array(tags)
    result=[]
    flags={"saved_gate":np.zeros(len(rows),bool)}
    for k in ("color","logo"):
        if info[k]["enabled"]:flags[k]=np.array([bool(r[k]) for r in rows])
    if len(flags)==3:flags["either"]=flags["color"]|flags["logo"]
    for name,flag in flags.items():
        emit=base & ~flag
        for group in ["live_center","replay","live_side","live_closeup","staff","other"]:
            pick=groups==group
            if not pick.any():continue
            result.append(dict(rule=name,group=group,frames=int(pick.sum()),flagged_pct=round(100*float(flag[pick].mean()),2),
                          emitted=int(emit[pick].sum()),emitted_pct=round(100*float(emit[pick].mean()),2),
                          extra_blocked=int((base&flag&pick).sum())))
    save(out/"comparison.csv",result)
    return result
def main():
    check(sha(ann)=="8c6bd7f346a7c951cd514ae2a76ae604547cf8c07c580b337bd4542e98765148","Camera label hash changed")
    check(settings["train_s"]==[240,420] and settings["evaluation_s"]==[780,1140],"Unexpected time ranges")
    with (src/"gate.csv").open() as f:prior=list(csv.DictReader(f))
    check(len(prior)==N and all(int(r["frame0"])==START+i for i,r in enumerate(prior)),"Saved frame indices differ")
    base=np.array([bool(int(r["emit"])) for r in prior])
    print("Replay check | reusing saved emissions | no tracking rerun")
    color,logo,info=fit()
    cue=Cues(color,logo)
    cap=open_at(video,START)
    rows=[]
    for i in range(N):
        im=decode(cap,START+i)
        rows.append(cue.step(im,i))
        if (i+1)%1500==0:print("Later excerpt",i+1,"/",N)
    cap.release()
    save(out/"frame_scores.csv",rows)
    tags,_=labels(ann,START,N)
    result=score(rows,base,tags,info)
    hits=[round(row["frame0"]/FPS,2) for row in rows if row["logo_hit"]]
    transitions=[(round((START+i)/FPS,2),tags[i]) for i in range(1,N) if (tags[i]=="replay")!=(tags[i-1]=="replay")]
    dump(out/"events.json",dict(detected_logo_s=hits,reference_changes_s=transitions))
    print("=== REPLAY CUE SUMMARY ===")
    print("Chelsea-Burnley | fit 04:00-07:00 | development check 13:00-19:00")
    for k,v in info.items():print(k,v)
    print("Reference replay state changes (s)",transitions)
    print("Detected logo times (s)",hits[:20],"| total",len(hits))
    print((out/"comparison.csv").read_text().strip())
    print("Saved-output diagnostic only. No fresh timing or tracker resets.")
    print("Saved",out.resolve())
if __name__=="__main__":main()
PY
touch "$dest/run.log"
nohup env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -u "$dest/run.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Replay check PID $pid. Check later with tail -n 36 ~/soccer_tracking/$dest/run.log"
tail -n +1 --pid="$pid" -f "$dest/run.log"
wait "$pid"
)
