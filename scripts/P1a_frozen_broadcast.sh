#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/frozen_broadcast_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Frozen P1-a. One continuous Chelsea-Burnley broadcast run. No player ground truth."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,shutil,csv,subprocess,tempfile,zipfile
import cv2,numpy as np
out=Path(__file__).resolve().parent
src=Path("results/frozen_gsr_V8T97i35")
mot=Path("results/frozen_mot_8dezkhqe")
ann=Path("resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json")
cues=Path("results/replay_cues_r1P8ftIM/cues.npz")
N=45*60*25
A=13*60*25
B=19*60*25
def check(test,msg):
    if not test:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,t):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(t)
    tmp.replace(p)
def digest(video):
    h=hashlib.sha256()
    with video.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def overlap():
    # Look for identical decoded source frames, independent of clip naming.
    def sample(path,clips):
        found=defaultdict(dict)
        with zipfile.ZipFile(path) as z:
            for k in z.namelist():
                p=Path(k)
                if p.parent.name!="img1" or p.parent.parent.name not in clips or not p.stem.isdigit():continue
                i=int(p.stem)
                if i not in (1,375,750):continue
                im=cv2.imdecode(np.frombuffer(z.read(k),np.uint8),cv2.IMREAD_COLOR)
                check(im is not None,"Cannot decode "+k)
                found[p.parent.parent.name][i]=hashlib.sha256(im.tobytes()).hexdigest()
        check(set(found)==set(clips) and all(len(x)==3 for x in found.values()),"Incomplete clip sample")
        return {k:tuple(v[i] for i in (1,375,750)) for k,v in found.items()}
    gc=read(src/"settings.json")
    tc=read(mot/"settings.json")
    g=sample(Path("resources/p1a_dec13/data/SN-GSR-2024/test.zip"),gc["clips"]["test"])
    t=sample(Path(tc["archive"]),tc["clips"])
    pairs=[]
    for c,v in sorted(t.items()):
        same=[k for k,u in g.items() if v==u]
        pairs.append(dict(tracking=c,exact_GSR=" ".join(same),max_equal_samples=max(sum(x==y for x,y in zip(v,u)) for u in g.values())))
    import core
    core.save(out/"sample_overlap.csv",pairs)
    write(out/"sample_hashes.json",json.dumps(dict(tracking=t,gsr=g),indent=2))
    return f"Three matching decoded frames at 1/375/750 | {sum(p['max_equal_samples']==3 for p in pairs)}/{len(t)} MOT clips match a GSR test clip. Sampling cannot prove independence."

def run(video,model):
    import gate,core,engine
    path=out/"half.csv"
    if path.exists():
        saved=table(path)
        if len(saved)==N and (out/"half.jsonl").exists():
            print("Reusing complete continuous run")
            return saved
        path.replace(out/"half.partial")
    cv2.setRNGSeed(0)
    cap=cv2.VideoCapture(str(video))
    check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-25)<.01,"Video must be 25 fps")
    shape=(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),3)
    proc=subprocess.Popen([str(core.pilot/".venv/bin/python"),"-u",str(out/"anchor.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    try:
        check(core.receive(proc)=="ready","Worker setup failed")
        with tempfile.TemporaryDirectory(dir=out) as d:
            rows=engine.stream("half",N,0,lambda i:gate.decode(cap,i),model,proc,shape,Path(d)/"frame.npy",
                               interval=10,opt=True,threshold=120)
        proc.stdin.write("null\n")
        proc.stdin.flush()
        check(proc.wait(timeout=60)==0,"Worker failed")
        return rows
    finally:
        cap.release()
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()

def check_rows(rows):
    check(len(rows)==N,"Incomplete timing")
    n=0
    with (out/"half.jsonl").open() as f:
        for i,line in enumerate(f):
            r=json.loads(line);s=rows[i]
            check(i==int(s["frame0"])==r["frame0"] and r["wall_time_unix_ns"]==int(s["wall_time_unix_ns"]),"Clock mismatch")
            check(r["anchor_frame0"] is None or r["anchor_frame0"]<=i,"Future map")
            pts=[p for p in r["tracks"] if p["xy"] is not None]
            check(len(pts)==int(s["positions"]) and len(r["tracks"])==int(s["boxes"]),"Position count mismatch")
            ids=[p["pitch_id"] for p in pts]
            check(None not in ids and len(set(ids))==len(ids),"Identity mismatch")
            n+=1
    check(n==N,"Incomplete JSONL")

def spans(mask):
    return list(zip(np.flatnonzero(np.diff(np.r_[0,mask.astype(int)])==1),
                    np.flatnonzero(np.diff(np.r_[mask.astype(int),0])==-1)+1))

def score(rows,tags,ends):
    import core
    check(len(tags)==N,"Tag length")
    tags=np.array(tags)
    def col(k):return np.array([float(r[k]) for r in rows])
    def count(m):return int(np.count_nonzero(m))
    def pct(a,b):return round(100*a/b,2) if b else "NA"
    t=col("output_s")
    lag=col("latency_ms")
    check(np.isfinite(lag).all() and min(lag)>=0 and np.all(np.diff(t)>=0) and
        np.allclose(t-np.arange(N)/25,lag/1000,atol=1e-5),"Timing mismatch")
    bx=col("boxes")>0;pos=col("positions")>0;full=col("complete")>0
    check(not (full&~pos).any() and not (pos&~bx).any(),"Invalid record counts")
    timely=lag<=2000
    cuts=col("cut")>0
    flag=np.array([r["state"]=="suspected_replay" for r in rows])
    idx=np.arange(N)
    windows=[("all_00_45",0,N),("dev_13_19",A,B),("later_19_45",B,N)]
    stats=[];groups=[];episodes=[];secs=[];boundaries=[]
    for name,start,stop in windows:
        sel=(idx>=start)&(idx<stop)
        total=count(sel)
        sub=lag[sel]
        rate=round(total/max(total/25,t[stop-1]-start/25),3)
        rec=dict(window=name,frames=total,input_Hz=rate,p95_ms=round(float(np.percentile(sub,95)),2),max_ms=round(float(max(sub)),2),
                 late=count(sel&~timely),late_pos=count(sel&pos&~timely),skips=count(sel&(col("skip")>0)),
                 cuts=count(sel&cuts),resets=count(sel&(col("reset")>0)),logos=count(sel&(col("logo")>0)),
                 timely_pos=count(sel&pos&timely),timely_slot=count(sel&full&timely))
        stats.append(rec)
        if start==0:continue
        gt=[v for v in ends if 40*start<=v<40*stop]
        pred=[int(i)*40 for i in np.flatnonzero(sel&cuts)]
        i=j=hits=0
        while i<len(gt) and j<len(pred):
            if gt[i]<pred[j]-200:i+=1
            elif pred[j]<gt[i]-200:j+=1
            else:i+=1;j+=1;hits+=1
        boundaries.append(dict(window=name,reference=len(gt),cuts=len(pred),within_200ms=hits,
                               precision_pct=pct(hits,len(pred)),recall_pct=pct(hits,len(gt))))
        center=sel&(tags=="live_center")
        eligible=center.reshape(-1,25).all(1)
        def bins(m):
            use=center&timely&m&(t<N/25)
            return np.bincount(np.floor(t[use]).astype(int),minlength=N//25)
        p=bins(pos);s=bins(full)
        for k in np.flatnonzero(eligible):
            secs.append(dict(window=name,second=int(k),time=f"{k//60:02d}:{k%60:02d}",positions=p[k],with_slot=s[k]))
        rec.update(center_seconds=count(eligible),ge10_pos=count(eligible&(p>=10)),ge10_slot=count(eligible&(s>=10)))
        replay=sel&(tags=="replay")
        stretches=spans(replay)
        rec.update(replay_stretches=len(stretches),with_box=sum(bool(bx[x:y].any()) for x,y in stretches),
                   with_position=sum(bool(pos[x:y].any()) for x,y in stretches))
        for x,y in stretches:
            episodes.append(dict(window=name,start_s=x/25,stop_s=y/25,frames=y-x,boxes=count(bx[x:y]),positions=count(pos[x:y])))
        for group in ("live_center","live_side","live_closeup","replay","staff","other","replay_or_staff"):
            mask=sel&((tags==group) if group!="replay_or_staff" else np.isin(tags,["replay","staff"]))
            n=count(mask)
            if not n:continue
            groups.append(dict(window=name,group=group,frames=n,flagged=count(mask&flag),box_frames=count(mask&bx),
                     pos_frames=count(mask&pos),pos_pct=pct(count(mask&pos),n),pos_2s=count(mask&pos&timely),
                     pos_2s_pct=pct(count(mask&pos&timely),n),slot_2s=count(mask&full&timely)))
    files=[]
    for file,rr in [("timing",stats),("groups",groups),("boundaries",boundaries),("episodes",episodes),("center_seconds",secs)]:
        if not rr:continue
        fields=list(dict.fromkeys(k for r in rr for k in r))
        core.save(out/(file+".csv"),[{k:r.get(k,"") for k in fields} for r in rr])
        if file in ("timing","groups","boundaries"):files.append((out/(file+".csv")).read_text().strip())
    return files

def main():
    cfg=read(src/"settings.json")
    check((cfg["min_boxes"],cfg["threshold_ms"],cfg["interval"],cfg["fps"])==(4,120,10,25),"Unexpected setup")
    base=Path(cfg["source"])
    check(sha(base/"settings.json")==cfg["source_hash"],"Loose4 manifest changed")
    orig=read(base/"settings.json")
    for k,h in cfg["code"].items():
        if k=="run.py":continue
        check(Path(k).name==k and k.endswith(".py") and sha(src/k)==h,"Changed code "+k)
        shutil.copyfile(src/k,out/k)
    import gate,tracker
    cv2.setNumThreads(2)
    video=Path(orig["broadcast"])
    check(video.is_file() and sha(ann)==orig["camera_labels"] and sha(cues)==orig["template"],"Changed Chelsea inputs")
    with np.load(cues,allow_pickle=False) as z:model=z["template"].copy(),float(z["logo_threshold"])
    check(shutil.disk_usage(out).free>3*1024**3,"Insufficient output space")
    settings=dict(source=str(src),source_hash=sha(src/"settings.json"),video=str(video),video_sha=digest(video),
        code={p.name:sha(p) for p in out.glob("*.py")},camera_labels=sha(ann),template=sha(cues),frames=N,
        gpu=tracker.torch.cuda.get_device_name(),torch=str(tracker.torch.__version__),cv=cv2.__version__,
        protocol="One continuous 25 Hz run over first 45 video minutes. Scheduled input to JSONL flush. Setup, scoring and sample checks excluded. No logo retraining. No resets at evaluation boundaries. Late >2000ms.",
        scoring="Camera tags only on 13-19 and 19-45 min. Same match, later video also used for earlier gate tests. Shot end convention. Full center seconds using on-time source-center frames binned by emission time. No player accuracy claim.")
    path=out/"settings.json"
    if path.exists():check(read(path)==settings,"Changed settings")
    write(path,json.dumps(settings,indent=2))
    print("Frozen broadcast |",settings["gpu"],"| 67500 inputs | 45 video minutes | 25 Hz",flush=True)
    rows=run(video,model)
    print("Checking records and camera coverage",flush=True)
    check_rows(rows)
    tags,ends=gate.labels(ann,A,N-A)
    tags=["unscored"]*A+list(tags)
    check(Counter(tags[B:])==Counter(live_center=28896,live_closeup=6044,replay=3656,staff=346,other=58),"Camera groups changed")
    results=score(rows,tags,ends)
    print("Checking GSR and tracking archive samples after timing",flush=True)
    try:audit=overlap()
    except Exception as exc:audit="Sample overlap check unavailable: "+str(exc)
    lines=["=== FROZEN BROADCAST SUMMARY ===","Chelsea-Burnley | 00-45 continuous timing | camera groups 13-19 and 19-45",
        *results,audit,"Same-match stress test. Boxes, positions and slots count nonempty frames. No broadcast player truth.",
        "Reference boundaries use one-to-one matching within 200 ms. Replay and staff are reported separately from close-ups.",
        "Saved "+str(out)]
    write(out/"summary.txt","\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)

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
echo "Frozen broadcast | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 45 $d/run.log"
echo "Restart an interrupted continuous run with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

