#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/filter_dev_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Chelsea-Burnley development only. Shared detections, map and output times."""
from pathlib import Path
import hashlib,json,subprocess,tempfile,shutil,csv
from collections import Counter
import cv2,numpy as np
out=Path(__file__).resolve().parent
source=Path("results/live_motion_L9PTKuWX")
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

def prepare():
    old=read(source/"settings.json")
    for k,h in old["code"].items():
        if k=="run.py":continue
        require(Path(k).name==k and k.endswith(".py") and sha(source/k)==h,"Source changed "+k)
        shutil.copyfile(source/k,out/k)
    code=(source/"engine.py").read_text()
    def swap(a,b):
        nonlocal code
        require(code.count(a)==1,"Unexpected engine source "+a)
        code=code.replace(a,b)
    # Preserve the live keep decision. Extra fields never enter the tracker or identity history.
    swap("            people=core.positions(boxes,H) if keep else []",'''            med_h=float(np.median([(b[4]-b[2])/img.shape[0] for b in boxes])) if len(boxes) else 0.
            centers=[(b[1]+b[3])/(2*img.shape[1]) for b in boxes]
            span=max(centers)-min(centers) if centers else 0.
            candidates=core.positions(boxes,H) if len(boxes) else []
            possible=sum(p['xy'] is not None for p in candidates)
            people=candidates if keep else []''')
    swap("raw_boxes=len(boxes),state=view","raw_boxes=len(boxes),green=float(green),med_h=med_h,span=span,possible=possible,kept=int(keep),state=view")
    (out/"engine.py").write_text(code)
    return old

def compare(rows,tags,start):
    import core,engine
    n=len(rows)
    require(n==len(tags) and n%25==0,"Frame count mismatch")
    def col(k):return np.array([float(s[k]) for s in rows])
    def count(m):return int(m.sum())
    sec=n//25
    tags=np.asarray(tags)
    center=tags=="live_center"
    eligible=center.reshape(sec,25).all(1)
    t=col("output_s")
    lag=col("latency_ms")
    ok=lag<=2000
    b=col("raw_boxes")
    h=col("med_h")
    span=col("span")
    green=col("green")>=.30
    valid=(col("detect")==1)&green
    xy=col("possible")>0
    base=valid&(b>=6)&(h<=.25)
    # Prespecified development alternatives. All use the existing upstream replay and view gate.
    sparse=valid&(b>=4)&(b<6)&(h<=.16)&(span>=.35)
    strict=valid&(b>=6)&(h<=.16)
    masks=dict(base6=base,loose4=valid&(b>=4)&(h<=.25),guard4=base|sparse,
               strict6=strict,strict4=strict|sparse)
    require(np.all(col("frame0")==np.arange(start,start+n)) and np.all(np.diff(t)>=0),"Frame order")
    require(np.allclose(t-np.arange(n)/25,lag/1000,atol=1e-5),"Timing mismatch")
    require(np.array_equal(base,col("kept")==1) and np.array_equal(base,col("boxes")>0),"Baseline keep mismatch")
    require(np.array_equal(col("positions"),np.where(base,col("possible"),0)),"Position count mismatch")
    def bins(m):
        return np.bincount(np.floor(t[m&ok&center&(t<sec)]).astype(int),minlength=sec)
    def stamp(i):
        v=start//25+int(i)
        return f"{v//60:02d}:{v%60:02d}"
    timing,_=engine.stats("broadcast",rows,tags)
    core.save(out/"timing.csv",[timing])
    base_bins=bins(base&xy)
    require(timing["sec_10pos"]==count(eligible&(base_bins>=10)),"Engine disagrees with baseline")
    groups=[];table=[];seconds=[];summary=[]
    for name,mask in masks.items():
        pos=mask&xy
        bysec=bins(pos)
        seconds.append(bysec)
        for g in sorted(set(tags)):
            sel=tags==g
            groups.append(dict(rule=name,group=g,frames=count(sel),boxes=count(sel&mask),positions=count(sel&pos),
                          by2s=count(sel&pos&ok),added=count(sel&pos&ok&~base),lost=count(sel&base&xy&ok&~mask)))
        def hits(g):return count((tags==g)&pos&ok)
        summary.append(dict(rule=name,center=hits("live_center"),side=hits("live_side"),close=hits("live_closeup"),
            replay=hits("replay"),staff=hits("staff"),other=hits("other"),sec10=count(eligible&(bysec>=10)),
            gained_s=count(eligible&(base_bins<10)&(bysec>=10)),lost_s=count(eligible&(base_bins>=10)&(bysec<10)),
            replay_boxes=count(mask&(tags=="replay")),staff_boxes=count(mask&(tags=="staff"))))
    for j in np.flatnonzero(eligible):
        sl=slice(j*25,j*25+25)
        reasons=Counter()
        for i in range(sl.start,sl.stop):
            s=rows[i]
            reason=("gate" if s["state"]!="live" else "skip" if int(s["skip"]) else "empty" if b[i]==0 else
                    "green" if not green[i] else "few_tall" if b[i]<6 and h[i]>.25 else "few" if b[i]<6 else
                    "tall" if h[i]>.25 else "no_xy" if not xy[i] else "late" if not ok[i] else "ok")
            reasons[reason]+=1
        table.append(dict(video=stamp(j),**{k:int(a[j]) for k,a in zip(masks,seconds)},
                   **{k:reasons[k] for k in "gate skip empty green few_tall few tall no_xy late ok".split()}))
    require(len(table)>0,"No center seconds")
    core.save(out/"groups.csv",groups)
    core.save(out/"seconds.csv",table)
    core.save(out/"rules.csv",summary)
    lines=["=== FILTER DEVELOPMENT SUMMARY ===","Chelsea-Burnley 13-19 min | 1 instrumented base6 run | shared times",
       "Frames "+str(dict(Counter(tags.tolist())))+" | full center seconds "+str(len(table)),
       "Timed base6 "+str({k:timing[k] for k in ("input_Hz","record_p95_ms","max_ms","late_records","skips","sec_10pos")}),
       "On-time frames with positions by source view | sec10 by emission second | replay/staff boxes count all frames",
       (out/"rules.csv").read_text().strip(),"Center seconds below 10 under any rule (first 12) | reasons by base6 input second",
       ",".join(table[0])]
    misses=[r for r in table if min(r[k] for k in masks)<10]
    lines+=[",".join(map(str,r.values())) for r in misses[:12]]
    lines+=["Total such seconds "+str(len(misses))+" | alternatives estimated only. Camera labels measure coverage, not player accuracy.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

def main():
    old=prepare()
    import engine,core,tracker,gate
    cv2.setNumThreads(2)
    ann=Path("resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json")
    cues=Path("results/replay_cues_r1P8ftIM/cues.npz")
    require(sha(ann)==old["camera_labels"] and sha(cues)==old["template"],"Broadcast inputs changed")
    with np.load(cues,allow_pickle=False) as z:model=z["template"].copy(),float(z["logo_threshold"])
    video=Path(old["broadcast"])
    start,n=old["first"],old["frames"]
    require(video.is_file() and (start,n)==(19500,9000),"Unexpected broadcast source")
    cfg=dict(source=sha(source/"settings.json"),first=start,frames=n,broadcast=str(video),camera_labels=sha(ann),template=sha(cues),
        code={p.name:sha(p) for p in out.glob("*.py")},gpu=tracker.torch.cuda.get_device_name(),cv=cv2.__version__,
        rules="base6 >=6, height <=25%. loose4 >=4, height <=25%. strict6 >=6, height <=16%. guard4 and strict4 add 4-5 if height <=16% and span >=35% to base6 and strict6 respectively. Height is median box height divided by image height. Span is range of horizontal centers divided by image width.",
        mode="opt120 motion12. Base6 is live, with extra diagnostics. All other rules reuse the same detections, map and timestamps. No alternate histories or slot/timing claim.")
    if (out/"settings.json").exists():require(read(out/"settings.json")==cfg,"Config changed")
    tracker.dump(out/"settings.json",cfg)
    path=out/"broadcast.csv"
    if path.exists():
        with path.open() as f:complete=len(list(csv.DictReader(f)))==n
        if not complete:path.replace(path.with_suffix(".partial"))
    print("Warming up",cfg["gpu"],"| 6 min broadcast")
    proc=subprocess.Popen([str(core.pilot/".venv/bin/python"),"-u",str(out/"anchor.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    try:
        require(core.receive(proc)=="ready","Worker setup failed")
        cv2.setRNGSeed(0)
        with tempfile.TemporaryDirectory(dir=out) as d:
            cap=gate.open_at(video,start)
            shape=(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),3)
            try:br=engine.stream("broadcast",n,start,lambda i:gate.decode(cap,start+i),model,proc,shape,Path(d)/"frame.npy",interval=10,opt=True,threshold=120)
            finally:cap.release()
        proc.stdin.write("null\n")
        proc.stdin.flush()
        require(proc.wait(timeout=60)==0,"Worker failed")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    tags,_=gate.labels(ann,start,n)
    require(Counter(tags)==Counter(live_center=4447,live_side=523,live_closeup=2365,replay=1297,staff=203,other=165),"Unexpected camera labels")
    compare(br,tags,start)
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
echo "Filter comparison | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 30 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

