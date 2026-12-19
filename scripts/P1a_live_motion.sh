#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/live_motion_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1-a paced development. Frozen opt120 plus online motion12, with paired scores."""
from pathlib import Path
import csv,hashlib,json,sys,subprocess,tempfile,shutil,gc,zipfile
from collections import Counter
import cv2,numpy as np
out=Path(__file__).resolve().parent
source=Path("results/integrated_bavJ36QX")
archive=Path("resources/p1a_dec13/data/SN-GSR-2024/valid.zip")
dev=Path("results/dev_tradeoff_0vU8ZQyO")
ids=Path("results/id_dev_VIfEG4Oz")
limits=[100,250,500,1000,2000]
def require(x,msg):
    if not x:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def eligible(im):return all(im.get(k) for k in ("has_labeled_pitch","has_labeled_camera","has_labeled_person"))

def prepare():
    old=read(source/"settings.json")
    cfg=read(dev/"settings.json")
    lcfg=read(ids/"settings.json")
    require(cfg["source"]==old["code"] and sha(dev/"engine.py")==cfg["engine"],"Engine changed")
    for k,h in cfg["source"].items():
        if k=="run.py":continue
        require(Path(k).name==k and k.endswith(".py") and sha(dev/k)==h,"Changed source "+k)
        shutil.copyfile(dev/k,out/k)
    require(sha(ids/"link.py")==lcfg["link"] and sha(out/"core.py")==lcfg["core"],"Identity source changed")
    shutil.copyfile(ids/"link.py",out/"link.py")
    code=(dev/"engine.py").read_text()
    def swap(a,b):
        nonlocal code
        require(code.count(a)==1,"Unexpected engine code "+a)
        code=code.replace(a,b)
    swap("    state=gate.Gate(model)","    from link import Link\n    linker=Link(12,False)\n    state=gate.Gate(model)")
    swap("            pos=sum(p['xy'] is not None for p in tracks)",'''            before=pc()
            joined=linker.step(i,epoch,tracks)
            it=iter(joined)
            for p in tracks:
                p['pitch_id']=next(it)['id'] if p['xy'] is not None else None
            pos=len(joined)
            link_ms=1000*(pc()-before)''')
    swap("complete=full,wall_time_unix_ns=", "complete=full,link_ms=link_ms,joins=len(linker.events),wall_time_unix_ns=")
    (out/"engine.py").write_text(code)
    require(sorted(c for c,g,key in cfg["clips"])==["SNGS-023","SNGS-041","SNGS-060","SNGS-079"],"Different dev clips")
    return old,cfg["clips"]

def data(z,c,key,folder):
    label=out/(c+"_labels.json")
    if c=="SNGS-060":
        p=Path(key)
        label.write_bytes(p.read_bytes())
        files=sorted([q for q in p.parent.rglob("*.jpg") if q.stem.isdigit()],key=lambda q:int(q.stem))
    else:
        label.write_bytes(z.read(key))
        files=[folder/f"{j:06d}.jpg" for j in range(1,751)]
        for f in files:f.write_bytes(z.read(str(Path(key).parent/"img1"/f.name)))
    d=read(label)
    ims=sorted(d["images"],key=lambda im:int(Path(im["file_name"]).stem))
    require(len(ims)==len(files)==750 and [int(f.stem) for f in files]==list(range(1,751)),"Missing frames "+c)
    gt=core.references(label,files)
    take=[i for i,im in enumerate(ims) if eligible(im)]
    return files,take,[gt[i] for i in take]

def losses(rows,tags):
    groups={}
    for s,g in zip(rows,tags):
        why=("blocked" if s["state"]!="live" else "skipped" if int(s["skip"]) else
            "no_boxes" if not int(s["boxes"]) else "no_xy" if not int(s["positions"]) else
            "late" if float(s["latency_ms"])>2000 else "timely")
        groups.setdefault(g,Counter())[why]+=1
    return groups


def stream(name,n,first,reader,model,proc,shape,tmp):
    path=out/(name+".csv")
    if path.exists():
        with path.open() as f:ok=len(list(csv.DictReader(f)))==n
        if not ok:path.replace(path.with_suffix(".partial"))
    cv2.setRNGSeed(0)
    return engine.stream(name,n,first,reader,model,proc,shape,tmp,interval=10,opt=True,threshold=120)

def check_records(name,rows,first,collect):
    from link import Link
    ref=Link(12,False)
    raw=[];linked=[];n=0
    with (out/(name+".jsonl")).open() as f:
        for i,line in enumerate(f):
            r=json.loads(line)
            s=rows[i]
            require(i+first==r["frame0"]==int(s["frame0"]) and int(s["wall_time_unix_ns"])==r["wall_time_unix_ns"],"Clock mismatch")
            a=[p for p in r["tracks"] if p["xy"] is not None]
            b=[dict(p,id=p["pitch_id"]) for p in a]
            verify=ref.step(i,r["epoch"],r["tracks"])
            require(len(b)==int(s["positions"]) and [p["id"] for p in b]==[p["id"] for p in verify],"ID mismatch")
            require(len(ref.events)==int(s["joins"]),"Event mismatch")
            if collect:
                raw.append([dict(p,id=(int(r["epoch"]),p["id"])) for p in a])
                linked.append(b)
            n+=1
    require(n==len(rows),"Incomplete stream")
    return raw,linked

def score(c,rows,take,gt):
    raw,linked=check_records(c,rows,0,True)
    scores=[]
    for ms in limits:
        results=[]
        for series in (raw,linked):
            pred=[series[i] if float(rows[i]["latency_ms"])<=ms else [] for i in take]
            results.append(core.quality(gt,pred))
        a,b=results
        require(a["F1_2m"]==b["F1_2m"] and a["pred"]==b["pred"],"Geometry changed")
        require("NA" not in (a["IDF1_2m"],b["IDF1_2m"]),"Invalid IDs in "+c)
        scores.append(dict(clip=c,ms=ms,eligible=len(take),ref=a["ref"],pred=a["pred"],matches=a["matched"],
            F1=a["F1_2m"],raw_IDF1=a["IDF1_2m"],motion_IDF1=b["IDF1_2m"],median_m=a["box_matched_median_m"]))
    return scores

def timing(name,rows,tags):
    s,groups=engine.stats(name,rows,tags)
    s.update(pos_by2s=sum(g["pos_by2s"] for g in groups),joins=int(rows[-1]["joins"]),
             link_p95_ms=round(float(np.percentile([float(r["link_ms"]) for r in rows],95)),4))
    return s,groups

def report(times,scores,groups,oldgroups,why):
    core.save(out/"timing.csv",times)
    core.save(out/"quality.csv",scores)
    core.save(out/"broadcast_groups.csv",groups)
    losses_out=[]
    for g,v in why.items():
        losses_out.append(dict(group=g,**{k:v[k] for k in ("blocked","skipped","no_boxes","no_xy","late","timely")}))
    core.save(out/"losses.csv",losses_out)
    def line(vals):return ",".join(map(str,vals))
    lines=["=== LIVE MOTION SUMMARY ===","4 GSR dev clips + Chelsea-Burnley 13-19 min | opt120 + motion12",
        "run,input_Hz,record_p95_ms,max_ms,late,skips,joins,eligible_s,10pos_s,10slot_s,link_p95_ms"]
    for a in times:
        lines.append(line([a[k] for k in ("run","input_Hz","record_p95_ms","max_ms","late_records","skips","joins","eligible_sec","sec_10pos","sec_10full","link_p95_ms")]))
    lines.append("GSR 2s | clip,position_frames_on_time,F1,raw_IDF1,motion_IDF1")
    for a in times[:-1]:
        v=next(r for r in scores if r["clip"]==a["run"] and r["ms"]==2000)
        lines.append(line([a["run"],a["pos_by2s"],v["F1"],v["raw_IDF1"],v["motion_IDF1"]]))
    lines.append("GSR equal clip means at 2 m | deadline_ms,F1,raw_IDF1,motion_IDF1")
    for ms in limits:
        lines.append(line([ms]+[round(float(np.mean([r[k] for r in scores if r["ms"]==ms])),3) for k in ("F1","raw_IDF1","motion_IDF1")]))
    lines.append("Broadcast group,frames,old_pos_2s,new_pos_2s,new_with_slot_2s,new_box_frames")
    for g in groups:
        b=next(a for a in oldgroups if a["group"]==g["group"])
        require(int(b["frames"])==g["frames"],"Camera group mismatch")
        lines.append(line([g["group"],g["frames"],b["pos_by2s"],g["pos_by2s"],g["full_by2s"],g["box_frames"]]))
    lines+=["Positions and slots count frames with at least one. No broadcast tracking truth. Both IDs use the same timed records.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

def main():
    global engine,core
    old,clips=prepare()
    import engine,core,tracker,gate
    cv2.setNumThreads(2)
    ann=Path("resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json")
    cues=Path("results/replay_cues_r1P8ftIM/cues.npz")
    require(sha(ann)==old["camera_labels"] and sha(cues)==old["template"],"Broadcast inputs changed")
    with np.load(cues,allow_pickle=False) as z:model=z["template"].copy(),float(z["logo_threshold"])
    video=Path(old["broadcast"])
    start,n=old["first"],old["frames"]
    require(video.is_file() and (start,n)==(19500,9000),"Unexpected broadcast source")
    tags,_=gate.labels(ann,start,n)
    with (source/"groups.csv").open() as f:oldgroups=list(csv.DictReader(f))
    cfg=dict(clips=clips,gpu=tracker.torch.cuda.get_device_name(),torch=str(tracker.torch.__version__),cv=cv2.__version__,
        code={p.name:sha(p) for p in out.glob("*.py")},broadcast=str(video),first=start,frames=n,template=sha(cues),camera_labels=sha(ann),
        settings="25 Hz opt120 interval 10. Motion12 applied after team and slots, before timestamp and flush. No PRTReID. GSR no logo. Chelsea same logo. Per-clip warm-up, archive extraction and scoring excluded.",
        schema="id is raw tracker ID (scored within each reset epoch), pitch_id is causal motion ID on positioned tracks only, scoped to this run. Frame0 and wall_time_unix_ns are stamped for every output.",
        timing="From scheduled input to flushed JSONL. Counts by emission second. All GSR seconds or full live-center seconds on broadcast. Full requires one positioned player or keeper with team and slot.")
    if (out/"settings.json").exists():require(read(out/"settings.json")==cfg,"Configuration changed")
    tracker.dump(out/"settings.json",cfg)
    print("Warming up",cfg["gpu"],"| 4 x 30 seconds plus 6 min broadcast")
    times=[];scores=[]
    proc=subprocess.Popen([str(core.pilot/".venv/bin/python"),"-u",str(out/"anchor.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    try:
        require(core.receive(proc)=="ready","Worker setup failed")
        with zipfile.ZipFile(archive) as z:
            for c,g,key in clips:
                with tempfile.TemporaryDirectory(dir=out) as d:
                    files,take,gt=data(z,c,key,Path(d))
                    require(sha(out/(c+"_labels.json"))==sha(dev/(c+"_labels.json")),"GSR labels changed")
                    rows=stream(c,750,0,lambda i:cv2.imread(str(files[i])),None,proc,(1080,1920,3),Path(d)/"frame.npy")
                    scores+=score(c,rows,take,gt)
                    times.append(timing(c,rows,["live_center"]*750)[0])
                    core.save(out/"quality.csv",scores)
                    gc.collect()
                    tracker.torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory(dir=out) as d:
            cap=gate.open_at(video,start)
            shape=(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),3)
            try:br=stream("broadcast",n,start,lambda i:gate.decode(cap,start+i),model,proc,shape,Path(d)/"frame.npy")
            finally:cap.release()
        proc.stdin.write("null\n")
        proc.stdin.flush()
        require(proc.wait(timeout=60)==0,"Worker failed")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    check_records("broadcast",br,start,False)
    t,groups=timing("broadcast",br,tags)
    report(times+[t],scores,groups,oldgroups,losses(br,tags))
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
echo "Live motion test | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 30 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

