#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/loose4_live_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1-a paced development. Measure loose4 on four GSR clips and the same six broadcast minutes."""
from pathlib import Path
import csv,hashlib,json,sys,subprocess,tempfile,shutil,gc,zipfile
import cv2,numpy as np
out=Path(__file__).resolve().parent
source=Path("results/live_motion_L9PTKuWX")
archive=Path("resources/p1a_dec13/data/SN-GSR-2024/valid.zip")
study=Path("results/filter_dev_vt8o1WnW")
limits=[100,250,500,1000,2000]
def require(x,msg):
    if not x:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def eligible(im):return all(im.get(k) for k in ("has_labeled_pitch","has_labeled_camera","has_labeled_person"))

def table(p):
    with p.open() as f:return list(csv.DictReader(f))

def prepare():
    old=read(source/"settings.json")
    for k,h in old["code"].items():
        if k=="run.py":continue
        require(Path(k).name==k and k.endswith(".py") and sha(source/k)==h,"Changed source "+k)
        shutil.copyfile(source/k,out/k)
    code=(source/"engine.py").read_text()
    needle="keep=bool(detect and len(boxes)>=6 and green>=.30 and"
    require(code.count(needle)==1,"Expected one optimized six-person filter")
    (out/"engine.py").write_text(code.replace(needle,needle.replace(">=6",">=4")))
    require(sorted(c for c,g,key in old["clips"])==["SNGS-023","SNGS-041","SNGS-060","SNGS-079"],"Different dev clips")
    require(read(study/"settings.json")["source"]==sha(source/"settings.json"),"Different base6 source")
    require(any(r["rule"]=="loose4" for r in table(study/"rules.csv")),"Missing comparison")
    return old,old["clips"]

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

def report(times,scores,groups,br,tags,start):
    core.save(out/"timing.csv",times)
    core.save(out/"quality.csv",scores)
    core.save(out/"broadcast_groups.csv",groups)
    prev=table(source/"broadcast.csv")
    oldscores=table(source/"quality.csv")
    oldgroups=table(source/"broadcast_groups.csv")
    estimate=next(r for r in table(study/"rules.csv") if r["rule"]=="loose4")
    require(len(br)==len(prev)==len(tags)==9000,"Missing records")
    require(all(int(a["frame0"])==int(b["frame0"])==start+i for i,(a,b) in enumerate(zip(prev,br))),"Misaligned streams")
    old,og=engine.stats("broadcast",prev,tags)
    by_view={r["group"]:r for r in oldgroups}
    require(all(g["pos_by2s"]==int(by_view[g["group"]]["pos_by2s"]) for g in og),"Saved totals changed")
    center=np.asarray(tags)=="live_center"
    eligible=center.reshape(-1,25).all(1)
    require(eligible.sum()==170,"Different evaluation interval")
    def bins(rows,key):
        t=np.asarray([float(r["output_s"]) for r in rows])
        valid=np.asarray([int(r[key])>0 and float(r["latency_ms"])<=2000 for r in rows])
        return np.bincount(np.floor(t[center&valid&(t<360)]).astype(int),minlength=360)
    a,b=bins(prev,"positions"),bins(br,"positions")
    u,v=bins(prev,"complete"),bins(br,"complete")
    for counts,rec,key in [(a,old,"sec_10pos"),(b,times[-1],"sec_10pos"),(u,old,"sec_10full"),(v,times[-1],"sec_10full")]:
        require(int((counts[eligible]>=10).sum())==rec[key],"Count mismatch")
    seconds=[]
    for j in np.flatnonzero(eligible):
        t=start//25+int(j)
        seconds.append(dict(video=f"{t//60:02d}:{t%60:02d}",base6=a[j],loose4=b[j],base6_slot=u[j],loose4_slot=v[j]))
    core.save(out/"center_seconds.csv",seconds)
    def line(*xs):return ",".join(map(str,xs))
    lines=["=== LOOSE4 LIVE SUMMARY ===","Development | 4 GSR clips + Chelsea-Burnley 13-19 min | separate measured runs",
        "run,input_Hz,record_p95_ms,max_ms,late,skips,eligible_s,10pos_s,10slot_s"]
    for r in [old]+times:
        label="saved_base6" if r is old else r["run"]+"_loose4"
        lines.append(line(label,*[r[k] for k in ("input_Hz","record_p95_ms","max_ms","late_records","skips","eligible_sec","sec_10pos","sec_10full")]))
    lines.append("GSR at 2m by 2s | clip,base_F1,loose_F1,base_IDF1,loose_IDF1,loose_position_frames")
    pairs=[]
    for t in times[:-1]:
        c=t["run"]
        def result(data):return next(r for r in data if r["clip"]==c and int(r["ms"])==2000)
        x,y=result(oldscores),result(scores)
        require(all(int(x[k])==int(y[k]) for k in ["ref","eligible"]),"Different scoring frames")
        vals=[float(z[k]) for k in ("F1","motion_IDF1") for z in (x,y)]
        pairs.append(vals)
        lines.append(line(c,*vals,t["pos_by2s"]))
    lines.append(line("equal clip means",*[round(float(z),3) for z in np.mean(pairs,axis=0)]))
    lines.append("group,frames,saved_base6_2s,estimated_loose4_2s,live_loose4_2s,live_loose4_slot_2s,live_loose4_box_frames")
    for g in groups:
        k=g["group"]
        before=by_view[k]
        require(int(before["frames"])==g["frames"],"Camera label mismatch")
        ek={"live_center":"center","live_side":"side","live_closeup":"close"}.get(k,k)
        lines.append(line(k,g["frames"],before["pos_by2s"],estimate[ek],g["pos_by2s"],g["full_by2s"],g["box_frames"]))
    lines.append("Full center seconds reaching 10 positions | saved base6 %s | estimated loose4 %s | live loose4 %s | gained %d | lost %d"%(
        old["sec_10pos"],estimate["sec10"],times[-1]["sec_10pos"],int((eligible&(a<10)&(b>=10)).sum()),int((eligible&(a>=10)&(b<10)).sum())))
    lines.append("Below 10 in either measured run (first 10) | video,base6,loose4,base6_slot,loose4_slot")
    lines.extend(line(*r.values()) for r in [r for r in seconds if min(list(r.values())[1:])<10][:10])
    lines+=["Counts are frames with at least one output. Slot counts measure availability. Broadcast has camera labels only.",
            "Estimated loose4 used the separate filter study. Individual runs can vary with scheduling.","Saved "+str(out)]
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
    cfg=dict(clips=clips,gpu=tracker.torch.cuda.get_device_name(),torch=str(tracker.torch.__version__),cv=cv2.__version__,
        code={p.name:sha(p) for p in out.glob("*.py")},broadcast=str(video),first=start,frames=n,template=sha(cues),camera_labels=sha(ann),
        base_sha=sha(source/"settings.json"),study_sha=sha(study/"rules.csv"),min_boxes=4,
        settings="Loose4. 25 Hz opt120 interval 10. Motion12 applied after team and slots, before timestamp and flush. No PRTReID. GSR no logo. Chelsea same logo. Per-clip warm-up, archive extraction and scoring excluded.",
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
                    require(sha(out/(c+"_labels.json"))==sha(source/(c+"_labels.json")),"GSR labels changed")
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
    report(times+[t],scores,groups,br,tags,start)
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
echo "Loose4 live test | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 40 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

