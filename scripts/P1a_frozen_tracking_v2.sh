#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/frozen_mot_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1-a: frozen 25 Hz person-box evaluation. No training or threshold selection."""
from pathlib import Path
from collections import Counter
import configparser,csv,gc,hashlib,io,json,re,shutil,subprocess,sys,tempfile,zipfile
import numpy as np
out=Path(__file__).resolve().parent
src=Path("results/frozen_gsr_V8T97i35")
old=Path("results/heldout_D_20261210_025821_710043")
budgets=(100,250,500,1000,2000,"all")
def check(x,msg):
    if not x:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p):
    with p.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def save(p,rows):
    t=p.with_suffix(".tmp")
    with t.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    t.replace(p)

def inventory(z):
    clips=[]
    members=set(z.namelist())
    for key in sorted(members):
        m=re.fullmatch(r"(?:[^/]+/)*(SNMOT-\d+)/gameinfo\.ini",key)
        if not m or "__MACOSX/" in key:continue
        c=m[1]
        prefix=key[:-len("gameinfo.ini")]
        ini=configparser.ConfigParser()
        ini.read_string(z.read(prefix+"seqinfo.ini").decode("utf-8-sig"))
        s=ini["Sequence"]
        n=int(s["seqLength"])
        check(n>0 and n%25==0 and float(s["frameRate"])==25,c+" unexpected frame rate or duration")
        regex=re.compile(re.escape(prefix+s["imDir"].strip("/")+"/")+r"(\d+)"+re.escape(s["imExt"]))
        images=sorted((int(q[1]),k) for k in members for q in [regex.fullmatch(k)] if q)
        check([i for i,k in images]==list(range(1,n+1)),c+" missing or duplicate images")
        check(prefix+"gt/gt.txt" in members,c+" missing tracking labels")
        desc=z.read(key).decode("utf-8-sig")
        game=re.search(r"(?im)^\s*gameID\s*=\s*(\d+)",desc)
        check(game,c+" missing gameID")
        clips.append(dict(clip=c,game=int(game[1]),n=n,prefix=prefix,shape=[int(s["imHeight"]),int(s["imWidth"]),3],
            images=[k for i,k in images]))
    check(clips and len({r["clip"] for r in clips})==len(clips),"Missing or duplicate tracking sequences")
    return clips

def prior_ids():
    for p in [old/"manifest.csv",old/"per_clip.csv"]:
        if p.exists():return sorted({r["clip"] for r in table(p)})
    return sorted(p.stem for p in old.glob("SNMOT-*.jsonl"))

def run_one(d,z,proc):
    import cv2,engine,tracker
    c,n=d["clip"],d["n"]
    t=out/(c+".csv")
    if t.exists() and len(table(t))!=n:t.replace(t.with_suffix(".partial"))
    with tempfile.TemporaryDirectory(dir=out) as folder:
        folder=Path(folder)
        fs=[folder/Path(k).name for k in d["images"]]
        if not (t.exists() and (out/(c+".jsonl")).exists()):
            for p,k in zip(fs,d["images"]):p.write_bytes(z.read(k))
        cv2.setRNGSeed(0)
        rows=engine.stream(c,n,0,lambda i:cv2.imread(str(fs[i])),None,proc,tuple(d["shape"]),folder/"frame.npy",
            interval=10,opt=True,threshold=120)
    check(len(rows)==n,c+" incomplete")
    rec,_=engine.stats(c,rows,["live_center"]*n)
    gc.collect()
    tracker.torch.cuda.empty_cache()
    return dict(game=d["game"],frames=n,**rec)

def labels(z,d,audit=None):
    meta=z.read(d["prefix"]+"gameinfo.ini").decode("utf-8-sig")
    role={int(k):v.strip().lower() for k,v in re.findall(r"(?im)^\s*trackletID_(\d+)[ \t]*=[ \t]*([^;\r\n]+)",meta)}
    data=np.loadtxt(io.BytesIO(z.read(d["prefix"]+"gt/gt.txt")),delimiter=",",ndmin=2)
    gt=[[] for _ in range(d["n"])]
    for a in data:
        f,i,x,y,w,h,flag=a[:7]
        if flag<=0:continue
        r=role.get(int(i),"")
        check(r and i==int(i),f"{d['clip']} missing label for track {i}")
        if not r.startswith(("player","goalkeeper","referee")):
            if audit is not None:audit[d["clip"],int(i),r]+=1
            continue
        check(f==int(f) and 1<=f<=len(gt) and i==int(i) and np.isfinite(a[:7]).all() and min(w,h)>0,"Invalid GT")
        gt[int(f)-1].append((int(i),(x,y,w,h)))
    check(any(gt),"Empty people labels")
    return gt

def boxes(c,n,legacy=False):
    path=old if legacy else out
    csvrows=table(path/(c+(".timing.csv" if legacy else ".csv")))
    check(len(csvrows)==n,c+" bad timing length")
    streams={"D":[]} if legacy else {"boxes":[],"position_raw":[],"position_link":[]}
    latency=[]
    with (path/(c+".jsonl")).open() as f:
        for i,line in enumerate(f):
            r=json.loads(line);s=csvrows[i]
            lag=float(s["latency_ms"])
            check(np.isfinite(lag) and lag>=0 and abs((float(s["output_s"])-i/25)*1000-lag)<.01,c+" timing mismatch")
            latency.append(lag)
            for series in streams.values():series.append([])
            if legacy:
                check(i+1==r["frame"]==int(s["frame"]),"D frame mismatch")
                for tid,x,y,right,bottom,conf in r["tracks_id_x1_y1_x2_y2_conf"]:
                    streams["D"][-1].append((tid,(x,y,right-x,bottom-y)))
                continue
            check(r["frame0"]==int(s["frame0"])==i and int(s["wall_time_unix_ns"])==r["wall_time_unix_ns"],c+" clock")
            check(r["anchor_frame0"] is None or r["anchor_frame0"]<=i,"Future anchor")
            for p in r["tracks"]:
                x,y,right,bottom=p["box"]
                b=(x,y,right-x,bottom-y)
                tid=(r["epoch"],p["id"])
                streams["boxes"][-1].append((tid,b))
                if p["xy"] is not None:
                    check(p["pitch_id"] is not None,"Missing linked ID")
                    streams["position_raw"][-1].append((tid,b))
                    streams["position_link"][-1].append((p["pitch_id"],b))
            check(len(streams["boxes"][-1])==int(s["boxes"]) and len(streams["position_link"][-1])==int(s["positions"]),c+" count mismatch")
    check(len(latency)==n,c+" missing records")
    return streams,np.array(latency)

def pack(groups):
    mapping={};ids=[];coords=[]
    for frame in groups:
        a=np.array([mapping.setdefault(t,len(mapping)) for t,b in frame],dtype=int)
        check(len(set(a))==len(a),"Duplicate IDs in one frame")
        b=np.asarray([box for t,box in frame],float).reshape(-1,4)
        check(np.isfinite(b).all() and (b[:,2:]>0).all(),"Invalid box")
        ids.append(a);coords.append(b)
    return len(mapping),sum(map(len,ids)),ids,coords

def evaluate(gt,pred,metrics):
    from trackeval.datasets._base_dataset import _BaseDataset
    d={"num_timesteps":len(gt[2])}
    for name,(k,n,ids,b) in (("gt",gt),("tracker",pack(pred))):
        d["num_"+name+"_ids"]=k;d["num_"+name+"_dets"]=n;d[name+"_ids"]=ids
    d["similarity_scores"]=[_BaseDataset._calculate_box_ious(x,y,box_format="xywh") for x,y in zip(gt[3],b)]
    return [m.eval_sequence(d) for m in metrics]

def scores(result):
    h,i,c=result
    def pct(a):return round(100*float(np.mean(a)),4)
    return dict(HOTA=pct(h["HOTA"]),IDF1=pct(i["IDF1"]),DetA=pct(h["DetA"]),AssA=pct(h["AssA"]),
        switches=int(c["IDSW"]),precision=pct(c["CLR_Pr"]),recall=pct(c["CLR_Re"]),TP=int(c["CLR_TP"]),FP=int(c["CLR_FP"]),FN=int(c["CLR_FN"]))

def score():
    import trackeval
    from importlib.metadata import version
    check(version("sn-trackeval")=="0.4.0","Different TrackEval environment")
    opts={"PRINT_CONFIG":False,"THRESHOLD":.5}
    ms=[trackeval.metrics.HOTA(),trackeval.metrics.Identity(dict(opts)),trackeval.metrics.CLEAR(dict(opts))]
    cfg=read(out/"settings.json")
    prior=set(cfg["prior"])
    results={};per=[];latencies=[];oldlat=[]
    with zipfile.ZipFile(cfg["archive"]) as z:
        clips=inventory(z)
        check([d["clip"] for d in clips]==cfg["clips"],"Changed test split")
        games={d["clip"]:d["game"] for d in clips}
        def collect(mode,series,lag):
            last=None
            for limit in ((2000,) if mode=="position_raw" else budgets):
                keep=lag<=limit if limit!="all" else np.ones(len(lag),bool)
                # Nested masks, identical accepted frames imply identical scores.
                if last is None or not np.array_equal(last,keep):
                    result=evaluate(gt,[v if ok else [] for v,ok in zip(series,keep)],ms)
                    last=keep
                results.setdefault((mode,limit),{})[c]=result
                per.append(dict(clip=c,game=games[c],prior=int(c in prior),mode=mode,ms=limit,**scores(result)))
        for j,d in enumerate(clips,1):
            c=d["clip"]
            gt=pack(labels(z,d))
            streams,lag=boxes(c,d["n"])
            latencies.extend(lag)
            for mode,series in streams.items():collect(mode,series,lag)
            if c in prior and cfg["compare_D"]:
                baseline,t=boxes(c,d["n"],True)
                collect("D",baseline["D"],t)
                oldlat.extend(t)
            print("Scored",j,"/",len(clips),c,flush=True)
            save(out/"per_clip.csv",per)
    allclips=set(games)
    cohorts={"test":allclips}
    if prior:cohorts.update(prior=prior,remaining=allclips-prior)
    for game in sorted(set(games.values())):cohorts["game_"+str(game)]={c for c,g in games.items() if g==game}
    combined=[]
    for group,ids in cohorts.items():
        if not ids:continue
        for (mode,limit),seq in results.items():
            if mode=="D" and group!="prior":continue
            selected=sorted(ids)
            val=scores([m.combine_sequences({c:seq[c][k] for c in selected}) for k,m in enumerate(ms)])
            single=[scores(seq[c]) for c in selected]
            combined.append(dict(group=group,clips=len(ids),mode=mode,ms=limit,**val,
                mean_HOTA=round(float(np.mean([v["HOTA"] for v in single])),3),
                mean_IDF1=round(float(np.mean([v["IDF1"] for v in single])),3)))
    save(out/"combined.csv",combined)
    timing=table(out/"timing.csv")
    def total(k):return sum(int(r[k]) for r in timing)
    n=total("frames")
    check(n==len(latencies)==sum(d["n"] for d in clips),"Incomplete timing")
    t=np.array(latencies)
    lines=["=== FROZEN TRACKING SUMMARY ===",f"{len(clips)} test clips | games {dict(Counter(games.values()))} | previous D clips {sorted(prior)}",
        f"Frames {n} | p95/max {np.percentile(t,95):.2f}/{t.max():.2f} ms | late {int((t>2000).sum())} | skips {total('skips')}",
        f"Lowest input Hz {min(float(r['input_Hz']) for r in timing)} | 10+ position seconds {total('sec_10pos')}/{n//25} | with team and slot {total('sec_10full')}/{n//25}",
        "Reference players, goalkeepers and referees only. See excluded_references.csv for non-target counts.",
        "People including referees. Image IoU. Combined metrics plus equal-clip HOTA/IDF1. All GT retained.",
        "group,clips,mode,ms,HOTA,IDF1,DetA,AssA,switches,precision,recall,mean_HOTA,mean_IDF1"]
    for r in combined:
        if r["group"]=="test" or r["group"] in ("prior","remaining") and r["ms"]==2000:
            lines.append(",".join(str(r[k]) for k in r if k not in ("TP","FP","FN")))
    if oldlat:lines.append(f"D (saved box-only baseline, prior clips) p95 {np.percentile(oldlat,95):.2f} ms | late {sum(v>2000 for v in oldlat)}")
    lines+=["boxes uses raw IDs by reset epoch. position_raw and position_link use identical positioned boxes.",
            "Each clip is a separate sequence. This test measures image tracking, not pitch accuracy.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

def main():
    cfg=read(src/"settings.json")
    check((cfg["min_boxes"],cfg["threshold_ms"],cfg["interval"],cfg["fps"])==(4,120,10,25),"Unexpected GSR setup")
    for name,h in cfg["code"].items():
        if name=="run.py":continue
        check(Path(name).name==name and name.endswith(".py") and sha(src/name)==h,"Changed code "+name)
        shutil.copyfile(src/name,out/name)
    import cv2,core,tracker
    cv2.setNumThreads(2)
    check(shutil.disk_usage(out).free>4*1024**3,"Need space for outputs and one extracted clip")
    py=core.pilot/".venv/bin/python"
    check(py.is_file(),"Missing scoring and calibration environment")
    archive=next((p for p in (Path("resources/p1a_dec13/data/SN-Tracking-2023/test.zip"),Path("data/tracking/test.zip")) if p.is_file()),None)
    check(archive,"Missing SoccerNet Tracking test.zip")
    prior=prior_ids()
    compare=bool(prior) and all((old/(c+s)).is_file() for c in prior for s in [".jsonl",".timing.csv"])
    with zipfile.ZipFile(archive) as z:
        clips=inventory(z)
        names=[d["clip"] for d in clips]
        check(set(prior)<=set(names),"Earlier D manifest differs from archive")
        audit=Counter()
        for d in clips:labels(z,d,audit)
        excluded=[dict(clip=c,track_id=i,label=r,boxes=k) for (c,i,r),k in sorted(audit.items())]
        if excluded:save(out/"excluded_references.csv",excluded)
        counts=Counter()
        for (c,i,r),k in audit.items():counts[r]+=k
        print("Active reference boxes excluded by label",dict(counts),flush=True)
        settings=dict(archive=str(archive),clips=names,prior=prior,compare_D=compare,source=str(src),
            source_sha=sha(src/"settings.json"),code={p.name:sha(p) for p in out.glob("*.py")},
            gpu=tracker.torch.cuda.get_device_name(),torch=str(tracker.torch.__version__),cv=cv2.__version__,
            method="Loose4 opt120 interval10 motion12. 25 Hz scheduled to JSONL flush. Warmup, extraction and scoring excluded. No logo template. Person reference labels starting with player, goalkeeper or referee only. Ball, other and any additional non-target labels excluded and audited. No predicted boxes removed by reference label. IDF1/CLEAR IoU 0.5, HOTA standard thresholds, sn-trackeval 0.4.0. Clip IDs independent. Global combines counts per metric. Earlier D rescored on all frames where available.")
        path=out/"settings.json"
        if path.exists():check(read(path)==settings,"Changed settings")
        path.write_text(json.dumps(settings,indent=2))
        print("All test clips",len(names),"| video minutes",round(sum(d["n"] for d in clips)/1500,1),"| previous D clips",prior,"| baseline comparison",compare)
        if not prior:print("Earlier manifest unavailable. Treat all results as possibly overlapping earlier work.")
        print("Starting calibration worker |",settings["gpu"],flush=True)
        proc=subprocess.Popen([str(py),"-u",str(out/"anchor.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        timing=[]
        try:
            check(core.receive(proc)=="ready","Worker setup failed")
            for j,d in enumerate(clips,1):
                print(f"[{j}/{len(clips)}] {d['clip']}",flush=True)
                timing.append(run_one(d,z,proc))
                save(out/"timing.csv",timing)
                print("Checkpoint",j,"/",len(clips),"| late",timing[-1]["late_records"],flush=True)
            proc.stdin.write("null\n");proc.stdin.flush()
            check(proc.wait(timeout=60)==0,"Worker failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    print("Scoring saved streams",flush=True)
    subprocess.run([str(py),"-u",str(out/"run.py"),"score"],check=True)

if __name__=="__main__":
    if sys.argv[1:]==["score"]:score()
    else:main()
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
echo "Frozen tracking v2 | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 45 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

