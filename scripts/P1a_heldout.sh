#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/heldout_gsr_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1-a. Freeze the integrated GSR branch. Separate comparison and test cohorts."""
import sys,json,hashlib,shutil,subprocess,zipfile,tempfile,gc,csv
from pathlib import Path
from collections import Counter
out=Path(__file__).resolve().parent
prior=Path("results/integrated_bavJ36QX")
paired=Path("results/p1a_gsr5_8kfyvshr")
data=Path("resources/p1a_dec13/data/SN-GSR-2024")
valid=["SNGS-021","SNGS-039","SNGS-078","SNGS-022","SNGS-040"]
def require(x,msg):
    if not x:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def save(p,obj):
    t=p.with_suffix(".tmp")
    t.write_text(json.dumps(obj,allow_nan=False)+"\n")
    t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rescore(tag,clips,flags,split):
    import trackeval
    cfg=trackeval.datasets.SoccerNetGS.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(out/"labels"),TRACKERS_FOLDER=str(out/"pred"),OUTPUT_FOLDER=str(out/"scores"/split/tag),
        TRACKER_SUB_FOLDER="",TRACKERS_TO_EVAL=["ours"],SPLIT_TO_EVAL=split,SEQ_INFO={c:750 for c in clips},
        PRINT_CONFIG=False,DO_PREPROC=False,EVAL_SPACE="pitch",EVAL_DIST_TOL=5,IGNORE_BALL=True,
        USE_ROLES=flags[0],USE_TEAMS=flags[1],USE_JERSEY_NUMBERS=flags[2])
    ds=trackeval.datasets.SoccerNetGS(cfg)
    evcfg=trackeval.Evaluator.get_default_eval_config()
    evcfg.update(USE_PARALLEL=False,BREAK_ON_ERROR=True,PRINT_CONFIG=False,TIME_PROGRESS=False,PRINT_RESULTS=False,
                 OUTPUT_SUMMARY=True,OUTPUT_DETAILED=True,PLOT_CURVES=False)
    ev=trackeval.Evaluator(evcfg)
    res,_=ev.evaluate([ds],[trackeval.metrics.HOTA({"PRINT_CONFIG":False})],show_progressbar=False)
    scores=res[ds.get_name()]["ours"]
    fields=scores["SUMMARIES"]["cls_comb_det_av"]["HOTA"]
    value=float(fields["HOTA"])
    require(0<=value<=100,"Invalid score for "+tag)
    return dict(value=value,DetA=float(fields["DetA"]),AssA=float(fields["AssA"]),flags=flags,
                clips={c:round(float(scores[c]["person"]["HOTA"]["HOTA"].mean()*100),5) for c in clips})

def score(split):
    from importlib.metadata import version
    require(version("sn-trackeval")=="0.4.0","Different sn-trackeval version")
    clips=read(out/"settings.json")["clips"][split]
    for tag,flags in [("pitch_only",[False]*3),("pitch_role",[True,False,False]),
                      ("pitch_role_team",[True,True,False]),("full",[True]*3)]:
        path=out/(split+"_"+tag+".json")
        if not path.exists():
            print("Evaluating",split,tag,len(clips),"clips")
            save(path,rescore(tag,clips,flags,split))
        print(split,tag,read(path)["value"])

def evaluate(split,c,files,label,rows):
    import core,integrated as I
    gt=core.references(label,files)
    raw=read(label)
    ims=sorted(raw["images"],key=lambda im:int(Path(im["file_name"]).stem))
    records=[json.loads(x) for x in (out/(c+".jsonl")).read_text().splitlines()]
    require(len(records)==len(rows)==len(ims)==750,c+" incomplete")
    refs=[];pred=[];timely=[];export=[];counts=Counter()
    attrs={str(im["image_id"]):[] for im in ims}
    for a in raw["annotations"]:
        b=a.get("bbox_image")
        v=a.get("attributes") or {}
        if a.get("supercategory")!="object" or v.get("role")=="ball" or not b:continue
        x,y=b["x"],b["y"]
        attrs[str(a["image_id"])].append(dict(box=[x,y,x+b["w"],y+b["h"]],team=v.get("team"),role=v.get("role")))
    def valid_team(g):return g["role"] in ("player","goalkeeper") and g["team"] in ("left","right")
    for i,(im,r,s) in enumerate(zip(ims,records,rows)):
        require(r["frame0"]==int(s["frame0"])==i and r["wall_time_unix_ns"]==int(s["wall_time_unix_ns"]),c+" clock")
        ps=[p for p in r["tracks"] if p["xy"] is not None]
        ok=float(s["latency_ms"])<=2000
        require(len(ps)==int(s["positions"]),c+" position mismatch")
        for p in ps:
            role,cat={1:("goalkeeper",2),2:("player",1),3:("referee",3)}[int(p["cls"])]
            # Distance evaluation uses only the bottom centre. No width is estimated.
            xy={axis+"_bottom_"+side:v for axis,v in zip("xy",p["xy"]) for side in ("left","middle","right")}
            export.append(dict(image_id=im["image_id"],track_id=p["id"],supercategory="object",category_id=cat,
                bbox_pitch=xy,attributes=dict(role=role,team=p["team"] if cat!=3 else None,jersey=None)))
        if not all(im.get(k) for k in ("has_labeled_person","has_labeled_camera","has_labeled_pitch")):continue
        refs.append(gt[i]);pred.append(ps);timely.append(ps if ok else [])
        gs=attrs[str(im["image_id"])]
        counts["team_ref"]+=sum(map(valid_team,gs))
        if not (gs and ps and ok):continue
        sim=core.ious(gs,ps)
        for a,b in zip(*core.match(sim,sim>=.5)):
            g,p=gs[a],ps[b]
            if not valid_team(g) or p["team"] is None:continue
            counts["assigned"]+=1
            if g["team"]==p["team"]:
                counts["correct"]+=1
                counts["slotted"]+=int(p["role_slot"] is not None)
    path=out/"pred"/("SoccerNetGS-"+split)/"ours"
    path.mkdir(parents=True,exist_ok=True)
    save(path/(c+".json"),dict(predictions=export))
    # Every second in a GSR clip is included. No camera labels are inferred here.
    st,g=I.stats(c,rows,["live_center"]*750)
    rec=dict(split=split,game_id=str(raw["info"]["game_id"]),eligible=len(refs),**st)
    for k in ("pos_frames","pos_by2s","full_by2s"):rec[k]=g[0][k]
    for k in ("team_ref","assigned","correct","slotted"):rec[k]=counts[k]
    for tag,pr in [("all",pred),("by2s",timely)]:
        rec.update({tag+"_"+k:v for k,v in core.quality(refs,pr).items()})
    return rec

def infer(split,clips,proc,z,labels):
    import core,tracker,integrated as I,cv2,numpy as np
    allrows=[];results=[]
    for j,c in enumerate(clips,1):
        print(f"[{j}/{len(clips)}] {split} {c}",flush=True)
        cv2.setRNGSeed(0)  # reset clustering RNG per clip, also on resume
        key=labels[c]
        label=out/"labels"/split/c/"Labels-GameState.json"
        label.parent.mkdir(parents=True,exist_ok=True)
        label.write_bytes(z.read(key))
        if split=="valid":
            require(sha(label)==sha(paired/"labels"/"valid"/c/label.name),"TrackLab label mismatch "+c)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            files=[Path(tmp)/f"{i:06d}.jpg" for i in range(1,751)]
            timing=out/(c+".csv")
            if timing.exists():
                with timing.open() as f:complete=len(list(csv.DictReader(f)))==750
                if not complete:timing.replace(out/(c+".partial"))
            if not (timing.exists() and (out/(c+".jsonl")).exists()):
                for f in files:f.write_bytes(z.read(str(Path(key).parent/"img1"/f.name)))
            rows=I.stream(c,750,0,lambda i:cv2.imread(str(files[i])),None,proc,(1080,1920,3),Path(tmp)/"frame.npy",interval=10)
            results.append(evaluate(split,c,files,label,rows))
        allrows.extend(rows)
        core.save(out/(split+"_clips.csv"),results)
        gc.collect()
        tracker.torch.cuda.empty_cache()
    def total(k):return sum(r[k] for r in results)
    def mean(k):
        vals=[r[k] for r in results]
        return round(float(np.mean(vals)),2) if "NA" not in vals else "NA (see clip CSV)"
    def pct(x,y):return round(100*x/y,2) if y else "NA"
    lat=np.array([float(s["latency_ms"]) for s in allrows])
    pos=np.array([int(s["positions"])>0 for s in allrows])
    n=len(allrows)
    secs=n//25
    info=[f"{split} | {len(clips)} clips | games {dict(Counter(r['game_id'] for r in results))} | eligible {total('eligible')}/{n}",
          f"All inputs | timely position frames {total('pos_by2s')}/{n} | 10+ position updates {total('sec_10pos')}/{secs} s | 10+ with team and slot {total('sec_10full')}/{secs} s",
          f"Records p95/max ms {np.percentile(lat,95):.1f}/{lat.max():.1f} | late {total('late_records')} | late with positions {total('late_pos')} | detector skips {total('skips')}",
          f"Position p95 ms {round(float(np.percentile(lat[pos],95)),1) if pos.any() else 'NA'} | on-time position frames per input second {total('pos_by2s')/secs:.2f}",
          f"Mean clip F1/IDF1 at 2 m | all {mean('all_F1_2m')}/{mean('all_IDF1_2m')} | by 2 s {mean('by2s_F1_2m')}/{mean('by2s_IDF1_2m')}",
          f"Timely teams | correct {total('correct')} / assigned matches {total('assigned')} ({pct(total('correct'),total('assigned'))}%) / refs {total('team_ref')} ({pct(total('correct'),total('team_ref'))}%) | correct team with slot {total('slotted')}"]
    print("\n".join(info))
    return info

def main():
    src=read(prior/"settings.json")
    require(src["interval"]==10 and src["fps"]==25,"Unexpected GSR setup")
    for k,v in src["code"].items():
        require(Path(k).name==k and k.endswith(".py") and sha(prior/k)==v,"Source changed "+k)
        shutil.copyfile(prior/k,out/("integrated.py" if k=="run.py" else k))
    import core,cv2,tracker
    cv2.setNumThreads(2)
    require(shutil.disk_usage(out).free>5*1024**3,"Less than 5 GiB free")
    py=core.pilot/".venv/bin/python"
    require(py.is_file(),"Missing TrackLab environment")
    keys={}
    for split in ("valid","test"):
        with zipfile.ZipFile(data/(split+".zip")) as z:
            keys[split]={Path(k).parent.name:k for k in z.namelist() if k.endswith("/Labels-GameState.json") and Path(k).parent.name.startswith("SNGS-")}
    clips=dict(valid=valid,test=sorted(keys["test"]))
    require(set(valid)<=set(keys["valid"]) and len(clips["test"])==49 and not set(clips["test"]).intersection(valid+["SNGS-060"]),"Unexpected split")
    cfg=dict(source=str(prior),code=src["code"],runner=sha(Path(__file__)),clips=clips,
        opencv_seed_per_clip=0,gpu=tracker.torch.cuda.get_device_name(),torch=str(tracker.torch.__version__),cv=cv2.__version__,
        settings="GSR 25 Hz, interval 10, adaptive, no Chelsea logo. Timed per clip from scheduled arrival to record flush. All seconds included. Setup, extraction and scoring excluded. Local scores on person/camera/pitch labeled frames. Team via IoU >= 0.5. No jersey recognition. No tactical ground truth.")
    if (out/"settings.json").exists():require(cfg==read(out/"settings.json"),"Changed settings")
    save(out/"settings.json",cfg)
    print("Frozen GSR | 5 validation + 49 test clips |",cfg["gpu"])
    proc=subprocess.Popen([str(py),"-u",str(out/"anchor.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    lines={}
    try:
        require(core.receive(proc)=="ready","Worker setup failed")
        for split,names in clips.items():
            with zipfile.ZipFile(data/(split+".zip")) as z:lines[split]=infer(split,names,proc,z,keys[split])
        proc.stdin.write("null\n")
        proc.stdin.flush()
        require(proc.wait(timeout=60)==0,"Worker failed")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    summary=["=== GSR EVALUATION SUMMARY ==="]
    errors=[]
    for split in clips:
        summary.extend(lines[split])
        try:
            subprocess.run([str(py),"-u",str(out/"run.py"),split],check=True)
            vals=[read(out/(split+"_"+tag+".json"))["value"] for tag in ("pitch_only","pitch_role","pitch_role_team","full")]
            summary.append("All outputs | pitch, +role, +team, full GS-HOTA | "+" / ".join(map(str,vals)))
        except subprocess.CalledProcessError:
            errors.append(split)
            summary.append("TrackEval failed for "+split+". Keep records and check traceback.")
    summary+=["Full GS-HOTA uses null jerseys. Slots have no accuracy labels. No broadcast replay test here.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(summary)+"\n")
    print("\n".join(summary))
    require(not errors,"Incomplete TrackEval: "+str(errors))
if __name__=="__main__":
    if len(sys.argv)==2:score(sys.argv[1])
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
echo "GSR evaluation | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 20 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

