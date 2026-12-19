#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/dev_tradeoff_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1-a development, no test archive. Four conditions, two passes, same clips."""
from pathlib import Path
import csv,hashlib,json,sys,subprocess,tempfile,shutil,gc,zipfile
from collections import Counter
import cv2,numpy as np
out=Path(__file__).resolve().parent
source=Path("results/integrated_bavJ36QX")
archive=Path("resources/p1a_dec13/data/SN-GSR-2024/valid.zip")
reserved={"SNGS-021","SNGS-039","SNGS-078","SNGS-022","SNGS-040"}
modes=["base40","opt40","opt120","base120"]
limits=[100,250,500,1000,2000]
def require(x,msg):
    if not x:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def eligible(im):return all(im.get(k) for k in ("has_labeled_pitch","has_labeled_camera","has_labeled_person"))
def prepare():
    old=read(source/"settings.json")
    for name,h in old["code"].items():
        require(Path(name).name==name and name.endswith(".py") and sha(source/name)==h,"Integrated source changed "+name)
        if name!="run.py":shutil.copyfile(source/name,out/name)
    src=(source/"run.py").read_text()
    def swap(old,new):
        nonlocal src
        require(src.count(old)==1,"Unexpected integration source "+old)
        src=src.replace(old,new)
    swap("tmp,interval=10):","tmp,interval=10,opt=False,threshold=40):")
    swap("im=reader(i)","t=pc()\n        im=reader(i)")
    # Exactly one pending read. The gate has its own ordered state and no tracker inputs.
    # In opt the reader computes the current gate as soon as the frame is available.
    swap("        return im\n    scale=",'''        decoded=pc()
        packet=state.step(im,i) if opt else None
        return im,decoded,(decoded-t)*1000,packet,(pc()-decoded)*1000
    scale=''')
    swap("img=pending.result()\n            ready=pc()",'''wait_start=pc()
            img,decoded,decode_ms,packet,gate_ms=pending.result()
            ready=max(decoded,wait_start) if opt else pc()''')
    swap("view,cut,reset,score,_,hit=state.step(img,i)",'''if packet is None:
                t=pc()
                packet=state.step(img,i)
                gate_ms=(pc()-t)*1000
            view,cut,reset,score,green,hit=packet''')
    swap("ready-due>=.040","ready-due>=threshold/1000")
    swap("            boxes=infer(img,reset) if detect else []\n            keep=bool(detect and gate.measurements(img,boxes)[2])",'''            t=pc()
            boxes=infer(img,reset) if detect else []
            detector_ms=(pc()-t)*1000
            t=pc()
            if opt:
                keep=bool(detect and len(boxes)>=6 and green>=.30 and np.median([(b[4]-b[2])/img.shape[0] for b in boxes])<=.25)
            else:
                keep=bool(detect and gate.measurements(img,boxes)[2])
            filter_ms=(pc()-t)*1000
            motion_ms=0.''')
    swap("prev,T,_=flow.result()","prev,T,motion_ms=flow.result()")
    swap("rows.append(dict(frame0=first+i,state=view","""rows.append(dict(frame0=first+i,ready_ms=(ready-due)*1000,decode_ms=decode_ms,gate_ms=gate_ms,
                detector_ms=detector_ms,filter_ms=filter_ms,motion_ms=motion_ms,raw_boxes=len(boxes),state=view""")
    (out/"engine.py").write_text(src)
    return old

def select(z,old):
    labels=Path("data/gsr/pilot/SNGS-060/Labels-GameState.json")
    if not labels.exists():
        labels=next(p for p in Path("data").rglob("SNGS-060/Labels-GameState.json") if sha(p)==old["gsr_labels"])
    require(sha(labels)==old["gsr_labels"],"Pilot changed")
    pilot=read(labels)
    items=[("SNGS-060",str(pilot["info"].get("game_id")),str(labels))]
    seen=set()
    for key in sorted(z.namelist()):
        if not key.endswith("/Labels-GameState.json"):continue
        c=Path(key).parent.name
        if not c.startswith("SNGS-") or c in reserved or c=="SNGS-060":continue
        d=json.loads(z.read(key))
        game=str(d["info"].get("game_id"))
        if game in seen or game not in ("2","3","5"):continue
        ims=d["images"]
        if len(ims)!=750 or int(d["info"]["frame_rate"])!=25 or not any(map(eligible,ims)):continue
        if not all(str(Path(key).parent/"img1"/f"{j:06d}.jpg") in members for j in range(1,751)):continue
        items.append((c,game,key))
        seen.add(game)
        if len(seen)==3:break
    require(len(items)==4,"Expected validation games 2, 3 and 5")
    return items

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

def score(name,mode,rep,c,game,rows,take,gt):
    predictions=[]
    with (out/(name+".jsonl")).open() as f:
        for i,line in enumerate(f):
            r=json.loads(line)
            require(i==r["frame0"]==int(rows[i]["frame0"]) and int(rows[i]["wall_time_unix_ns"])==r["wall_time_unix_ns"],"Record order")
            predictions.append([p for p in r["tracks"] if p["xy"] is not None])
    require(len(predictions)==len(rows)==750,name+" incomplete")
    stats,group=engine.stats(name,rows,["live_center"]*750)
    a=dict(clip=c,game=game,rep=rep,mode=mode,eligible=len(take),**stats)
    a.update({k:group[0][k] for k in ("pos_by2s","full_by2s")})
    a["filter_reject"]=sum(int(s["detect"]) and int(s["raw_boxes"])>0 and not int(s["boxes"]) for s in rows)
    for k in ("decode_ms","gate_ms","detector_ms","filter_ms","motion_ms","ready_ms"):
        v=[float(s[k]) for s in rows if int(s["detect"])]
        a[k]=round(float(np.median(v)),3) if v else "NA"
    lag=[float(s["latency_ms"]) for s in rows]
    # Do not discard late or blank ground-truth frames at any deadline.
    for ms in limits:
        pr=[predictions[i] if lag[i]<=ms else [] for i in take]
        q=core.quality(gt,pr)
        for k in ("F1_2m","IDF1_2m"):a[k+"_"+str(ms)]=q[k]
        if ms==2000:
            a.update(q)
            a["within2s_ref_recall"]=round(100*q["matched"]/q["ref"],2) if q["ref"] else "NA"
    return a

def report(results,baseline):
    lines=["=== DEVELOPMENT TRADE-OFF SUMMARY ===",*baseline,
           "4 development clips x 2 passes. Equal run means. All seconds included for timing.",
           "mode,F1_2m,IDF1_2m,ref_recall,skips,position_frames,10pos_s,10slot_s,total_s,mean_record_p95_ms,max_ms,late"]
    details=[]
    for mode in modes:
        v=[a for a in results if a["mode"]==mode]
        def total(k):return sum(r[k] for r in v)
        def mean(k):
            if any(r[k]=="NA" for r in v):return "NA"
            return round(float(np.mean([r[k] for r in v])),2)
        lines.append(",".join(map(str,[mode,mean("F1_2m"),mean("IDF1_2m"),mean("within2s_ref_recall"),
          total("skips"),total("pos_by2s"),total("sec_10pos"),total("sec_10full"),30*len(v),
          mean("record_p95_ms"),max(r["max_ms"] for r in v),total("late_records")])))
        details.append(mode+" | "+" | ".join(str(mean("F1_2m_"+str(b)))+"/"+str(mean("IDF1_2m_"+str(b))) for b in limits))
    lines+=["Timely local F1/IDF1 at 2 m | 100 | 250 | 500 | 1000 | 2000 ms",*details,
            "Mean 2s IDF1 by clip | "+" | ".join(modes)]
    for c in sorted(set(a["clip"] for a in results)):
        vals=[]
        for m in modes:
            v=[a["IDF1_2m"] for a in results if a["clip"]==c and a["mode"]==m]
            vals.append("NA" if "NA" in v else str(round(float(np.mean(v)),2)))
        lines.append(c+" | "+" | ".join(vals))
    lines+=["Counts per mode out of 6000 inputs. Slots measure availability only. No test data used.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

def main():
    global members,engine,core
    old=prepare()
    import core,engine,tracker,gate
    cv2.setNumThreads(2)
    baseline=[]
    prior=[]
    for name,n in [("gsr",750),("broadcast",9000)]:
        with (source/(name+".csv")).open() as f:rows=list(csv.DictReader(f))
        require(len(rows)==n,"Missing original records")
        tags=["pilot"]*750 if name=="gsr" else gate.labels(Path("resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json"),19500,n)[0]
        for g,cnt in losses(rows,tags).items():
            d={k:cnt[k] for k in ("blocked","skipped","no_boxes","no_xy","late","timely")}
            prior.append(dict(group=g,**d))
            if g in ("live_center","pilot"):baseline.append("Original "+g+" "+str(d))
    core.save(out/"original_losses.csv",prior)
    print(*baseline,sep="\n")
    with zipfile.ZipFile(archive) as z:
        members=set(z.namelist())
        items=select(z,old)
        plan=dict(clips=items,source=old["code"],modes=modes,deadlines=limits,engine=sha(out/"engine.py"),run=sha(out/"run.py"),
            gpu=tracker.torch.cuda.get_device_name(),opencv=cv2.__version__,torch=str(tracker.torch.__version__),
            protocol="Opt moves ordered gate into scheduled reader and reuses green. Threshold in ms before gate. No consecutive skips. Phase timing overlaps. Per-clip warmup and scoring excluded. Fixed first eligible additional validation clip per game excluding prior five. Camera/person/pitch labels for scoring only.")
        if (out/"settings.json").exists():require(read(out/"settings.json")==json.loads(json.dumps(plan)),"Settings changed")
        (out/"settings.json").write_text(json.dumps(plan,indent=2))
        print("Development only",[(c,g) for c,g,_ in items],"| 32 runs |",plan["gpu"])
        proc=subprocess.Popen([str(core.pilot/".venv/bin/python"),"-u",str(out/"anchor.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        results=[]
        try:
            require(core.receive(proc)=="ready","Worker setup failed")
            for rep in (1,2):
                for j,(c,g,key) in enumerate(items):
                    order=modes[j:]+modes[:j]
                    if rep==2:order=order[::-1]
                    with tempfile.TemporaryDirectory(dir=out) as d:
                        files,take,gt=data(z,c,key,Path(d))
                        for m in order:
                            name=f"{c}_{m}_r{rep}"
                            print(f"[{len(results)+1}/32] {name}",flush=True)
                            p=out/(name+".csv")
                            if p.exists():
                                with p.open() as f:good=len(list(csv.DictReader(f)))==750
                                if not good:p.replace(p.with_suffix(".partial"))
                            cv2.setRNGSeed(0)
                            rows=engine.stream(name,750,0,lambda i:cv2.imread(str(files[i])),None,proc,(1080,1920,3),Path(d)/"image.npy",opt=m.startswith("opt"),threshold=120 if m.endswith("120") else 40)
                            results.append(score(name,m,rep,c,g,rows,take,gt))
                            core.save(out/"per_run.csv",results)
                            gc.collect()
                            tracker.torch.cuda.empty_cache()
            proc.stdin.write("null\n")
            proc.stdin.flush()
            require(proc.wait(timeout=60)==0,"Calibration worker failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
        report(results,baseline)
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
echo "Development comparison | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 23 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

