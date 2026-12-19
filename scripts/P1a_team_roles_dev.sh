#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/team_roles_dev_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Development replay. Read-only source. No changes to timing or positions."""
import sys,json,csv,hashlib,zipfile
from pathlib import Path
from collections import Counter,defaultdict
import cv2,numpy as np
out=Path(__file__).resolve().parent
src=Path("results/live_motion_L9PTKuWX").resolve()
sys.path.insert(0,str(src))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(x,msg):
    if not x:raise RuntimeError(msg)
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def pct(x,y):return round(100*x/y,2) if y else "NA"
def med(a):return round(float(np.median(a)),3) if a else "NA"
def csvtext(p):return (out/p).read_text().strip()

def inspect_broadcast(cfg):
    ann=Path("resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json")
    require(sha(ann)==cfg["camera_labels"],"Camera labels changed")
    first=cfg["first"]
    tags,_=gate.labels(ann,first,cfg["frames"])
    r=rows(src/"broadcast.csv")
    require(len(tags)==len(r)==9000,"Wrong video length")
    bins=Counter()
    for i,(v,tag) in enumerate(zip(r,tags)):
        require(int(v["frame0"])==i+first,"Broadcast indexing mismatch")
        if tag=="live_center" and int(v["positions"]) and float(v["latency_ms"])<=2000:
            bins[int(float(v["output_s"]))]+=1
    misses=[];eligible=0
    for t in range(len(tags)//25):
        a=t*25
        if not all(g=="live_center" for g in tags[a:a+25]):continue
        eligible+=1
        if bins[t]>=10:continue
        why=Counter()
        for s in r[a:a+25]:
            k=("gate" if s["state"]!="live" else "skip" if int(s["skip"]) else
               "empty" if not int(s["raw_boxes"]) else "filtered" if not int(s["boxes"]) else
               "no_map" if not int(s["positions"]) else "late" if float(s["latency_ms"])>2000 else "ok")
            why[k]+=1
        ts=first//25+t
        misses.append(dict(video=f"{ts//60:02d}:{ts%60:02d}",emitted=bins[t],**{k:why[k] for k in ("ok","gate","skip","empty","filtered","no_map","late")}))
    previous=next(v for v in rows(src/"timing.csv") if v["run"]=="broadcast")
    require(eligible==int(previous["eligible_sec"]) and eligible-len(misses)==int(previous["sec_10pos"]),"Timing did not reproduce")
    if misses:core.save(out/"misses.csv",misses)
    return len(misses)

def image_reader(z,c,key,label):
    if c=="SNGS-060":
        p=Path(key)
        require(sha(p)==sha(label),"Pilot source changed")
        files=sorted([f for f in p.parent.rglob("*.jpg") if f.stem.isdigit()],key=lambda f:int(f.stem))
        require([int(p.stem) for p in files]==list(range(1,751)),"Unexpected image names")
        return lambda i:cv2.imread(str(files[i]))
    require(hashlib.sha256(z.read(key)).hexdigest()==sha(label),"Archive changed")
    folder=Path(key).parent/"img1"
    return lambda i:cv2.imdecode(np.frombuffer(z.read(str(folder/f"{i+1:06d}.jpg")),np.uint8),cv2.IMREAD_COLOR)

def shapes():
    # Fixed alternatives for sensitivity analysis. No claim about actual formations.
    return {"442":(roles.NAMES,roles.SHAPE.copy()),
        "433":(("LB","LCB","RCB","RB","LCM","CM","RCM","LW","CF","RW"),
        np.array([[-16,-22],[-16,-7],[-16,7],[-16,22],[0,-16],[0,0],[0,16],[14,-20],[14,0],[14,20]],float)),
        "352":(("LCB","CB","RCB","LWB","LCM","CM","RCM","RWB","LF","RF"),
        np.array([[-16,-15],[-16,0],[-16,15],[0,-24],[0,-12],[0,0],[0,12],[0,24],[14,-7],[14,7]],float))}
TM=["color","history","linked"]
RM=["spatial442","stable442","linked442","linked433","linked352"]

def runclip(z,c,key):
    label=src/(c+"_labels.json")
    img=image_reader(z,c,key,label)
    gt=read(label)
    ims=sorted(gt["images"],key=lambda x:int(Path(x["file_name"]).stem))
    refs=defaultdict(list)
    for a in gt["annotations"]:
        attr=a.get("attributes") or {}
        b=a.get("bbox_image")
        if a.get("supercategory")!="object" or not b or attr.get("role")=="ball":continue
        x,y=b["x"],b["y"]
        xy=a.get("bbox_pitch") or {}
        refs[str(a["image_id"])].append(dict(id=a["track_id"],box=[x,y,x+b["w"],y+b["h"]],
            team=attr.get("team"),role=attr.get("role"),xy=[xy.get("x_bottom_middle"),xy.get("y_bottom_middle")]))
    rr=[json.loads(s) for s in (src/(c+".jsonl")).read_text().splitlines()]
    tt=rows(src/(c+".csv"))
    require(len(rr)==len(tt)==len(ims)==750,"Missing inputs")
    n=Counter();tc={k:Counter() for k in TM};rc={k:Counter() for k in RM}
    dist={k:[] for k in RM};err=[];prev={};prior_slot={};epoch=None
    for i,(im,r,s) in enumerate(zip(ims,rr,tt)):
        if (i+1)%250==0:print(c,i+1,"/ 750",flush=True)
        require(i==r["frame0"]==int(s["frame0"]) and float(s["latency_ms"])<=2000,"Alignment or latency differs")
        if epoch!=r["epoch"]:
            epoch=r["epoch"]
            teams=team.Teams()
            slots={k:roles.Slots() for k in RM[1:]}
            memory={}
            prev={};prior_slot={}
        tracks=r["tracks"]
        image=img(i) if any(p["cls"]==2 for p in tracks) else None
        if any(p["cls"]==2 for p in tracks):require(image is not None,"Image decode failed")
        computed=teams.step(i,image,tracks)
        pts=[];labels=[]
        for p in computed:
            if p["xy"] is None:continue
            require(p["pitch_id"] is not None,"Missing linked ID")
            n["replay_diff"]+=int(p["team_history"]!=p["team"])
            linked=p["team_history"]
            # Use the original shirt evidence and decay, changing only the memory key.
            if p["cls"]==2 and teams.centers is not None:
                j,val=memory.get(p["pitch_id"],(-1000,0.))
                val=0. if i-j>12 else val*.80**(i-j)
                if p["margin"] is not None:
                    val+=p["margin"]
                    memory[p["pitch_id"]]=(i,val)
                linked=team.side(int(val>0)) if abs(val)>.05 else None
            pts.append(dict(p,team_history=p["team"]))
            labels.append(dict(color=p["team_color"],history=p["team"],linked=linked))
        # Hold team labels fixed to the saved output for all slot comparisons.
        linked_pts=[dict(p,id=p["pitch_id"]) for p in pts]
        result={}
        for k,model in slots.items():
            roles.NAMES,roles.SHAPE=templates[k[-3:]]
            result[k]=model.step(i,linked_pts if k.startswith("linked") else pts)
        for j,p in enumerate(pts):
            require(result["stable442"][j]["stable"]==p["role_slot"],"Saved slots did not reproduce")
        if not all(im.get(f) for f in ("has_labeled_person","has_labeled_camera","has_labeled_pitch")):continue
        gs=refs[str(im["image_id"])]
        def valid(g):return g["team"] in ("left","right") and g["role"] in ("player","goalkeeper")
        n["ref"]+=sum(valid(g) for g in gs)
        n["outfield"]+=sum(valid(g) and g["role"]=="player" for g in gs)
        if not gs or not pts:continue
        sim=core.ious(gs,pts)
        for a,b in zip(*core.match(sim,sim>=.5)):
            g,p=gs[a],pts[b]
            if not valid(g):continue
            n["matched"]+=1
            if None not in g["xy"] and np.isfinite(g["xy"]).all():
                err.append(float(np.linalg.norm(np.array(g["xy"])-p["xy"])))
            gid=g["id"]
            for k in TM:
                side=labels[b][k]
                if side is None:continue
                v=tc[k];v["assigned"]+=1;v["correct"]+=int(side==g["team"])
                if g["role"]=="player":
                    v["out_assigned"]+=1;v["out_correct"]+=int(side==g["team"])
                j,old=prev.get((gid,k),(-2,None))
                if i==j+1:
                    v["links"]+=1;v["changes"]+=int(side!=old)
                prev[gid,k]=(i,side)
            if g["role"]!="player" or p["cls"]!=2 or p["team"]!=g["team"]:continue
            n["team_class_ok"]+=1
            names={}
            for k in RM:
                obj=result["stable442" if k=="spatial442" else k][b]
                f="spatial" if k=="spatial442" else "stable"
                names[k]=obj[f]
                if obj[f] is not None:
                    rc[k]["assigned"]+=1
                    dist[k].append(obj[f+"_m"])
            if all(v is not None for v in names.values()):
                j,old=prior_slot.get(gid,(-2,None))
                if i==j+1:
                    n["common"]+=1
                    for k in RM:rc[k]["changes"]+=int(names[k]!=old[k])
                prior_slot[gid]=(i,names)
    return dict(clip=c,counts=dict(n),team={k:dict(v) for k,v in tc.items()},slots={k:dict(v) for k,v in rc.items()},dist=dist,err=err)

def report(allruns,miss):
    teamdata=[];slotdata=[];diag=[]
    for group in [[r] for r in allruns]+[allruns]:
        c=group[0]["clip"] if len(group)==1 else "pooled"
        n=sum((Counter(r["counts"]) for r in group),Counter())
        errors=[v for r in group for v in r["err"]]
        diag.append(dict(clip=c,team_refs=n["ref"],matched=n["matched"],match_pct=pct(n["matched"],n["ref"]),
            median_m=med(errors),within2m_pct=pct(sum(v<=2 for v in errors),len(errors)),replay_team_diff=n["replay_diff"]))
        for k in TM:
            a=sum((Counter(r["team"][k]) for r in group),Counter())
            teamdata.append(dict(clip=c,method=k,assigned=a["assigned"],correct=a["correct"],
             accuracy_pct=pct(a["correct"],a["assigned"]),correct_all_ref_pct=pct(a["correct"],n["ref"]),
             outfield_acc_pct=pct(a["out_correct"],a["out_assigned"]),changes=a["changes"],links=a["links"],
             changes_per100=pct(a["changes"],a["links"])))
        for k in RM:
            a=sum((Counter(r["slots"][k]) for r in group),Counter())
            distances=[v for r in group for v in r["dist"][k]]
            slotdata.append(dict(clip=c,method=k,outfield_refs=n["outfield"],team_class_ok=n["team_class_ok"],
              assigned=a["assigned"],coverage_pct=pct(a["assigned"],n["outfield"]),links=n["common"],
              changes=a["changes"],changes_per100=pct(a["changes"],n["common"]),median_fit_m=med(distances)))
    core.save(out/"team.csv",teamdata)
    core.save(out/"roles.csv",slotdata)
    core.save(out/"diagnosis.csv",diag)
    def table(p,cond):
        lines=csvtext(p).splitlines()
        return "\n".join([lines[0]]+[s for s in lines[1:] if cond(s)])
    lines=["=== TEAM AND ROLE DEVELOPMENT SUMMARY ===","Matched positioned people | players and goalkeepers | IoU >= 0.50",
        csvtext("diagnosis.csv"),table("team.csv",lambda s:",history," in s or s.startswith("pooled,")),
        "Slots | common adjacent reference links | same saved teams",
        table("roles.csv",lambda s:s.startswith("pooled,")),
        "Live-center seconds below 10 position emissions | ok through late count inputs that second",
        csvtext("misses.csv") if miss else "None",
        "Pooled counts. Slot changes and fit are proxies. No new live timing.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
def main():
    global team,roles,core,gate,templates
    cfg=read(src/"settings.json")
    for f in ("team.py","roles.py","core.py","gate.py"):
        require(sha(src/f)==cfg["code"][f],"Source changed "+f)
    import team,roles,core,gate
    cv2.setNumThreads(2)
    templates=shapes()
    clips=cfg["clips"]
    require(sorted(c for c,g,k in clips)==["SNGS-023","SNGS-041","SNGS-060","SNGS-079"],"Unexpected clips")
    plan=dict(code=sha(Path(__file__)),source=str(src),settings=sha(src/"settings.json"),
     method="Role coverage = correctly teamed, slotted outfield matches / labelled outfield. Links require same reference, correct team, outfield class and all five assigned on adjacent eligible frames. No tactical correctness labels. Team changes within adjacent reference matches assigned by that method. No swaps from annotations.")
    if (out/"settings.json").exists():require(read(out/"settings.json")==plan,"Settings changed")
    (out/"settings.json").write_text(json.dumps(plan,indent=2))
    miss=inspect_broadcast(cfg)
    print("Reproduced",miss,"live-center seconds below 10. Checking four GSR clips.")
    results=[]
    with zipfile.ZipFile("resources/p1a_dec13/data/SN-GSR-2024/valid.zip") as z:
        for c,g,key in clips:
            cache=out/(c+".json")
            if not cache.exists():
                res=runclip(z,c,key)
                tmp=cache.with_suffix(".tmp")
                tmp.write_text(json.dumps(res,allow_nan=False))
                tmp.replace(cache)
            results.append(read(cache))
    report(results,miss)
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
echo "Team and role comparison | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 38 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

