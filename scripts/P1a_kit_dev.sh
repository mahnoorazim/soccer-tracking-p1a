#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/kit_dev_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Development. Four causal kit assignment variants on identical saved tracks."""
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


import time,importlib.util
old=Path("results/team_roles_dev_5OKuRmLy")
methods=["history","refit","kit","kit_refit"]
def build():
    # Adapt the saved classifier, preserving its sign convention, update and history.
    code=(src/"team.py").read_text()
    def swap(a,b):
        nonlocal code
        require(code.count(a)==1,"Unexpected source "+a)
        code=code.replace(a,b)
    swap("class Teams:",'''def kit(im,box):
    # Protect against shirt stripes, lights and background with Lab percentiles.
    # The additional region samples the shorts. Normalize the overall feature scale.
    x,y,r,b=box
    w,h=r-x,b-y
    if h<10 or w<4:return None
    def region(lo,hi):
        a=im[max(0,int(y+lo*h)):min(im.shape[0],int(y+hi*h)+1),
             max(0,int(x+.22*w)):min(im.shape[1],int(x+.78*w)+1)]
        if a.size<18:return None
        pix=a.reshape(-1,3)
        blue,green,red=pix.astype(np.int16).T
        keep=~((green>red+9)&(green>blue+6))
        if keep.sum()>=max(5,len(pix)//4):pix=pix[keep]
        lab=cv2.cvtColor(np.ascontiguousarray(pix[:,None,:]),cv2.COLOR_BGR2LAB)[:,0,:]
        order=np.sort(lab,axis=0)
        return order[(np.array([.2,.5,.8])*(len(order)-1)).astype(int)]*[.7,1.,1.]
    a=region(.18,.48)
    d=region(.49,.64)
    if a is None or d is None:return None
    return np.concatenate([a.ravel(),.75*d.ravel()])/np.sqrt(3*(1+.75**2))

class Teams:''')
    swap("def __init__(self):","""def __init__(self,use_kit=False,refit=False):
        self.feature=kit if use_kit else shirt
        self.refit=refit
        self.buffer={}
        self.start=None
        self.refit_frame=None""")
    swap("color=shirt(im,p['box'])","color=self.feature(im,p['box'])")
    swap("        updates=[[],[]]",'''        if self.refit and items:
            if self.start is None:self.start=i
            for p,feat in items:
                group=self.buffer.setdefault(p["id"],[])
                group.append((.5*(p["box"][0]+p["box"][2]),feat))
            if i-self.start>=24:
                # One observation per track with >=3 samples, using only evidence so far.
                # Apply a successful refit from this frame forward, never retroactively.
                pooled=[]
                for group in self.buffer.values():
                    if len(group)<3:continue
                    x0=float(np.median([v[0] for v in group]))
                    pooled.append((dict(box=[x0,0,x0,0]),np.median([v[1] for v in group],axis=0)))
                trial=Teams()
                trial.seed(i,pooled)
                if trial.centers is not None:
                    self.centers=trial.centers
                    self.memory.clear()
                    self.refit_frame=i
                self.refit=False
                self.buffer.clear()
        updates=[[],[]]''')
    path=out/"kit_team.py"
    path.write_text(code)
    spec=importlib.util.spec_from_file_location("kit_team",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Teams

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
    stats={k:Counter() for k in methods}
    cost={k:[] for k in methods}
    epoch=None;last={};seedlog=[]
    for i,(im,r,s) in enumerate(zip(ims,rr,tt)):
        if (i+1)%250==0:print(c,i+1,"/ 750",flush=True)
        require(i==r["frame0"]==int(s["frame0"]) and float(s["latency_ms"])<=2000,"Source timing changed")
        if r["epoch"]!=epoch:
            epoch=r["epoch"];last={}
            models={k:Teams(k.startswith("kit"),k.endswith("refit")) for k in methods}
            slots={k:roles.Slots() for k in methods}
        tr=r["tracks"]
        need=any(p["cls"]==2 for p in tr)
        frame=img(i) if need else None
        require(not need or frame is not None,"Read error "+str(i))
        output={}
        for k in methods[i%4:]+methods[:i%4]:
            m=models[k]
            t=time.perf_counter()
            pred=m.step(i,frame,tr)
            cost[k].append(1000*(time.perf_counter()-t))
            if m.init==i or m.refit_frame==i:
                seedlog.append(dict(method=k,epoch=epoch,frame0=i,refit=int(m.refit_frame==i),
                  separation=round(float(np.linalg.norm(m.centers[0]-m.centers[1])),2)))
            slotted=slots[k].step(i,pred)
            output[k]=[p for p in slotted if p["xy"] is not None]
        ps=output["history"]
        require(all(p["team_history"]==p["team"] and p["stable"]==p["role_slot"] for p in ps),"Cannot reproduce original teams or slots at "+str(i))
        if not all(im.get(a) for a in ("has_labeled_pitch","has_labeled_person","has_labeled_camera")):continue
        gs=refs[str(im["image_id"])]
        def valid(g):return g["role"] in ("player","goalkeeper") and g["team"] in ("left","right")
        for k in methods:
            v=stats[k]
            v["ref"]+=sum(valid(g) for g in gs)
            v["outfield"]+=sum(valid(g) and g["role"]=="player" for g in gs)
        if not gs or not ps:continue
        sim=core.ious(gs,ps)
        for a,b in zip(*core.match(sim,sim>=.5)):
            g=gs[a]
            if not valid(g):continue
            for k in methods:
                p=output[k][b]
                require(p["id"]==ps[b]["id"],"Match order changed")
                v=stats[k]
                v["matched"]+=1
                side=p["team_history"]
                if side is None:continue
                v["assigned"]+=1
                ok=side==g["team"]
                v["correct"]+=int(ok)
                if g["role"]=="player":
                    v[g["team"][0]+side[0]]+=1
                    v["slot"]+=int(ok and p["cls"]==2 and p["stable"] is not None)
                j,oldside=last.get((k,g["id"]),(-2,None))
                if j+1==i:
                    v["links"]+=1
                    v["changes"]+=int(oldside!=side)
                last[k,g["id"]]=(i,side)
    baseline=next(a for a in rows(old/"team.csv") if a["clip"]==c and a["method"]=="history")
    for f in ("assigned","correct","changes","links"):
        require(stats["history"][f]==int(baseline[f]),c+" baseline differs "+f)
    return dict(clip=c,counts={k:dict(v) for k,v in stats.items()},seed=seedlog,cost=cost)

def report(results):
    table=[];seeds=[]
    for obj in results:
        seeds.extend(dict(clip=obj["clip"],**row) for row in obj["seed"])
    for group in [[obj] for obj in results]+[results]:
        c=group[0]["clip"] if len(group)==1 else "pooled"
        for k in methods:
            a=sum((Counter(obj["counts"][k]) for obj in group),Counter())
            times=[t for obj in group for t in obj["cost"][k]]
            table.append(dict(clip=c,method=k,ref=a["ref"],matched=a["matched"],assigned=a["assigned"],correct=a["correct"],
                acc=pct(a["correct"],a["assigned"]),all_ref=pct(a["correct"],a["ref"]),
                left_acc=pct(a["ll"],a["ll"]+a["lr"]),right_acc=pct(a["rr"],a["rl"]+a["rr"]),
                ll=a["ll"],lr=a["lr"],rl=a["rl"],rr=a["rr"],
                changes=a["changes"],links=a["links"],changes100=pct(a["changes"],a["links"]),
                slots=pct(a["slot"],a["outfield"]),team_p95_ms=round(float(np.percentile(times,95)),3),
                refits=sum(r["refit"] for obj in group for r in obj["seed"] if r["method"]==k)))
    core.save(out/"metrics.csv",table)
    if seeds:core.save(out/"seeds.csv",seeds)
    fields="clip method acc all_ref left_acc right_acc changes100 slots team_p95_ms refits".split()
    lines=["=== KIT DEVELOPMENT SUMMARY ===","Fixed opt120 + motion12 tracks. 4-4-2 unchanged. First successful clustering vs one causal refit.",",".join(fields)]
    lines.extend(",".join(str(r[k]) for k in fields) for r in table)
    lines+=["SNGS-041 outfield | method,ll,lr,rl,rr"]
    lines.extend(",".join(str(r[k]) for k in ("method","ll","lr","rl","rr")) for r in table if r["clip"]=="SNGS-041")
    lines+=["acc is conditional on assignment. all_ref is correct team / all team references. Left and right include assigned outfield only.",
        "slots = correct team + class + assigned slot / all outfield. No tactical accuracy or new live timing.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
def main():
    global core,roles,Teams
    cfg=read(src/"settings.json")
    for f in ("team.py","core.py","roles.py"):require(sha(src/f)==cfg["code"][f],"Source mismatch "+f)
    import core,roles
    cv2.setNumThreads(2)
    Teams=build()
    clips=cfg["clips"]
    require(sorted(c for c,g,k in clips)==["SNGS-023","SNGS-041","SNGS-060","SNGS-079"],"Unexpected clips")
    settings=dict(script=sha(Path(__file__)),source=str(src),live_settings=sha(src/"settings.json"),team_code=sha(out/"kit_team.py"),
             selection="Compare correct labels/all references first. Check per-clip changes, assignment coverage, team switches, stability and runtime before adopting. No reference-based label swapping.")
    if (out/"settings.json").exists():require(read(out/"settings.json")==settings,"Settings changed")
    (out/"settings.json").write_text(json.dumps(settings,indent=2))
    results=[]
    with zipfile.ZipFile("resources/p1a_dec13/data/SN-GSR-2024/valid.zip") as z:
        for c,g,key in clips:
            p=out/(c+".json")
            if not p.exists():
                print("Checking",c,flush=True)
                tmp=p.with_suffix(".tmp")
                tmp.write_text(json.dumps(runclip(z,c,key),allow_nan=False))
                tmp.replace(p)
            results.append(read(p))
    report(results)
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
echo "Kit comparison | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 34 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

