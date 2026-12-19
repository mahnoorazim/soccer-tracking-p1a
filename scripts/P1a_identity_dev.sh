#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/id_dev_XXXXXXXX)
cat > "$dest/link.py" <<'PY'
"""Online ID continuity on positioned people. Never changes locations or previous outputs."""
from math import hypot

class Link:
    def __init__(self,window,use_team):
        self.window=window
        self.use_team=use_team
        self.epoch=None
        self.serial=0
        self.owner={}
        self.last={}
        self.events=[]

    def step(self,i,epoch,tracks):
        if self.epoch!=epoch:
            self.owner.clear()
            self.last.clear()
            self.epoch=epoch
        # Reserve even unpositioned raw tracks on this frame, avoiding ID collisions.
        present={p["id"] for p in tracks}
        if len(present)!=len(tracks):raise ValueError("Duplicate ID")
        pts=[p for p in tracks if p["xy"] is not None]
        self.last={a:v for a,v in self.last.items() if i-v[0]<=self.window}
        left={};right={}
        for p in pts:
            raw=p["id"]
            if raw in self.owner:continue
            x,y=p["xy"]
            if abs(x)>55 or abs(y)>37:continue
            for a,(j,old,u,v,vx,vy,cls,team) in self.last.items():
                if old in present or p["cls"]!=cls:continue
                if self.use_team and cls in (1,2) and (team is None or p["team"]!=team):continue
                dt=(i-j)/25.
                err=hypot(x-u-vx*min(dt,.4),y-v-vy*min(dt,.4))
                if err>1.25+3*dt or hypot(x-u,y-v)>1.25+9*dt:continue
                left.setdefault(raw,[]).append((err,a))
                right.setdefault(a,[]).append((err,raw))
        def best(pairs):
            s=sorted(pairs)
            return s[0][1] if len(s)==1 or s[1][0]-s[0][0]>=.5 else None
        for raw,opts in left.items():
            a=best(opts)
            if a is None or best(right[a])!=raw:continue
            j,old=self.last[a][:2]
            self.events.append((j,old,i,raw))
            del self.owner[old]
            self.owner[raw]=a
        out=[]
        for p in pts:
            raw=p["id"]
            if raw not in self.owner:
                self.serial+=1
                self.owner[raw]=self.serial
            a=self.owner[raw]
            x,y=p["xy"]
            vx=vy=0.
            if a in self.last:
                j,old,u,v,dx,dy,_,_=self.last[a]
                dt=(i-j)/25.
                vx=.8*dx+.2*(x-u)/dt
                vy=.8*dy+.2*(y-v)/dt
                scale=max(1.,hypot(vx,vy)/8.)
                vx/=scale
                vy/=scale
            self.last[a]=(i,raw,x,y,vx,vy,p["cls"],p["team"])
            out.append(dict(p,id=a))
        if len(set(p["id"] for p in out))!=len(out):raise ValueError("Reused ID twice")
        return out
PY
cat > "$dest/run.py" <<'PY'
"""Development only. No detector run and no changes to saved predictions."""
import csv,json,sys,time,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from link import Link
out=Path(__file__).resolve().parent
src=Path("results/dev_tradeoff_0vU8ZQyO").resolve()
sys.path.insert(0,str(src))
import core
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(n,d):return round(100*n/d,2) if d else "NA"

def assess(clip,rep,method,take,gt,pr,simlinks,rawlabels,events):
    q=core.quality([gt[i] for i in take],[pr[i] for i in take])
    counts=Counter()
    previous={}
    # Diagnostic image matches with a valid pitch output. Gaps count only within
    # a continuous stretch of eligible annotations. The missing reason is unknown.
    last=-2
    for i in take:
        if i!=last+1:previous.clear()
        last=i
        for ref,b in simlinks[i]:
            track=pr[i][b]["id"]
            if ref in previous:
                j,old=previous[ref]
                key="adj" if i-j==1 else "short" if i-j<=12 else "long"
                counts[key+"_links"]+=1
                counts[key+"_changes"]+=int(old!=track)
            previous[ref]=(i,track)
    for j,old,i,new in events:
        a=rawlabels.get((j,old))
        b=rawlabels.get((i,new))
        k="unknown" if a is None or b is None else "same" if a==b else "different"
        counts[k]+=1
    keys=["adj_links","adj_changes","short_links","short_changes","long_links","long_changes","same","different","unknown"]
    return dict(clip=clip,rep=rep,method=method,joins=len(events),**q,**{k:counts[k] for k in keys})

def audit(clip,rep,original):
    name=clip+"_opt120_r"+str(rep)
    print("Checking",name,flush=True)
    label=src/(clip+"_labels.json")
    files=[Path(f"{i:06d}.jpg") for i in range(1,751)]
    gt=core.references(label,files)
    ims=sorted(json.loads(label.read_text())["images"],key=lambda im:int(Path(im["file_name"]).stem))
    take=[i for i,im in enumerate(ims) if all(im.get(k) for k in ("has_labeled_person","has_labeled_camera","has_labeled_pitch"))]
    rows=readcsv(src/(name+".csv"))
    records=[json.loads(x) for x in (src/(name+".jsonl")).read_text().splitlines()]
    check(len(rows)==len(records)==750 and len(take)==int(original["eligible"]),name+" lengths")
    raw=[]
    for i,(s,r) in enumerate(zip(rows,records)):
        check(i==r["frame0"]==int(s["frame0"]) and r["wall_time_unix_ns"]==int(s["wall_time_unix_ns"]),name+" clock")
        check(float(s["latency_ms"])<=2000,name+" contains late inputs")
        raw.append([p for p in r["tracks"] if p["xy"] is not None])
    simlinks={}
    rawlabels={}
    for i in take:
        g,p=gt[i],raw[i]
        simlinks[i]=[]
        if not g or not p:continue
        m=core.ious(g,p)
        for a,b in zip(*core.match(m,m>=.5)):
            simlinks[i].append((g[a]["id"],b))
            rawlabels[i,p[b]["id"]]=g[a]["id"]
    def score(method,pr,ev):
        return assess(clip,rep,method,take,gt,pr,simlinks,rawlabels,ev)
    base=score("opt120",raw,[])
    for k in ("F1_2m","IDF1_2m","matched","pred","ref"):
        check(abs(float(base[k])-float(original[k]))<.001,name+" mismatch "+k)
    result=[base]
    for tag,window,team in variants:
        linker=Link(window,team)
        adjusted=[];elapsed=[]
        for i,r in enumerate(records):
            t=time.perf_counter()
            v=linker.step(i,r["epoch"],r["tracks"])
            elapsed.append((time.perf_counter()-t)*1000)
            check(len(v)==len(raw[i]) and all(a["xy"]==b["xy"] and a["box"]==b["box"] for a,b in zip(v,raw[i])),name+" geometry")
            adjusted.append(v)
        current=score(tag,adjusted,linker.events)
        check(current["F1_2m"]==base["F1_2m"],"F1 changed")
        current["extra_p95_ms"]=round(float(np.percentile(elapsed,95)),4)
        result.append(current)
    base["extra_p95_ms"]=0.
    return result

variants=[("motion12",12,False),("team12",12,True),("team25",25,True)]
def main():
    rows=[r for r in readcsv(src/"per_run.csv") if r["mode"]=="opt120"]
    expected=[(c,r) for c in ("SNGS-023","SNGS-041","SNGS-060","SNGS-079") for r in (1,2)]
    check(sorted((r["clip"],int(r["rep"])) for r in rows)==expected,"Unexpected opt120 runs")
    meta=dict(source=str(src),variants=variants,link=sha(out/"link.py"),core=sha(src/"core.py"),scores=sha(src/"per_run.csv"))
    (out/"settings.json").write_text(json.dumps(meta,indent=2))
    results=[]
    for row in rows:
        results+=audit(row["clip"],int(row["rep"]),row)
        core.save(out/"per_run.csv",results)
    methods=["opt120"]+[v[0] for v in variants]
    lines=["=== IDENTITY DEVELOPMENT SUMMARY ===",
        "4 clips x 2 passes | matched image boxes IoU >= 0.5 | fixed opt120 positions",
        "method,F1_2m,IDF1_2m,adj_changes,short_changes,long_changes,joins,same,different,unknown,mean_extra_p95_ms"]
    def mean(v,k):return round(float(np.mean([r[k] for r in v])),4)
    def total(v,k):return sum(r[k] for r in v)
    for m in methods:
        v=[r for r in results if r["method"]==m]
        vals=[m,mean(v,"F1_2m"),mean(v,"IDF1_2m")]+[total(v,k) for k in ("adj_changes","short_changes","long_changes","joins","same","different","unknown")]+[mean(v,"extra_p95_ms")]
        lines.append(",".join(map(str,vals)))
    lines+=["Links for every method (adjacent, 2-12, 13+ frames apart): "+str([total(v,k) for k in ("adj_links","short_links","long_links")]),
            "IDF1 at 2 m | "+" | ".join(methods)]
    for c in sorted(set(r["clip"] for r in rows)):
        lines.append(c+" | "+" | ".join(str(mean([r for r in results if r["clip"]==c and r["method"]==m],"IDF1_2m")) for m in methods))
    lines+=["Join endpoints checked against image matches. Unknown if either unavailable.",
            "Local diagnostics only. Additional CPU time excludes inference and output. No live timing claim.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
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
echo "Identity comparison | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 23 $d/run.log"
echo "Restart interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

