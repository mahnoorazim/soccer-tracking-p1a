#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/p1a_audit_XXXXXXXX)
cat > "$dest/audit.py" <<'PY'
"""Independent, read-only analysis of the two saved development runs. No pipeline imports."""
import json,csv,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
base=Path("results/live_motion_L9PTKuWX")
trial=Path("results/team_roles_dev_5OKuRmLy")
out=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,v):
    with (out/p).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(v[0]))
        w.writeheader();w.writerows(v)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(cond,where):
    if not cond:raise ValueError(where)
def ratio(a,b):return round(100*a/b,2) if b else "NA"
checks=[]
def test(k,got,exp,tol=0):
    try:good=abs(float(got)-float(exp))<=tol
    except (ValueError,TypeError):good=str(got)==str(exp)
    checks.append(dict(check=k,actual=got,reported=exp,ok=int(good)))
def compare(label,vals,row):
    for k,v in vals.items():test(label+" "+k,v,row[k],.00001)
def find(rows,**keys):
    v=[r for r in rows if all(r[k]==str(value) for k,value in keys.items())]
    check(len(v)==1,"Missing or duplicate row "+str(keys))
    return v[0]
def weight(counts):
    if not counts:return 0
    a={};b={}
    for u,v in counts:a.setdefault(u,len(a));b.setdefault(v,len(b))
    mat=np.zeros((len(a),len(b)),dtype=int)
    for (u,v),n in counts.items():mat[a[u],b[v]]=n
    return int(mat[linear_sum_assignment(mat,maximize=True)].sum())
def image_pairs(g,p):
    if not g or not p:return []
    x=np.array([a["box"] for a in g])[:,None,:]
    y=np.array([a["box"] for a in p])[None,:,:]
    inter=np.maximum(0,np.minimum(x[...,2:],y[...,2:])-np.maximum(x[...,:2],y[...,:2])).prod(2)
    area=lambda b:(b[...,2:]-b[...,:2]).prod(2)
    m=inter/np.maximum(1e-10,area(x)+area(y)-inter)
    r,c=linear_sum_assignment(np.where(m>=.5,1+min(m.shape)+m,0),maximize=True)
    return [(g[i],p[j]) for i,j in zip(r,c) if m[i,j]>=.5]

def stream(name,n,start):
    rows=table(base/(name+".csv"))
    check(len(rows)==n,name+" timing length")
    data=[];walls=[];previous=-1
    with (base/(name+".jsonl")).open() as f:
        for i,line in enumerate(f):
            r=json.loads(line);s=rows[i]
            check(i+start==r["frame0"]==int(s["frame0"]),name+" frame order")
            check(r["wall_time_unix_ns"]==int(s["wall_time_unix_ns"]),name+" clock mismatch")
            walls.append(r["wall_time_unix_ns"])
            t=float(s["output_s"]);lag=float(s["latency_ms"])
            check(t>=previous and lag>=0 and abs(1000*(t-i/25)-lag)<.002,name+" inconsistent time")
            previous=t
            p=[a for a in r["tracks"] if a["xy"] is not None]
            check(all(np.isfinite(a["xy"]).all() for a in p),name+" nonfinite position")
            for k in ("id","pitch_id"):
                check(len({a[k] for a in p if a[k] is not None})==len(p),name+" duplicate or null "+k)
            full=sum(a["cls"] in (1,2) and a["team"] is not None and a["role_slot"] is not None for a in p)
            check((len(r["tracks"]),len(p),full)==tuple(int(s[k]) for k in ("boxes","positions","complete")),name+" record counts")
            data.append((lag,t,r["epoch"],p,full))
    check(len(data)==n,name+" record length")
    test(name+" wall clock backwards",int(np.sum(np.diff(walls)<0)),0)
    return data,rows
def timing(name,data,keep):
    n=len(data);sec=n//25;live=np.asarray(keep)
    eligible=live.reshape(sec,25).all(axis=1)
    lag=np.array([a[0] for a in data])
    def bins(k):
        return np.bincount([int(x[1]) for i,x in enumerate(data) if x[0]<=2000 and x[k] and live[i] and x[1]<sec],minlength=sec)
    pos,slots=bins(3),bins(4)
    info=dict(eligible_sec=int(eligible.sum()),sec_10pos=int((pos[eligible]>=10).sum()),sec_10full=int((slots[eligible]>=10).sum()),
        record_p95_ms=round(float(np.percentile(lag,95)),2),max_ms=round(float(max(lag)),2),late_records=int((lag>2000).sum()),
        input_Hz=round(n/max(sec,data[-1][1]),3))
    compare(name,info,find(table(base/"timing.csv"),run=name))
    return np.where(eligible&(pos<10))[0],pos

def clip(c):
    data,rows=stream(c,750,0)
    timing(c,data,[True]*750)
    ann=read(base/(c+"_labels.json"))
    ims=sorted(ann["images"],key=lambda im:int(Path(im["file_name"]).stem))
    check([int(Path(im["file_name"]).stem) for im in ims]==list(range(1,751)),c+" image order")
    gt=defaultdict(list)
    for a in ann["annotations"]:
        b=a.get("bbox_image");attr=a.get("attributes") or {}
        if a.get("supercategory")!="object" or attr.get("role")=="ball" or not b:continue
        x,y=b["x"],b["y"];q=a.get("bbox_pitch") or {}
        xy=[q.get("x_bottom_middle"),q.get("y_bottom_middle")]
        gt[str(a["image_id"])].append(dict(id=a["track_id"],role=attr.get("role"),team=attr.get("team"),
                xy=xy if None not in xy and np.isfinite(xy).all() else None,box=[x,y,x+b["w"],y+b["h"]]))
    counts=Counter();dists=[];last={};quality={}
    for deadline in (100,250,500,1000,2000):
        quality[deadline]=(Counter(),Counter(),Counter())
    for i,im in enumerate(ims):
        if not all(im.get(k) for k in ("has_labeled_person","has_labeled_camera","has_labeled_pitch")):continue
        lag,t,epoch,p,full=data[i]
        g=gt[str(im["image_id"])]
        refs=[v for v in g if v["xy"] is not None]
        check(len({v["id"] for v in refs if v["id"] is not None})==len(refs),c+" reference ID")
        edges=[]
        if refs and p:
            ok=cdist([v["xy"] for v in refs],[v["xy"] for v in p])<=2
            edges=[(refs[a]["id"],(epoch,p[b]["id"]),p[b]["pitch_id"]) for a,b in zip(*np.nonzero(ok))]
            tp=int((maximum_bipartite_matching(csr_matrix(ok),perm_type="column")>=0).sum())
        else:tp=0
        for ms,(n,raw,mot) in quality.items():
            n["eligible"]+=1;n["ref"]+=len(refs)
            if lag>ms:continue
            n["matched"]+=tp;n["pred"]+=len(p)
            for gid,a,b in edges:raw[gid,a]+=1;mot[gid,b]+=1
        def valid(v):return v["role"] in ("player","goalkeeper") and v["team"] in ("left","right")
        counts["team_refs"]+=sum(valid(v) for v in g)
        counts["outfield_refs"]+=sum(valid(v) and v["role"]=="player" for v in g)
        for v,a in image_pairs(g,p):
            if not valid(v):continue
            counts["matched"]+=1
            if v["xy"] is not None:dists.append(math.dist(v["xy"],a["xy"]))
            side=a["team"]
            if side is None:continue
            counts["assigned"]+=1
            correct=side==v["team"]
            counts["correct"]+=int(correct)
            if v["role"]=="player":
                counts[v["team"][0]+side[0]]+=1
                if a["cls"]==2 and correct:
                    counts["team_class_ok"]+=1
                    counts["slots"]+=int(a["role_slot"] is not None)
            j,old=last.get((epoch,v["id"]),(-2,None))
            if i==j+1:
                counts["links"]+=1;counts["changes"]+=int(side!=old)
            last[epoch,v["id"]]=(i,side)
    for ms,(n,a,b) in quality.items():
        den=n["ref"]+n["pred"]
        vals=dict(ref=n["ref"],pred=n["pred"],eligible=n["eligible"],matches=n["matched"],
            F1=ratio(2*n["matched"],den),raw_IDF1=ratio(2*weight(a),den),motion_IDF1=ratio(2*weight(b),den))
        compare(f"{c} {ms}ms",vals,find(table(base/"quality.csv"),clip=c,ms=ms))
    return counts,dists

def teams(c,n,d):
    diag=dict(team_refs=n["team_refs"],matched=n["matched"],match_pct=ratio(n["matched"],n["team_refs"]),
              median_m=round(float(np.median(d)),3) if d else "NA",within2m_pct=ratio(sum(x<=2 for x in d),len(d)))
    compare(c+" boxes",diag,find(table(trial/"diagnosis.csv"),clip=c))
    stats={k:n[k] for k in ["assigned","correct","links","changes"]}
    stats.update(accuracy_pct=ratio(n["correct"],n["assigned"]),correct_all_ref_pct=ratio(n["correct"],n["team_refs"]),
                 changes_per100=ratio(n["changes"],n["links"]),outfield_acc_pct=ratio(n["ll"]+n["rr"],sum(n[k] for k in ("ll","lr","rl","rr"))))
    compare(c+" history",stats,find(table(trial/"team.csv"),clip=c,method="history"))
    compare(c+" stable442",dict(outfield_refs=n["outfield_refs"],team_class_ok=n["team_class_ok"],assigned=n["slots"],coverage_pct=ratio(n["slots"],n["outfield_refs"])),find(table(trial/"roles.csv"),clip=c,method="stable442"))
    return dict(clip=c,**{k:n[k] for k in ("ll","lr","rl","rr")},team_acc=stats["accuracy_pct"],all_ref=stats["correct_all_ref_pct"])
def broadcast(cfg):
    start=cfg["first"]
    data,rows=stream("broadcast",9000,start)
    cam=Path("resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json")
    test("camera labels SHA",sha(cam),cfg["camera_labels"])
    labels=sorted((a for a in read(cam)["annotations"] if a["gameTime"].split(" - ")[0].strip()=="1"),key=lambda a:int(a["position"]))
    indices=np.searchsorted([int(a["position"]) for a in labels],40*np.arange(start,start+9000),side="right")
    def group(a):
        if a["replay"]=="replay":return "replay"
        if a["replay"]!="real-time":return "other"
        return {"Main camera center":"live_center","Close-up side staff":"staff","Close-up player or field referee":"live_closeup",
                "Main camera left":"live_side","Main camera right":"live_side"}.get(a["label"],"other")
    tags=[group(labels[i]) for i in indices]
    missed,bins=timing("broadcast",data,[x=="live_center" for x in tags])
    for g in set(tags):
        used=[i for i,v in enumerate(tags) if v==g]
        vals=dict(frames=len(used),pos_by2s=sum(bool(data[i][3]) and data[i][0]<=2000 for i in used),
                  full_by2s=sum(data[i][4]>0 and data[i][0]<=2000 for i in used),box_frames=sum(int(rows[i]["boxes"])>0 for i in used))
        compare(g,vals,find(table(base/"broadcast_groups.csv"),group=g))
    gaps=table(trial/"misses.csv")
    test("missed windows",len(missed),len(gaps))
    why=Counter()
    for j in missed:
        sec=int(start//25+j);stamp=f"{sec//60:02d}:{sec%60:02d}"
        v=Counter()
        for s in rows[25*j:25*j+25]:
            k=next(key for key,flag in [("gate",s["state"]!="live"),("skip",int(s["skip"])),("empty",int(s["raw_boxes"])==0),
               ("filtered",int(s["boxes"])==0),("no_map",int(s["positions"])==0),("late",float(s["latency_ms"])>2000),("ok",True)] if flag)
            v[k]+=1
        why+=v
        compare(stamp,dict(emitted=int(bins[j]),**{k:v[k] for k in ("gate","skip","empty","filtered","no_map","late","ok")}),find(gaps,video=stamp))
    return dict(why)
def main():
    cfg=read(base/"settings.json");plan=read(trial/"settings.json")
    for f,h in cfg["code"].items():test("source "+f,sha(base/f),h)
    test("role runner",sha(trial/"run.py"),plan["code"])
    test("live settings",sha(base/"settings.json"),plan["settings"])
    total=Counter();all_d=[];conf=[]
    for c,game,key in cfg["clips"]:
        print("Recomputing",c,flush=True)
        n,d=clip(c)
        conf.append(teams(c,n,d));total+=n;all_d.extend(d)
    conf.append(teams("pooled",total,all_d))
    write("confusion.csv",conf)
    print("Rechecking broadcast records",flush=True)
    reason=broadcast(cfg)
    # Arithmetic checks only for the alternate formation summaries.
    slots=table(trial/"roles.csv")
    for v in slots:
        test(v["clip"]+v["method"]+" coverage",ratio(int(v["assigned"]),int(v["outfield_refs"])),v["coverage_pct"])
        test(v["clip"]+v["method"]+" changes",ratio(int(v["changes"]),int(v["links"])),v["changes_per100"])
    for v in (a for a in slots if a["clip"]=="pooled"):
        for k in ("assigned","links","changes","outfield_refs","team_class_ok"):
            test(v["method"]+" pooled "+k,sum(int(a[k]) for a in slots if a["clip"]!="pooled" and a["method"]==v["method"]),v[k])
    write("checks.csv",checks)
    bad=[v for v in checks if not v["ok"]]
    lines=["=== DEVELOPMENT AUDIT ===",f"{len(cfg['clips'])*750+9000:,} record pairs | {len(checks)} comparisons | discrepancies {len(bad)}",
        "Outfield confusion, first letter true team, second predicted. Percentages include keepers.",
        (out/"confusion.csv").read_text().strip(),"Inputs in missed center seconds "+str(reason),
        "Role alternatives checked arithmetically only. Same camera end-time convention. Saved records only."]
    lines.extend(str(v) for v in bad[:8])
    lines.append("Saved "+str(out))
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
PY
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python -u "$dest/audit.py"
)

