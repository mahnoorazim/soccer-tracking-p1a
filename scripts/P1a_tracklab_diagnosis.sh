#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
results/tracklab_gsr_8kfyvshr/sn/.venv/bin/python -u - <<'PY'
"""Read-only input audit of the five TrackLab clips. No model calls or tuning."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, json, tempfile
import numpy as np
from scipy.optimize import linear_sum_assignment

base=Path("results/p1a_gsr5_8kfyvshr")
def read(p):
    return json.loads(p.read_text())
summary=read(base/"summary.json")
scores=read(base/"combined.json")
fields=["pitch_only","pitch_role","pitch_role_team","full"]
rows=summary["rows"]
print("Reading saved predictions for",len(rows),"clips. No GPU inference.")
def box(r):
    b=r.get("bbox_image") or {}
    try:
        w,h=float(b["w"]),float(b["h"])
        x=float(b["x"]) if b.get("x") is not None else float(b["x_center"])-w/2
        y=float(b["y"]) if b.get("y") is not None else float(b["y_center"])-h/2
        if w>0 and h>0 and np.isfinite([x,y,w,h]).all():
            return x,y,x+w,y+h
    except (TypeError,ValueError,KeyError):
        pass
def pitch(r):
    p=r.get("bbox_pitch") or {}
    try:
        q=np.array([p["x_bottom_middle"],p["y_bottom_middle"]],dtype=float)
        if np.isfinite(q).all():
            return q
    except (TypeError,KeyError,ValueError):
        pass
def group(records,frames):
    groups=defaultdict(list)
    for r in records:
        a=r.get("attributes") or {}
        if r.get("supercategory")!="object" or a.get("role")=="ball":
            continue
        key=str(r["image_id"])
        if key not in frames:
            continue
        b=box(r)
        if b is not None:
            groups[key].append((b,pitch(r),a))
    return groups
def match(gt,pred):
    if not gt or not pred:
        return
    a=np.array([x[0] for x in gt],float)[:,None,:]
    b=np.array([x[0] for x in pred],float)[None,:,:]
    overlap=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    union=(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-overlap
    iou=overlap/np.maximum(union,1e-10)
    # First maximize the number of pairs at IoU >= 0.50, then their total IoU.
    benefit=np.where(iou>=0.5,min(len(gt),len(pred))+1+iou,0.)
    ii,jj=linear_sum_assignment(-benefit)
    for i,j in zip(ii,jj):
        if iou[i,j]>=0.5:
            yield gt[i],pred[j]
def jersey(x):
    try:
        n=float(x)
        if n>=0 and n.is_integer():
            return int(n)
    except (TypeError,ValueError):
        pass
def pct(n,d):
    return round(100*n/d,1) if d else None
def med(a):
    return round(float(np.median(a)),2) if a else None
stages=[]
audit=[]
for row in rows:
    c=row["clip"]
    print("Checking",c)
    values=[float(scores[k]["clips"][c]) for k in fields]
    if abs(values[-1]-float(row["GS_HOTA"]))>=0.01:
        raise RuntimeError("Saved scores disagree for "+c)
    stages.append(dict(clip=c,game=row["game_id"],**dict(zip(fields,[round(v,3) for v in values])),
        role_drop=round(values[0]-values[1],3),team_drop=round(values[1]-values[2],3),jersey_drop=round(values[2]-values[3],3)))
    gt=read(base/"labels/valid"/c/"Labels-GameState.json")
    pred=read(base/"pred/SoccerNetGS-valid/tracklab"/(c+".json"))
    eligible={str(im["image_id"]) for im in gt["images"] if all(im.get(k) for k in ("has_labeled_pitch","has_labeled_camera","has_labeled_person"))}
    if len(eligible)!=int(row["eligible"]):
        raise RuntimeError("Eligible frame count changed for "+c)
    ref=group(gt["annotations"],eligible)
    est=group(pred["predictions"],eligible)
    n=Counter()
    err=[]
    for frame in eligible:
        a,b=ref.get(frame,[]),est.get(frame,[])
        n["ref"]+=len(a)
        n["pred"]+=len(b)
        for (_,xy,g),(_,uv,p) in match(a,b):
            n["pairs"]+=1
            if xy is not None and uv is not None:
                err.append(float(np.linalg.norm(xy-uv)))
            n["role_ok"]+=int(g.get("role")==p.get("role"))
            if g.get("role") not in ("player","goalkeeper"):
                continue
            t=g.get("team")
            u=p.get("team")
            if t in ("left","right"):
                n["teams"]+=1
                n["team_ok"]+=int(t==u)
                n["opposite"]+=int(u in ("left","right") and t!=u)
            if g.get("role")!="player":
                continue
            j,k=jersey(g.get("jersey")),jersey(p.get("jersey"))
            if j is not None:
                n["known"]+=1
                n["read"]+=int(k is not None)
                n["correct"]+=int(j==k)
                n["format"]+=int(j==k and g.get("jersey")!=p.get("jersey"))
    audit.append(dict(clip=c,ref_boxes=n["ref"],pred_boxes=n["pred"],matched=n["pairs"],pitch_pairs=len(err),
        med_m=med(err),role_pct=pct(n["role_ok"],n["pairs"]),team_pct=pct(n["team_ok"],n["teams"]),
        opposite_pct=pct(n["opposite"],n["teams"]),jersey_present_pct=pct(n["read"],n["known"]),
        jersey_correct_pct=pct(n["correct"],n["known"]),format_diff=n["format"],team_pairs=n["teams"],known_jerseys=n["known"]))
out=Path(tempfile.mkdtemp(dir=base,prefix="diagnosis_"))
print("\n=== TRACKLAB DIAGNOSIS ===")
for name,records in [("scores",stages),("box_matches",audit)]:
    path=out/(name+".csv")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(path.read_text().strip())
notes="""Scores come from the saved evaluator. Only full is GS-HOTA. Drops are sequential.
Independent audit with one-to-one image IoU >= 0.50 on jointly labeled frames. People only.
The prediction export may omit detections lacking pitch coordinates. This audit covers exported boxes.
Role uses all matched people. Team and opposite use matched reference players and goalkeepers with a known side.
Jersey rates use all matched reference players with a numeric jersey. Missing predictions count as incorrect.
format_diff counts numerically correct jerseys with unequal raw values. Empty rates mean no eligible pairs.
med_m uses all matched pairs with finite pitch positions. These checks ignore track continuity."""
(out/"notes.txt").write_text(notes+"\n")
print("Saved",out.resolve())
PY
)
