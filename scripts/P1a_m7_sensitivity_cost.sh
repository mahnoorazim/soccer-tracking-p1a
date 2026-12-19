#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/m7_sensitivity_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Read-only audit of saved SoccerTrack M7 images, labels and player tracks. CPU only."""
import csv,json,sys,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
src=Path("results/panorama_mXj1R3Rk")
sys.path.insert(0,str(src/"deps"))
import ijson
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4194304),b""):h.update(b)
    return h.hexdigest()
def save(name,rows):
    if not rows:return
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def pct(x,y):return round(100*x/y,3) if y else "NA"
def q(a):return [round(float(x),2) for x in np.percentile(a,[10,50,90])] if len(a) else []
def unpack(a):
    return (np.array([p[0] for p in a],int),np.asarray([p[1] for p in a],float).reshape(-1,4))
def best(ok,sim):
    i,j=linear_sum_assignment(-np.where(ok,1+min(ok.shape)+sim,0.))
    keep=ok[i,j]
    return i[keep],j[keep]
def foot(a):return np.column_stack(((a[:,0]+a[:,2])/2,a[:,3]))
def distances(a,b):return np.linalg.norm(foot(a)[:,None,:]-foot(b)[None,:,:],axis=2)
def scan(path,n,w,h):
    with path.open("rb") as f:
        images=sorted((int(a["image_id"]),a.get("width"),a.get("height"),a.get("has_labeled_person",True),a.get("is_labeled",True))
                    for a in ijson.items(f,"images.item",use_float=True))
    base=images[0][0]
    check(len(images)==n and all(k[0]==i+base for i,k in enumerate(images)),"Image index mismatch")
    declared=Counter((a[1],a[2]) for a in images)
    refs=[[] for _ in images];ident={};invalid=[];cx=[];cy=[];raw=Counter();flags=Counter()
    with path.open("rb") as f:
        for r in ijson.items(f,"annotations.item",use_float=True):
            attr=r.get("attributes") or {}
            if r.get("supercategory")!="object" or str(attr.get("role","")).lower() not in ("player","goalkeeper"):continue
            i=int(r["image_id"])-base
            check(0<=i<n,"Wrong image ID")
            key=attr.get("player_id")
            check(key is not None,"Absent player ID")
            g=ident.setdefault(str(key),len(ident))
            raw[i]+=1
            b=r.get("bbox_image") or {}
            if not all(b.get(k) is not None for k in ("x","y","w","h")):
                invalid.append(dict(frame0=i,g=g,reason="missing",box=""));continue
            x,y,bw,bh=map(float,(b["x"],b["y"],b["w"],b["h"]))
            reason=None
            if not (math.isfinite(x+y+bw+bh) and bw>0 and bh>0):reason="size"
            elif x>=w or y>=h or x+bw<=0 or y+bh<=0:reason="outside"
            if reason:
                invalid.append(dict(frame0=i,g=g,reason=reason,box=str([x,y,bw,bh])));continue
            if images[i][3]==False or images[i][4]==False:continue
            if i%25==0 and b.get("x_center") is not None and b.get("y_center") is not None:
                cx.append(abs(float(b["x_center"])-x-bw/2));cy.append(abs(float(b["y_center"])-y-bh/2))
            refs[i].append((g,(x,y,x+bw,y+bh)))
            if i%5000==0 and len(refs[i])==1:print("Reference frame",i,"/",n,flush=True)
    save("invalid.csv",invalid)
    check(all(len({g for g,b in frame})==len(frame) for frame in refs),"Duplicate source identity")
    report=[f"Video {w}x{h} | label headers {dict(declared)} | raw players/frame frequencies {dict(Counter(raw[j] for j in range(n)))}",
        f"Reference center residual p10/50/90 px | x {q(cx)} | y {q(cy)} | invalid {dict(Counter(d['reason'] for d in invalid))}"]
    return refs,report,{(s["frame0"],s["g"]) for s in invalid}

broadcast=Path("results/frozen_broadcast_oDmqXqs8")
radii=(10,20,40,80)
lags=(1,5,10,30,60,300,600,1200)

def cost():
    cfg=read(broadcast/"settings.json")
    n=0;late=0;timely_pos=0;last=0
    with (broadcast/"half.csv").open() as f:
        for r in csv.DictReader(f):
            t=float(r["output_s"]);lag=float(r["latency_ms"])
            check(n==int(r["frame0"]) and t>=last and abs((t-n/25)*1000-lag)<.01,"Broadcast timing mismatch")
            n+=1;last=t;late+=int(lag>2000)
            timely_pos+=int(lag<=2000 and int(r["positions"])>0)
    check(n==67500,"Wrong broadcast duration")
    elapsed=max(n/25,last)
    hours90=(elapsed/3600)*(90*60*25/n)
    mb=(broadcast/"half.jsonl").stat().st_size/1e6
    details=dict(device=cfg["gpu"],frames=n,stream_seconds=elapsed,late=late,timely_position_frames=timely_pos,
      measured_log_MB=mb,estimated_90min_machine_hours=hours90,estimated_90min_log_MB=mb*2,
      scope="One continuously allocated machine. Pace from first scheduled frame through last JSONL flush or input end, whichever is later. Linear extrapolation. No stoppage, breaks, setup, power or billing assumptions.")
    (out/"cost.json").write_text(json.dumps(details,indent=2))
    return [f"Broadcast | {cfg['gpu']} | {n} frames | {elapsed:.3f} s | late {late} | timely positions {timely_pos}",
            f"90 min projection | {hours90:.5f} machine-hours | {2*mb:.1f} MB JSONL | multiply hours by actual hourly rate"]

def summarize(hist, fps):
    # -2 absent, -1 present and unmatched, >=0 matched ID. Retain identity across block boundaries.
    n=hist.shape[1];block=fps*300
    changes=np.zeros(n,int);adj=np.zeros(n,int);adjlinks=0;links=0
    for row in hist:
        ix=np.flatnonzero(row>=0)
        switch=row[ix[1:]]!=row[ix[:-1]]
        consecutive=np.diff(ix)==1
        changes[ix[1:][switch]]+=1
        adj[ix[1:][switch&consecutive]]+=1
        links+=len(switch);adjlinks+=int(consecutive.sum())
    windows=[]
    for j in range(0,n,block):
        k=min(n,j+block)
        frames=hist[:,j:k]
        windows.append(dict(end_min=round(k/fps/60,3),refs=int((frames!=-2).sum()),matched=int((frames>=0).sum()),
              switches=int(changes[j:k].sum()),cumulative=int(changes[:k].sum()),adjacent_changes=int(adj[j:k].sum())))
    lagrows=[]
    for lag in lags:
        jump=lag*fps
        if jump>=n:continue
        a,b=hist[:,:-jump],hist[:,jump:]
        v=int(((a!=-2)&(b!=-2)).sum())
        pairs=(a>=0)&(b>=0)
        m=int(pairs.sum());same=int(((a==b)&pairs).sum())
        lagrows.append(dict(lag_s=lag,reference_pairs=v,matched_pairs=m,same_id=same,conditional_pct=pct(same,m),all_ref_pct=pct(same,v)))
    return windows,lagrows,dict(switches=int(changes.sum()),links=links,changes_per100=pct(int(changes.sum()),links),
        adjacent_changes=int(adj.sum()),adjacent_links=adjlinks)

def measure(refs,path,fps):
    n=len(refs);m=1+max(g for frame in refs for g,b in frame)
    check(m<200 and all(refs),"Expected at least one labeled player per M7 frame")
    histories={r:np.full((m,n),-2,np.int64) for r in radii}
    potential={r:Counter() for r in radii}
    ambiguous=Counter();sample=Counter();pred_ids=set()
    nr=npred=frames=0
    with path.open() as f:
        for i,line in enumerate(f):
            rec=json.loads(line)
            check(i<n and rec["frame0"]==i,"Prediction/frame mismatch")
            frames+=1
            g,a=unpack(refs[i])
            p,b=unpack([(int(t[0]),t[1:5]) for t in rec["tracks"] if int(t[6]) in (1,2)])
            check(len(set(p))==len(p) and np.all(p>=0),"Invalid IDs")
            nr+=len(g);npred+=len(p);pred_ids.update(p.tolist())
            d=distances(a,b)
            for r in radii:
                hist=histories[r]
                hist[g,i]=-1
                if not len(p):continue
                ok=d<=r
                ii,jj=best(ok,1-d/r)
                hist[g[ii],i]=p[jj]
                if i%fps==0:sample[r]+=len(ii)
                # Flag matches for which either endpoint had multiple eligible candidates.
                ambiguous[r]+=int(((ok.sum(0)[jj]>1)|(ok.sum(1)[ii]>1)).sum())
                x,y=np.where(ok)
                potential[r].update(zip(g[x].tolist(),p[y].tolist()))
            if frames%10000==0:print("Scored",frames,"/",n,flush=True)
    check(frames==n,"Incomplete tracks")
    byid={v:k for k,v in enumerate(sorted(pred_ids))}
    rows=[];blocks=[];drift=[]
    for r,hist in histories.items():
        mat=np.zeros((m,len(byid)),np.int64)
        for (g,p),v in potential[r].items():mat[g,byid[p]]=v
        tp=int(mat[linear_sum_assignment(-mat)].sum()) if mat.size else 0
        hits=int((hist>=0).sum())
        check(int((hist!=-2).sum())==nr and tp<=hits,"Invalid assignment")
        windows,lags_here,stats=summarize(hist,fps)
        blocks.extend(dict(radius_px=r,**w) for w in windows)
        drift.extend(dict(radius_px=r,**l) for l in lags_here)
        rows.append(dict(radius_px=r,matches=hits,precision=pct(hits,npred),recall=pct(hits,nr),local_IDF1=pct(2*tp,nr+npred),
                         ambiguous_pct=pct(ambiguous[r],hits),**stats,global_IDTP=tp,sampled_matches=sample[r]))
    return dict(ref=nr,pred=npred,pred_ids=len(pred_ids)),rows,blocks,drift

def main():
    print("Saved predictions only | reading broadcast timing")
    compute=cost()
    print(*compute,sep="\n",flush=True)
    cfg=read(src/"settings.json");orig=read(src/"metrics.json")
    lab=Path("data/soccertrack_v2")/cfg["revision"]/cfg["annotations"]
    check(sha(lab)==cfg["annotation_sha"],"Different labels")
    check((cfg["width"],cfg["height"],cfg["frames"])==(4096,1080,67625),"Unexpected M7 source")
    refs,_,bad=scan(lab,cfg["frames"],cfg["width"],cfg["height"])
    pred=src/"tracks.jsonl"
    counts,rows,blocks,drift=measure(refs,pred,25)
    check(all(v==orig[k] for k,v in counts.items()),"Reference or prediction totals changed")
    check([s["sampled_matches"] for s in rows]==[6732,17586,27656,29636],"1 Hz audit counts disagree")
    save("metrics.csv",rows);save("five_minutes.csv",blocks);save("persistence.csv",drift)
    protocol=dict(source=str(src),tracking_sha=sha(pred),labels_sha=cfg["annotation_sha"],script_sha=sha(Path(__file__)),
        original_IoU50=orig,reference_exclusions=len(bad),radii=radii,
        scope="Exploratory sensitivity check, native image pixels, no use of future positions for frame matching. At every radius, maximize number of one-to-one pairs then minimize total bottom-center distance. No ID preference. Count changes between successive matches of each player, including across misses. Local IDF1 uses global one-to-one trajectory assignment over all qualifying co-occurrences. Ambiguous if a matched point on either side has multiple candidates. Persistence compares endpoints, not intervening frames. Not official benchmark metrics.")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    lines=["=== M7 SENSITIVITY AND COST ===",*compute,"All frames | saved boxes | native pixels | matched 1 Hz audit totals | "+str(counts),
        "Original IoU .50 | IDF1 "+str(orig["IDF1"])+"% | switches "+str(orig["switches"])+" | re-entry unavailable",
        "Exploratory foot-point scores | no identity preference in frame matching",
        (out/"metrics.csv").read_text().strip(),
        "Lag seconds "+str(list(lags))+" | conditional same ID percentage / matched pairs"]
    for r in radii:
        selected=[d for d in drift if d["radius_px"]==r]
        lines.append(str(r)+" px | "+" | ".join(str(d["conditional_pct"])+"/"+str(d["matched_pairs"]) for d in selected))
    lines+=["Cumulative switches each 5 min and at end"]
    for r in radii:lines.append(str(r)+" px | "+str([d["cumulative"] for d in blocks if d["radius_px"]==r]))
    lines+=["All radii are diagnostics. Pixel distances vary with depth. Endpoint agreement can include intervening losses.",
            "No new inference. No replacements of primary scores.","Saved "+str(out)]
    text="\n".join(lines)
    (out/"summary.txt").write_text(text+"\n")
    print(text,flush=True)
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
echo "M7 sensitivity and cost | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 45 $d/run.log"
echo "Resume or restart the interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

