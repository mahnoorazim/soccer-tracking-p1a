#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/panorama_audit_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Read-only audit of saved SoccerTrack M7 images, labels and player tracks. CPU only."""
import csv,json,sys,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
import cv2,numpy as np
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
def geometry(a,b):
    sa=a[:,2:]-a[:,:2];sb=b[:,2:]-b[:,:2]
    common=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    area=sa.prod(1)[:,None]+sb.prod(1)[None,:]
    iou=common/np.maximum(1e-12,area-common)
    return iou,sa,sb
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
def analyze(refs,path,bad,fps):
    n=len(refs);cov=Counter();prev={};last={};id_pairs=Counter();life=Counter()
    refsize=[];prsize=[];offset=[];ceiling=[];nearest=[];max_iou=[];gaps=[];samples={}
    limits=(.1,.25,.5,.75)
    D=(10,20,40,80)
    frames=0
    with path.open() as f:
        for i,line in enumerate(f):
            r=json.loads(line)
            check(i<n and i==r["frame0"],"Prediction alignment")
            frames+=1
            if not refs[i]:prev={};continue
            cov["frames"]+=1
            pr=[(int(p[0]),p[1:5]) for p in r["tracks"] if int(p[6]) in (1,2)]
            gids,a=unpack(refs[i]);pids,b=unpack(pr)
            check(len(set(pids))==len(pids) and np.isfinite(b).all() and np.all(b[:,2:]>b[:,:2]),"Invalid predicted box")
            life.update(pids.tolist())
            cov["ref"]+=len(a);cov["pred"]+=len(b)
            iou,sa,sb=geometry(a,b)
            ok=iou>=.5
            id_pairs.update(zip(gids[np.where(ok)[0]],pids[np.where(ok)[1]]))
            carry=np.array([prev.get(g,-1) for g in gids])[:,None]==pids[None,:]
            ii,jj=linear_sum_assignment(-np.where(ok,iou+1000*carry,0.))
            linked={gids[x]:pids[y] for x,y in zip(ii,jj) if ok[x,y]}
            for g in gids:
                if g in last:
                    j,prior_tid,prior_seen=last[g]
                    if i-j-1>=fps:
                        gaps.append(dict(start_frame0=j+1,frames=i-j-1,invalid_for_same_id=sum((k,g) in bad for k in range(j+1,i)),
                                         matched_before=int(prior_seen),matched_on_return=int(g in linked)))
                    if g in linked and prior_tid is not None and linked[g]!=prior_tid:cov["switches"]+=1
                else:prior_tid=None
                last[g]=(i,linked.get(g,prior_tid),g in linked)
            prev=linked
            cov["matched"]+=len(linked)
            for v in limits:cov["iou",v]+=len(best(iou>=v,iou)[0])
            if i%25==0:
                samples[i]=b
                refsize.extend(sa);prsize.extend(sb)
                if len(b):
                    dist=distances(a,b)
                    nearest.extend(dist.min(0));max_iou.extend(iou.max(0))
                    for v in D:
                        x,y=best(dist<=v,1-dist/v)
                        cov["near",v]+=len(x)
                        if v==20:
                            offset.extend(foot(b[y])-foot(a[x]))
                            inter=np.minimum(sa[x],sb[y]).prod(1)
                            ceiling.extend(inter/(sa[x].prod(1)+sb[y].prod(1)-inter))
                    cov["sample_pred"]+=len(b)
                cov["sample_ref"]+=len(a)
            if (i+1)%10000==0:print("Checked",i+1,"/",n,flush=True)
    check(frames==n,"Missing frames")
    save("gaps.csv",gaps)
    gm={g:i for i,g in enumerate(sorted(set(g for g,p in id_pairs)))}
    pm={p:i for i,p in enumerate(sorted(set(p for g,p in id_pairs)))}
    m=np.zeros((len(gm),len(pm)),np.int64)
    for (g,p),v in id_pairs.items():m[gm[g],pm[p]]=v
    tp=int(m[linear_sum_assignment(-m)].sum()) if m.size else 0
    baseline={k:int(cov[k]) for k in ("ref","pred","matched","switches")}
    baseline["pred_ids"]=len(life)
    baseline["IDF1"]=round(200*tp/(cov["ref"]+cov["pred"]),2)
    lines=["Original scoring replayed | "+str(baseline),
        "Alternate one-to-one IoU matching (maximum count, no ID bonus) | all scorable frames",
        "IoU,matches,precision_pct,recall_pct"]
    for v in limits:
        num=cov["iou",v]
        lines.append(f"{v},{num},{pct(num,cov['pred'])},{pct(num,cov['ref'])}")
    lines+=["One sample per second | dimensions in original pixels (p10/50/90)"]
    for name,sizes in [("reference",refsize),("prediction",prsize)]:
        wh=np.asarray(sizes).reshape(-1,2)
        lines.append(f"{name} | width {q(wh[:,0])} | height {q(wh[:,1])} | width/height {q(wh[:,0]/wh[:,1])}")
    lines+=["Nearest reference per prediction | foot distance px "+str(q(nearest))+" | best IoU "+str(q(max_iou)),
            "One-to-one bottom-center matches, diagnostic only | radius_px,matches,precision_pct,recall_pct"]
    for v in D:
        x=cov["near",v]
        lines.append(f"{v},{x},{pct(x,cov['sample_pred'])},{pct(x,cov['sample_ref'])}")
    off=np.asarray(offset).reshape(-1,2)
    lines+=[f"Pairs within 20px | pred minus ref x {q(off[:,0])} | y {q(off[:,1])}",
            f"Within 20px | fraction unable to reach IoU .5 even if perfectly centered: {pct(int((np.asarray(ceiling)<.5).sum()),len(ceiling))}%",
            f"Frames per predicted ID p10/50/90 {q(list(life.values()))} | one-frame IDs {sum(v==1 for v in life.values())}/{len(life)}",
            "Reference gaps >=1s | "+str(gaps[:3])]
    # Same sampled predictions for every lag. Far shift acts as a coarse chance control.
    lags=(-250,-50,-25,-5,-1,0,1,5,25,50,250)
    times=[i for i in samples if 250<=i<n-250 and all(refs[i+k] for k in lags)]
    shifts=[]
    for k in lags:
        total=hits=close=0
        for i in times:
            a=unpack(refs[i+k])[1];b=samples[i]
            total+=len(b)
            if not len(b):continue
            u,_,_=geometry(a,b)
            d=distances(a,b)
            hits+=len(best(u>=.5,u)[0]);close+=len(best(d<=20,1-d/20)[0])
        shifts.append(dict(shift=k,frames=len(times),pred=total,iou50_precision=pct(hits,total),foot20_precision=pct(close,total)))
    save("temporal.csv",shifts)
    lines.append("Prediction at t vs reference at t+shift | "+str(len(times))+" sampled frames")
    for k in ("shift","iou50_precision","foot20_precision"):lines.append(k+" "+str([r[k] for r in shifts]))
    return lines,baseline,samples

def render(video,refs,samples):
    # Local inspection only. Five preselected frames, original coordinates, no fitted correction.
    cap=cv2.VideoCapture(str(video))
    ok=0
    try:
        for i in (3000,18000,33000,48000,63000):
            if i not in samples or not cap.set(cv2.CAP_PROP_POS_FRAMES,i):continue
            success,im=cap.read()
            if not success or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-(i+1))>.5:continue
            for boxes,color in ((unpack(refs[i])[1],(0,230,255)),(samples[i],(255,150,0))):
                for box in boxes:
                    x,y,r,b=np.rint(box).astype(int)
                    cv2.rectangle(im,(x,y),(r,b),color,2)
                    cv2.circle(im,((x+r)//2,b),3,color,-1)
            cv2.putText(im,f"Frame {i}   yellow = reference    blue = prediction",(24,40),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
            ok+=int(cv2.imwrite(str(out/f"frame_{i:06d}.jpg"),im,[cv2.IMWRITE_JPEG_QUALITY,96]))
    finally:cap.release()
    return ok

def main():
    cv2.setNumThreads(2)
    cfg=read(src/"settings.json");orig=read(src/"metrics.json")
    folder=Path("data/soccertrack_v2")/cfg["revision"]
    lab=folder/cfg["annotations"];video=folder/cfg["video"]
    print("Checking saved M7 files | no inference or downloads")
    check(sha(lab)==cfg["annotation_sha"] and sha(video)==cfg["video_sha"],"Data changed")
    cap=cv2.VideoCapture(str(video))
    n,w,h,fps=[round(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_COUNT,cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FPS)]
    cap.release()
    check([n,w,h,fps]==[cfg["frames"],cfg["width"],cfg["height"],25],"Video properties changed")
    refs,header,bad=scan(lab,n,w,h)
    lines,base,samples=analyze(refs,src/"tracks.jsonl",bad,fps)
    delta={k:(orig[k],v) for k,v in base.items() if orig[k]!=v}
    try:frames=render(video,refs,samples)
    except Exception as e:frames="skipped: "+str(e)
    msg=["=== M7 ALIGNMENT AUDIT ===",*header,*lines,"Saved vs audit discrepancies "+str(delta),
         f"Local inspection overlays {frames} | yellow reference, blue prediction",
         "Diagnostic only. Original files and frozen scores unchanged.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(msg)+"\n")
    print("\n".join(msg))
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
echo "M7 CPU audit | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 45 $d/run.log"
echo "Resume or restart the interrupted stage with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

