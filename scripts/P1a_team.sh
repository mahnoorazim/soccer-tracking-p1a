#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/team_pilot_XXXXXXXX)
cat > "$dest/team.py" <<'PY'
"""Current frame and past observations only. Create fresh state for each shot."""
import cv2
import numpy as np

def shirt(im,box):
    x,y,r,b=box
    w,h=r-x,b-y
    if h<10 or w<4:return None
    u=max(0,int(x+.22*w))
    v=max(0,int(y+.18*h))
    a=im[v:min(im.shape[0],int(y+.48*h)+1),u:min(im.shape[1],int(x+.78*w)+1)]
    if a.size<18:return None
    pix=a.reshape(-1,3)
    b,g,r=pix.astype(np.int16).T
    keep=~((g>r+9)&(g>b+6))
    if keep.sum()>=max(5,len(pix)//4):pix=pix[keep]
    lab=cv2.cvtColor(np.ascontiguousarray(pix[:,None,:]),cv2.COLOR_BGR2LAB)[:,0,:]
    return np.median(lab,axis=0)*[.70,1.,1.]

def side(k):
    return None if k is None else ('left' if k==0 else 'right')

class Teams:
    def __init__(self):
        self.centers=None
        self.memory={}
        self.init=None

    def seed(self,i,items):
        if len(items)<6:return
        X=np.float32([v for _,v in items])
        cv2.setRNGSeed(73)
        _,labels,_=cv2.kmeans(X,2,None,(3,30,.01),6,cv2.KMEANS_PP_CENTERS)
        labels=labels.ravel()
        if min(np.bincount(labels,minlength=2))<2:return
        centers=np.array([np.median(X[labels==j],axis=0) for j in (0,1)])
        if np.linalg.norm(centers[0]-centers[1])<12:return
        # This clip starts in a kickoff view. Orient once, never use GT to swap sides.
        x=np.array([.5*(p['box'][0]+p['box'][2]) for p,_ in items])
        order=np.argsort([np.median(x[labels==j]) for j in (0,1)])
        self.centers=centers[order].astype(float)
        self.init=i

    def step(self,i,im,tracks):
        items=[]
        result=[]
        for p in tracks:
            color=None
            if p['cls']==2:
                color=shirt(im,p['box'])
                if color is not None:items.append((p,color))
            result.append((p,color))
        if self.centers is None:self.seed(i,items)
        updates=[[],[]]
        answer=[]
        for p,v in result:
            raw=hist=None
            key=p['id']
            margin=None
            if p['cls']==1:
                # Goalkeeper heuristic only when far enough from halfway.
                if p['xy'] is not None and abs(p['xy'][0])>=16:
                    raw=hist=int(p['xy'][0]>0)
            elif p['cls']==2 and self.centers is not None:
                last,val=self.memory.get(key,(-1000,0.))
                if i-last>12:val=0.
                else:val*=.80**(i-last)
                if v is not None:
                    a,b=np.linalg.norm(self.centers-v,axis=1)
                    margin=float((a-b)/max(1.,a+b))
                    raw=int(margin>0)
                    val+=margin
                    self.memory[key]=(i,val)
                    if abs(margin)>.30 and p['confidence']>=.45:updates[raw].append(v)
                if abs(val)>.05:hist=int(val>0)
            answer.append(dict(p,team_color=side(raw),team_history=side(hist),margin=margin))
        for k,group in enumerate(updates):
            if len(group)>=2:
                self.centers[k]=.97*self.centers[k]+.03*np.median(group,axis=0)
        if i%50==0:self.memory={k:s for k,s in self.memory.items() if i-s[0]<=12}
        return answer
PY
cat > "$dest/run.py" <<'PY'
import csv,json,hashlib,time
from pathlib import Path
from collections import Counter
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment
from team import Teams
out=Path(__file__).resolve().parent
prior=Path("results/pitch_core_BcNYO0UV")
clip="SNGS-060"
source=prior/"step10.jsonl"
methods=['team_color','team_history']
sides=('left','right')
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def replay(files):
    model=Teams()
    elapsed=[]
    outputs=out/"teams.jsonl"
    cv2.cvtColor(np.zeros((4,4,3),np.uint8),cv2.COLOR_BGR2LAB)
    with source.open() as src, outputs.open("w") as dst:
        for i,path in enumerate(files):
            row=json.loads(next(src))
            require(row['frame0']==i and row['frame']==path.name,"Frame mismatch")
            im=cv2.imread(str(path))
            require(im is not None,"Missing "+str(path))
            start=time.perf_counter()
            tracks=model.step(i,im,row["tracks"])
            took=(time.perf_counter()-start)*1000
            elapsed.append(took)
            dst.write(json.dumps(dict(frame0=i,frame=path.name,wall_time_unix_ns=time.time_ns(),
                source_wall_time_unix_ns=row["wall_time_unix_ns"],team_ms=took,tracks=tracks),allow_nan=False)+"\n")
            if (i+1)%250==0:print("Assigned teams",i+1,"/",len(files))
        require(not src.read().strip(),"Unexpected source rows")
    return outputs,model.init,elapsed

def match(sim,ok):
    # Maximum count among eligible pairs, then maximum similarity.
    i,j=linear_sum_assignment(-np.where(ok,1+min(ok.shape)+sim,0.))
    return i[ok[i,j]],j[ok[i,j]]

def ious(g,p):
    a=np.array([t['box'] for t in g],float)[:,None,:]
    b=np.array([t['box'] for t in p],float)[None,:,:]
    v=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    return v/np.maximum(1e-9,(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-v)


def score(labels,outputs,init,times):
    data=json.loads(labels.read_text())
    ims=sorted(data['images'],key=lambda im:int(Path(im['file_name']).stem))
    require(len(ims)==len(times),"Length mismatch")
    ref={str(im["image_id"]):[] for im in ims}
    for ann in data['annotations']:
        a=ann.get("attributes") or {}
        if ann.get("supercategory")!="object" or a.get("role")=="ball":continue
        b=ann.get('bbox_image')
        if not b:continue
        x,y=b['x'],b['y']
        ref[str(ann['image_id'])].append(dict(box=[x,y,x+b['w'],y+b['h']],role=a.get('role'),team=a.get('team')))
    def target(g):
        return g['role'] in ('player','goalkeeper') and g["team"] in sides
    n=Counter()
    prior_ids={m:{} for m in methods}
    audit=[]
    with outputs.open() as src:
        for i,im in enumerate(ims):
            rec=json.loads(next(src))
            require(rec["frame0"]==i and rec["frame"]==Path(im["file_name"]).name,"Reference mismatch")
            tracks=rec["tracks"]
            gt=ref[str(im['image_id'])]
            for g in gt:
                if target(g):
                    n['ref']+=1
                    n[g['role']]+=1
            for m in methods:
                for p in tracks:
                    if p[m] not in sides:continue
                    n[m,'pred']+=1
                    old=prior_ids[m].get(p['id'])
                    if old and i-old[0]<=12:
                        n[m,'links']+=1
                        n[m,'changes']+=int(p[m]!=old[1])
                    prior_ids[m][p['id']]=(i,p[m])
            if not gt or not tracks:continue
            sim=ious(gt,tracks)
            aa,bb=match(sim,sim>=.5)
            for a,b in zip(aa,bb):
                g,p=gt[a],tracks[b]
                if not target(g):continue
                n['matched']+=1
                audit.append(dict(frame0=i,id=p['id'],role=g['role'],gt=g['team'],iou=round(sim[a,b],4),
                                  color=p['team_color'],history=p['team_history']))
                for m in methods:
                    if p[m] in sides:
                        n[m,'assigned']+=1
                        n[m,'correct']+=int(g['team']==p[m])
                        n[m,g['team'],p[m]]+=1
                        n[m,g['role'],'assigned']+=1
                        n[m,g['role'],'correct']+=int(g['team']==p[m])
    require(n['ref']>0,'No team-labelled references. Check the label schema.')
    if audit:save(out/'matched.csv',audit)
    def pct(a,b):return round(100*a/b,2) if b else 'NA'
    rows=[]
    for m in methods:
        good=n[m,'correct']
        rows.append(dict(method=m,reference=n['ref'],matched=n['matched'],assigned=n[m,'assigned'],correct=good,
            matched_coverage_pct=pct(n[m,'assigned'],n['matched']),accuracy_if_assigned_pct=pct(good,n[m,'assigned']),
            correct_all_ref_pct=pct(good,n['ref']),team_precision_pct=pct(good,n[m,'pred']),
            team_changes=n[m,'changes'],links=n[m,'links']))
    save(out/'summary.csv',rows)
    lines=["=== TEAM SUMMARY ===",f"{clip} | saved step10 tracks | {len(times)} frames | first cluster frame0 {init}",
        f"Reference boxes: {n['player']} outfield + {n['goalkeeper']} goalkeeper",
        "IoU >= 0.50 | one-to-one image matching | left/right fixed on first successful clustering",
        (out/'summary.csv').read_text().strip()]
    for m in methods:
        lines.append(f"{m} | true L predicted L/R {n[m,'left','left']}/{n[m,'left','right']} | true R predicted L/R {n[m,'right','left']}/{n[m,'right','right']}")
    lines.extend([f"Both team variants together, ms per input frame p50 {np.median(times):.2f} p95 {np.percentile(times,95):.2f}",
        "Team changes counted within the same predicted ID (up to 12 frames apart). No new end-to-end timing.",
        "Saved "+str(out)])
    (out/'summary.txt').write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

def main():
    conf=json.loads((prior/'settings.json').read_text())
    require(conf['clip']==clip and conf['classes']=={'1':'goalkeeper','2':'player','3':'referee'},'Different source configuration')
    labels=Path('data/gsr/pilot')/clip/'Labels-GameState.json'
    if not labels.exists():
        choices=list(Path("data").rglob(clip+"/Labels-GameState.json"))
        require(len(choices)==1,'Missing or ambiguous pilot folder')
        labels=choices[0]
    files=sorted((p for p in labels.parent.rglob('*.jpg') if p.stem.isdigit()),key=lambda x:int(x.stem))
    require([int(p.stem) for p in files]==list(range(1,751)),'Expected 750 SNGS-060 frames')
    cv2.setNumThreads(1)
    print("Replaying saved tracking results in frame order")
    outputs,init,times=replay(files)
    require(sha(labels)==conf['labels'],'Labels differ from original run')
    settings=dict(clip=clip,source=str(source),source_sha256=sha(source),label_sha256=conf['labels'],opencv=cv2.__version__,
        team_sha256=sha(out/'team.py'),script_sha256=sha(Path(__file__)),
        mode='Single kickoff-view development pilot. No future frames or GT in predictions. No optimisation on labels.',
        orientation='Initial cluster with smaller median horizontal location is left. Freeze orientation. Referees unassigned.',
        metrics='Match all non-ball reference people first. Score player and goalkeeper boxes with team labels. Correct_all_ref includes misses and abstentions. Team precision denominator is all assigned predictions.',
        clock='wall_time_unix_ns is postprocessing time. source_wall_time_unix_ns is original tracker record time.',
        timing='Team step only, includes both variants. Excludes reads, previous pipeline, writes and scoring.')
    (out/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    score(labels,outputs,init,times)
if __name__=='__main__':main()
PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup .venv/bin/python -u "$dest/run.py" > "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Team assignment | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 16 ~/soccer_tracking/$dest/run.log"
tail -n 3 --pid="$pid" -f "$dest/run.log"
wait "$pid"
)

