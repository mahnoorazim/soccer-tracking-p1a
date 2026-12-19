#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/roles_XXXXXXXX)
cat > "$dest/roles.py" <<'PY'
"""Causal 4-4-2 slot proxy. Instantiate once per continuous shot.
Input: tracks with id, cls, xy in centred metres, team_history. No reference input.
The left team attacks positive x. Rotate the right team by 180 degrees.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

NAMES=("LB","LCB","RCB","RB","LM","LCM","RCM","RM","LF","RF")
SHAPE=np.array([[-16,-22],[-16,-7],[-16,7],[-16,22],
                [0,-22],[0,-7],[0,7],[0,22],[14,-7],[14,7]],float)
AGE=12
GATE=18.
PENALTY=4.
def usable(p):
    xy=p.get("xy")
    return (p.get("team_history") in ("left","right") and xy is not None
            and np.isfinite(xy).all() and abs(xy[0])<=53.5 and abs(xy[1])<=35.)

def assign(d,prior):
    # Maximise valid matches before minimising distance plus change costs.
    ok=d<=GATE
    c=np.where(ok, d+prior, 10000.)
    i,j=linear_sum_assignment(c)
    return [(int(a),int(b)) for a,b in zip(i,j) if ok[a,b]]

class Slots:
    def __init__(self):
        self.center={s:np.array([-14.,0.]) for s in ('left','right')}
        self.prev={}

    def step(self,i,tracks):
        out=[dict(p,spatial=None,stable=None,spatial_m=None,stable_m=None) for p in tracks]
        for side,sign in [('left',1),('right',-1)]:
            valid=[j for j,p in enumerate(tracks) if p.get("team_history")==side and usable(p)]
            keepers=[j for j in valid if tracks[j]["cls"]==1]
            if keepers:
                j=min(keepers,key=lambda k:sign*tracks[k]["xy"][0])
                out[j].update(spatial='GK',stable='GK')
            idx=[j for j in valid if tracks[j]["cls"]==2]
            if not idx:continue
            xy=sign*np.asarray([tracks[j]["xy"] for j in idx],float)
            c=self.center[side]
            def distances():
                return np.linalg.norm(xy[:,None,:]-(SHAPE+c)[None,:,:],axis=2)
            # Shift the template using only current spatial residuals.
            # Freeze it if fewer than five outfield slots constrain the shift.
            provisional=assign(distances(),0)
            if len(provisional)>=5:
                residual=np.median([xy[a]-SHAPE[b]-c for a,b in provisional],axis=0)
                c=np.clip(c+np.clip(.22*residual,-.6,.6),[-30.,-13.],[30.,13.])
                self.center[side]=c
            d=distances()
            extra=np.zeros_like(d)
            for a,j in enumerate(idx):
                last=self.prev.get(tracks[j]["id"])
                if last and last[1]==side and 0<i-last[0]<=AGE:
                    extra[a,:]=PENALTY*(AGE+1-(i-last[0]))/AGE
                    extra[a,last[2]]=0.
            for key,cost in [('spatial',0),('stable',extra)]:
                pairs=assign(d,cost)
                for a,b in pairs:
                    j=idx[a]
                    out[j][key]=NAMES[b]
                    out[j][key+'_m']=float(d[a,b])
                    if key=='stable':self.prev[tracks[j]["id"]]=(i,side,b)
        if i%50==0:self.prev={k:x for k,x in self.prev.items() if i-x[0]<=AGE}
        return out
PY
cat > "$dest/run.py" <<'PY'
import time,hashlib,json,csv
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from roles import Slots,SHAPE,NAMES,PENALTY,AGE,GATE
base=Path('results/team_pilot_pjm3d9xm')
src=base/'teams.jsonl'
out=Path(__file__).resolve().parent
clip="SNGS-060"
keys=('spatial','stable')
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def pct(n,d):return round(100*n/d,2) if d else 'NA'
def quant(a,q):return round(float(np.percentile(a,q)),3) if len(a) else 'NA'

def replay():
    state=Slots()
    ms=[]
    with src.open() as source,(out/'slots.jsonl').open('w') as dest:
        for i,line in enumerate(source):
            r=json.loads(line)
            require(r['frame0']==i,'Out-of-order input')
            start=time.perf_counter()
            ps=state.step(i,r['tracks'])
            ms.append((time.perf_counter()-start)*1000)
            for k in keys:
                used=[(p['team_history'],p[k]) for p in ps if p[k]]
                require(len(set(used))==len(used),'Duplicate slot within a team')
            row=dict(frame0=i,frame=r['frame'],source_wall_time_unix_ns=r['source_wall_time_unix_ns'],
                wall_time_unix_ns=time.time_ns(),slot_ms=ms[-1],tracks=ps,
                centers={s:v.tolist() for s,v in state.center.items()})
            dest.write(json.dumps(row,allow_nan=False)+'\n')
    return ms

def match(sim,ok):
    # Maximum count among eligible pairs, then maximum similarity.
    i,j=linear_sum_assignment(-np.where(ok,1+min(ok.shape)+sim,0.))
    return i[ok[i,j]],j[ok[i,j]]

def ious(g,p):
    a=np.array([t['box'] for t in g],float)[:,None,:]
    b=np.array([t['box'] for t in p],float)[None,:,:]
    v=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    return v/np.maximum(1e-9,(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-v)



def evaluate(labels,ms):
    data=json.loads(labels.read_text())
    ims=sorted(data['images'],key=lambda x:int(Path(x['file_name']).stem))
    require(len(ims)==len(ms)==750,'Expected 750 frames')
    by={str(x['image_id']):[] for x in ims}
    seen=Counter()
    for a in data['annotations']:
        attrs=a.get('attributes') or {}
        if a.get('supercategory')!='object' or attrs.get('role')=='ball':continue
        b=a.get('bbox_image')
        if not b:continue
        x,y=b['x'],b['y']
        seen[str(attrs.get('role'))]+=1
        by[str(a['image_id'])].append(dict(box=[x,y,x+b['w'],y+b['h']],role=attrs.get('role'),
            team=attrs.get('team'),id=a.get('track_id')))
    cnt=Counter()
    fit={k:[] for k in keys}
    prev={}
    audit=[]
    with (out/'slots.jsonl').open() as f:
        for i,im in enumerate(ims):
            row=json.loads(next(f))
            require(row['frame0']==i and row['frame']==Path(im['file_name']).name,'Image alignment mismatch')
            gt=by[str(im['image_id'])]
            pred=row['tracks']
            targets=[g for g in gt if g['role']=='player' and g['team'] in ('left','right')]
            ids=Counter(g['id'] for g in targets)
            cnt['ref']+=len(targets)
            cur={}
            if gt and pred:
                sim=ious(gt,pred)
                aa,bb=match(sim,sim>=.50)
                for a,b in zip(aa,bb):
                    g,p=gt[a],pred[b]
                    if g['role']!='player' or g['team'] not in ('left','right'):continue
                    cnt['matched']+=1
                    if p['team_history']!=g['team'] or p['cls']!=2:continue
                    cnt['team']+=1
                    for k in keys:
                        if p[k] in NAMES:cnt[k,'assigned']+=1
                    if not all(p[k] in NAMES for k in keys):continue
                    cnt['common']+=1
                    for k in keys:fit[k].append(p[k+'_m'])
                    gid=g['id']
                    if gid is None or ids[gid]!=1:continue
                    pair=(g['team'],gid)
                    cur[pair]=p
                    old=prev.get(pair)
                    if old is None:continue
                    cnt['links']+=1
                    cnt['changed_id']+=int(p['id']!=old['id'])
                    for k in keys:cnt[k,'switch']+=int(p[k]!=old[k])
                    if any(p[k]!=old[k] for k in keys):
                        audit.append(dict(frame0=i,team=g['team'],reference_id=gid,old_id=old['id'],new_id=p['id'],
                            old_spatial=old['spatial'],spatial=p['spatial'],old_stable=old['stable'],stable=p['stable']))
            prev=cur
    require(cnt['ref']>0,'No outfield reference boxes found')
    if audit:save(out/'changes.csv',audit)
    rows=[]
    for k in keys:
        rows.append(dict(method=k,assigned_correct_team=cnt[k,'assigned'],coverage_all_ref_pct=pct(cnt[k,'assigned'],cnt['ref']),
            coverage_among_team_matches_pct=pct(cnt[k,'assigned'],cnt['team']),shared_links=cnt['links'],
            changes=cnt[k,'switch'],changes_per_100_links=pct(cnt[k,'switch'],cnt['links']),
            median_slot_distance_m=quant(fit[k],50),p95_slot_distance_m=quant(fit[k],95)))
    save(out/'summary.csv',rows)
    lines=['=== ROLE SUMMARY ===',clip+' | 750 frames | team_history | assumed 4-4-2, no tactical ground truth',
        'Reference labels '+str(dict(seen)),f"Outfield reference boxes {cnt['ref']} | matched {cnt['matched']} | correct team and outfield class {cnt['team']} | slotted by both {cnt['common']}",
        (out/'summary.csv').read_text().strip(),
        f"Consecutive reference links with both slots {cnt['links']} | predicted ID changed on {cnt['changed_id']}",
        f"Combined slot step p50 {quant(ms,50)} ms | p95 {quant(ms,95)} ms",
        "Same reference player, adjacent frames, correct team and both methods assigned. Distance is template fit, not pitch error.",
        "Saved "+str(out)]
    (out/'summary.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

def main():
    cfg=json.loads((base/'settings.json').read_text())
    require(cfg['clip']==clip,'Different team pilot')
    print('Computing slots from saved team predictions in frame order')
    ms=replay()
    print('Scoring after predictions are complete')
    labels=Path('data/gsr/pilot')/clip/'Labels-GameState.json'
    if not labels.exists():
        options=list(Path('data').rglob(clip+'/Labels-GameState.json'))
        require(len(options)==1,'Missing or ambiguous pilot labels')
        labels=options[0]
    require(sha(labels)==cfg['label_sha256'],'Reference labels changed')
    options=dict(source=str(src),input_sha256=sha(src),label_sha256=cfg['label_sha256'],clip=clip,
        code=sha(out/'roles.py'),scoring=sha(Path(__file__)),fps=25,shape='4-4-2',slots=dict(zip(NAMES,SHAPE.tolist())),
        gate_m=GATE,switch_penalty_m=PENALTY,history_frames=AGE,
        notes='Causal template diagnostic on saved kickoff-view predictions. No claim of true formation, slot accuracy or full live timing.',
        scope='One-to-one IoU >= 0.5. Outfield boxes only for coverage. Adjacent link statistics require a unique reference ID in both frames, correct team and a slot from both methods. GK assigned separately.',
        clock='wall_time_unix_ns is postprocessing time. source_wall_time_unix_ns is the original track time.')
    (out/'settings.json').write_text(json.dumps(options,indent=2)+'\n')
    evaluate(labels,ms)
if __name__=='__main__':main()
PY
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup .venv/bin/python -u "$dest/run.py" > "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Role pilot | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 16 ~/soccer_tracking/$dest/run.log"
tail -n 3 --pid="$pid" -f "$dest/run.log"
wait "$pid"
)

