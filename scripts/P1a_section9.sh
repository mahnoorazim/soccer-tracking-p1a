#!/usr/bin/env bash
# Launch from the VM with bash P1a_section9.sh. No data downloads or installs.
# Use bash P1a_section9.sh synthetic to reproduce the two controlled studies only.
(
set -eu
umask 077
mode=${1:-vm}
case "$mode" in
 vm) cd "$HOME/soccer_tracking"
  test -d results && test -x .venv/bin/python || { echo "Missing project environment or results in $PWD"; exit 1; }
  dst=$(mktemp -d "$PWD/results/section9_XXXXXXXX");;
 synthetic) dst=$(mktemp -d "$PWD/section9_sim_XXXXXXXX");;
 *) echo 'Usage: bash P1a_section9.sh [synthetic]'; exit 2;;
esac
echo "Output folder $dst"
cat > "$dst/continuity.py" <<'PYCODE'
"""Online, image-only ID assignment. The only inputs are the current frame's predicted boxes, classes and ByteTrack IDs."""
import numpy as np
from scipy.optimize import linear_sum_assignment

class Continuity:
    def __init__(self,window=12,pan=True,soft=False):
        self.window=window
        self.pan=pan
        self.soft=soft
        self.reset()
    def reset(self):
        self.last={}
        self.previous={}
        self.offset=np.zeros(2)
        self.index=-1
        self.serial=0
    def step(self,frame,classes):
        self.index+=1
        i=self.index
        self.last={k:v for k,v in self.last.items() if i-v[0]<=max(30,self.window)}
        if not frame:
            self.previous={}
            return []
        raw=np.array([r for r,b in frame],int)
        b=np.asarray([b for r,b in frame],float)
        h=b[:,3].clip(1)
        # Lower torso is less sensitive to strides than the bottom of the box.
        p=b[:,:2]+b[:,2:]*[.5,.62]
        ref=np.array(classes)==3
        if len(set(raw))!=len(raw) or len(ref)!=len(raw):raise ValueError('Invalid input')
        if self.pan:
            # Shared image translation, potentially including common player movement.
            shifts=[pt-self.previous[r] for r,pt in zip(raw,p) if r in self.previous]
            if len(shifts)>=4:self.offset+=np.median(shifts,axis=0)
        self.previous=dict(zip(raw,p))
        x=p-self.offset
        keys=list(self.last)
        pairs={}
        if keys:
            t,r0,pos,vel,height,was_ref=map(np.asarray,zip(*(self.last[k] for k in keys)))
            dt=(i-t)[:,None]
            pred=pos+vel*np.minimum(dt,12)
            scale=np.sqrt(height[:,None]*h[None,:])
            err=np.linalg.norm(pred[:,None,:]-x[None,:,:],axis=2)/scale
            size=np.abs(np.log(height[:,None]/h[None,:]))
            diff=(was_ref[:,None]!=ref[None,:])
            same=(r0[:,None]==raw[None,:])
            # Confidence in constant velocity decreases as the gap grows.
            bound=.22+.042*np.minimum(dt,12)+.019*np.maximum(dt-12,0)
            score=err+.20*size+.22*diff+.012*(dt-1)
            valid=(dt<=self.window)&(err<bound)&(size<.57)&(score<bound+.035)
            if not self.soft:
                # Preserve all continuing IDs first. Only join a fragment if both
                # endpoints agree and neither has a similarly good alternative.
                a,b0=np.nonzero(same)
                pairs={int(j):keys[k] for k,j in zip(a,b0)}
                valid[a,:]=False
                valid[:,b0]=False
                cost=np.where(valid,score,1e5)
                left=np.argmin(cost,axis=1)
                right=np.argmin(cost,axis=0)
                for k,j in enumerate(left):
                    if not valid[k,j] or right[j]!=k:continue
                    v=score[k,j]+.08
                    if np.sum(cost[k,:]<v)==1 and np.sum(cost[:,j]<v)==1:pairs[int(j)]=keys[k]
            else:
                # A consistent raw ID earns a preference, but a large motion error can
                # override it. Unmatched observations and tracks are both allowed.
                benefit=.40+.016*np.minimum(dt-1,12)-score+.14*same
                ok=valid|(same&(err<bound+.43))
                benefit=np.where(ok,np.maximum(benefit,0),0)
                a,b0=linear_sum_assignment(-benefit)
                pairs={int(j):keys[k] for k,j in zip(a,b0) if benefit[k,j]>0}
        # An old state can carry useful motion even if it just lost its raw ID.
        # Mark its raw identity unavailable so the same ID cannot be reserved twice.
        previous=self.last.copy()
        present=set(raw)
        for k,(t,r,*rest) in previous.items():
            if r in present:self.last[k]=(t,-1,*rest)
        ans=[]
        for j,(r,box) in enumerate(frame):
            k=pairs.get(j)
            if k is None:
                self.serial+=1
                k=self.serial
                v=np.zeros(2)
            else:
                t,_,old,v0,hh,_=previous[k]
                instantaneous=(x[j]-old)/(i-t)
                v=.70*v0+.30*instantaneous
                v=v/max(1.,np.linalg.norm(v)/(.16*h[j]))
            self.last[k]=(i,r,x[j],v,h[j],ref[j])
            ans.append([k,box])
        if len(set(k for k,_ in ans))!=len(ans):raise RuntimeError('Duplicate track')
        return ans
PYCODE
cat > "$dst/crossing.py" <<'PYCODE'
"""Conservative, causal correction for a reciprocal ID exchange after linking."""
from collections import deque
import numpy as np

class Crossing:
    """Input IDs are already unique within a frame. Only the ID field is updated.
    A correction is persistent and bijective within the shot. No interpolation.
    """
    def __init__(self):
        self.epoch=None
        self.events=[]
        self.perm={}
        self.prev={}
        self.hist={}
        self.cool={}
    def step(self,t,epoch,people):
        if self.epoch!=epoch:
            self.epoch=epoch
            self.perm.clear();self.prev.clear();self.hist.clear();self.cool.clear()
        ids=[p['id'] for p in people]
        if len(ids)!=len(set(ids)):raise ValueError("Duplicate incoming ID")
        pos={self.perm.get(p['id'],p['id']):np.asarray(p['xy'],dtype=float) for p in people}
        if not all(p.shape==(2,) and np.isfinite(p).all() for p in pos.values()):raise ValueError("Bad position")
        pid={self.perm.get(p['id'],p['id']):p['id'] for p in people}
        typ={self.perm.get(p['id'],p['id']):p['cls'] for p in people}
        self.hist={k:v for k,v in self.hist.items() if k in pos and v[-1][0]==t-1}
        # Remove the common translation of the current pitch estimates. Avoid cuts and sparse views.
        kept=[k for k in pos if k in self.hist]
        if len(kept)>=6:
            drift=np.median([pos[k]-self.hist[k][-1][1] for k in kept],axis=0)
            good=[k for k in kept if typ[k]==2 and len(self.hist[k])==5 and
                  all(kls==2 for _,_,kls in self.hist[k]) and self.cool.get(k,-100)<t]
            if len(good)>=2 and np.linalg.norm(drift)<.70:
                old=np.array([[a[1] for a in self.hist[k]] for k in good])
                # Fit a five-frame local linear trajectory, predicting one step ahead.
                forecast=np.einsum('ijc,j->ic',old,[-.4,-.1,.2,.5,.8])+drift
                now=np.array([pos[k] for k in good])
                e=np.linalg.norm(forecast[:,None,:]-now[None,:,:],axis=2)
                near=e.argmin(axis=1)
                for a,b in enumerate(near):
                    if a>=b or near[b]!=a:continue
                    if min(e[a,a],e[b,b])<.85 or max(e[a,b],e[b,a])>.50:continue
                    if min(e[a,a]-e[a,b],e[b,b]-e[b,a])<.65:continue
                    if np.linalg.norm(old[a,-1]-old[b,-1])>3:continue
                    if min(np.partition(e[a],1)[1]-e[a,b],np.partition(e[b],1)[1]-e[b,a])<.4:continue
                    ka,kb=good[a],good[b]
                    self.perm[pid[ka]]=kb;self.perm[pid[kb]]=ka
                    self.cool[ka]=self.cool[kb]=t+5
                    self.events.append([int(t),int(epoch),int(pid[ka]),int(pid[kb])])
        out=[dict(p,id=self.perm.get(p['id'],p['id'])) for p in people]
        if len(set(p['id'] for p in out))!=len(out):raise ValueError("Duplicate output ID")
        for p in out:
            self.hist.setdefault(p['id'],deque(maxlen=5)).append((t,np.asarray(p['xy'],float),p['cls']))
        return out

class Confirmed:
    """Wait for a second observation. Never reassign the first output retroactively."""
    def __init__(self):
        self.detector=Crossing()
        self.pending=[]
        self.perm={}
        self.events=[]
        self.epoch=None
    def step(self,t,epoch,people):
        if epoch!=self.epoch:
            self.epoch=epoch;self.pending.clear();self.perm.clear()
        # The proposal detector maintains its own one-to-one ID names.
        before=len(self.detector.events)
        self.detector.step(t,epoch,people)
        xy={p['id']:np.asarray(p['xy'],float) for p in people if p['cls']==2}
        for i,a,b,x,y in self.pending:
            if t!=i+1 or a not in xy or b not in xy:continue
            # If both raw IDs stay close to their new positions, confirm persistence.
            own=max(np.linalg.norm(xy[a]-x),np.linalg.norm(xy[b]-y))
            other=min(np.linalg.norm(xy[a]-y),np.linalg.norm(xy[b]-x))
            if own<=.65 and other-own>=.35:
                self.perm[a],self.perm[b]=self.perm.get(b,b),self.perm.get(a,a)
                self.events.append([int(t),int(epoch),int(a),int(b)])
        self.pending=[(t,a,b,xy[a],xy[b]) for _,_,a,b in self.detector.events[before:]]
        out=[dict(p,id=self.perm.get(p['id'],p['id'])) for p in people]
        if len({p['id'] for p in out})!=len(out):raise ValueError("Duplicate output ID")
        return out
PYCODE
cat > "$dst/link.py" <<'PYCODE'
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
PYCODE
cat > "$dst/run.py" <<'PYCODE'
"""Read-only delivery audit and label-free replay. The only writes are in this script's directory."""
from pathlib import Path
from collections import Counter
from itertools import zip_longest
import csv,json,hashlib,time,sys,platform,traceback
import numpy as np
from stress import Pair
from crossing import Confirmed
out=Path(__file__).resolve().parent
res=Path.cwd()/'results'
gs=res/'frozen_gsr_V8T97i35';mot=res/'frozen_mot_8dezkhqe';bc=res/'frozen_broadcast_oDmqXqs8'
extra=res/'p1a_exit_qFeAm3aK'/'base'
budgets=(40,60,80,100,125,150,200,250,500,1000,2000)
deadlines=(100,250,500,1000,2000)
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check(a,msg):
    if not a:raise ValueError(msg)
def save(name,rows):
    q=out/name;tmp=q.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(q)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def cfg(d):return read(d/'settings.json')
def contents(d,c,n):
    check(Path(c).name==c and c.startswith(('SNGS-','SNMOT-','half')),'Unexpected input')
    prev=-1
    with (d/(c+'.jsonl')).open() as f, (d/(c+'.csv')).open() as t:
        for i,(line,row) in enumerate(zip_longest(f,csv.DictReader(t))):
            check(line and row and i<n,c+' mismatched records')
            r=json.loads(line);lag=float(row['latency_ms']);end=float(row['output_s'])
            check(i==r['frame0']==int(row['frame0']) and r['wall_time_unix_ns']==int(row['wall_time_unix_ns']),c+' frame/clock mismatch')
            check(end>=prev and np.isfinite(lag) and lag>=0 and abs((end-i/25)*1000-lag)<.02,c+' timing mismatch')
            check(r['anchor_frame0'] is None or 0<=r['anchor_frame0']<=i,c+' future map')
            prev=end
            pts=[p for p in r['tracks'] if p['xy'] is not None]
            pg=[p for p in pts if p['cls'] in (1,2)]
            full=sum(p['team'] is not None and p['role_slot'] is not None for p in pg)
            check(len(r['tracks'])==int(row['boxes']) and len(pts)==int(row['positions']) and full==int(row['complete']),c+' counts')
            check(len({p['pitch_id'] for p in pts})==len(pts) and all(p['pitch_id'] is not None for p in pts),c+' duplicate ID')
            yield r,(lag,end,len(pts),len(pg),full)
        check(prev>=0 and i+1==n,c+' partial')
def percentile(lag):
    return {s:round(float(np.percentile(lag,v)),3) for s,v in [('p50',50),('p95',95),('p99',99),('max',100)]}
def scan(name,d,files,n):
    data=[];sources=[];hardware=cfg(d)['gpu']
    for j,c in enumerate(files):
        if j%10==0:print('Reading',name,j+1,'of',len(files))
        arr=np.asarray([a for r,a in contents(d,c,n)])
        data.append(arr)
        sources.append(dict(run=name,clip=c,frames=len(arr),gpu=hardware,**percentile(arr[:,0]),
            jsonl_sha256=sha(d/(c+'.jsonl')),timing_sha256=sha(d/(c+'.csv')),settings_sha256=sha(d/'settings.json')))
    lag,end,anypos,pg,full=np.asarray(data).transpose(2,0,1)
    seq=n//25;total=len(files)*seq
    # A record emitted after clip end can be timely but cannot move to the next clip's first second.
    slots=(np.floor(end).astype(int)+np.arange(len(files))[:,None]*seq)
    results=[]
    for b in budgets:
        timely=lag<=b
        def hits(mask):
            bins=np.bincount(slots[timely&mask&(end<seq)],minlength=total)
            return int((bins>=10).sum())
        results.append(dict(source=name,deadline_ms=b,input_frames=lag.size,records_late=int((~timely).sum()),
              seconds=total,any10=hits(anypos>0),pg10=hits(pg>0),slot10=hits(full>0),
              position_frames=int((timely&(anypos>0)).sum()),PG_frames=int((timely&(pg>0)).sum()),
              team_slot_frames=int((timely&(full>0)).sum()),at_least_10_PG_frames=int((timely&(pg>=10)).sum()),
              gpu=hardware,**percentile(lag)))
    save(name+'_inputs.csv',sources);save(name+'_availability.csv',results)
    return results
def benchmark():
    # Existing official benchmark summaries only. No scoring from labels or inference.
    mm={str(r['ms']):r for r in table(mot/'combined.csv') if r['group']=='test' and r['mode']=='boxes'}
    loc={str(r['ms']):r for r in table(gs/'test_local_curve.csv')}
    curve=[]
    for b in deadlines:
        r=mm[str(b)];s=loc[str(b)];g=read(gs/('test_full_'+str(b)+'.json'))
        check(int(r['clips'])==49 and len(g['clips'])==49 and int(g['deadline_ms'])==b,'Cohort mismatch')
        curve.append(dict(ms=b,HOTA=float(r['HOTA']),image_IDF1=float(r['IDF1']),pitch_F1=float(s['F1']),
                          pitch_IDF1=float(s['IDF1']),full_GS_HOTA=float(g['value'])))
    check(curve[0]['HOTA']==49.3834 and curve[-1]['HOTA']==50.0567 and curve[-1]['pitch_F1']==82.78 and
          abs(curve[-1]['full_GS_HOTA']-16.693)<.001,'Different saved study')
    save('reported_benchmarks.csv',curve)
    return 'Published benchmark protocol, previous scores only. No separate sensor reference.\n'+(out/'reported_benchmarks.csv').read_text().strip()
def timing():
    lines=['Budget 2000 ms | 25 FPS | scheduled frame to flushed local JSONL | saved records']
    check(cfg(gs)['fps']==25,'Frame rate')
    for name,d,files,n,q,m in [
        ('GSR',gs,cfg(gs)['clips']['test'],750,88.8,226.5),
        ('MOT',mot,cfg(mot)['clips'],750,85.11,189.48),
        ('broadcast',bc,['half'],67500,69.69,205.32)]:
        check(len(files)==len(set(files))==(1 if d==bc else 49),'Wrong cohort '+name)
        rr=scan(name,d,files,n);r=rr[-1]
        check(r['records_late']==0 and abs(r['p95']-q)<=.06 and abs(r['max']-m)<=.06,'Timing control '+name)
        if d==gs:check(r['any10']==1385 and r['position_frames']==34053,'GSR counts')
        if d==mot:check(r['any10']==1385,'MOT count')
        if d==bc:check(r['position_frames']==46526 and r['team_slot_frames']==46208,'Broadcast counts')
        lines.append(f"{name} | {r['gpu']} | {r['input_frames']} frames | p50/p95/p99/max ms "+'/'.join(str(r[k]) for k in ['p50','p95','p99','max']))
        lines.append('ms,late,any10,PG10,PG_team_slot10,total_seconds')
        for a in rr:
            if a['deadline_ms'] in [40,60,80,100,150,250,2000]:
                lines.append(','.join(str(a[k]) for k in ['deadline_ms','records_late','any10','pg10','slot10','seconds']))
    lines+=['10 = seconds with >=10 timely nonempty frame emissions. PG excludes referees.',
            'Broadcast denominator is ALL 2700 s including replays. Not a live-centre success rate. Availability only.']
    return '\n'.join(lines)
def validation():
    files=[(gs,'SNGS-'+c) for c in ['021','039','078','022','040']]+[(extra,'SNGS-'+c) for c in ['024','025','042','043','080','081']]
    for d in (gs,extra):
        check(set(cfg(d)['clips']['valid'])=={c for folder,c in files if d==folder},'Validation clip list')
    rows=[];evs=[];costs=[]
    for j,(d,c) in enumerate(files):
        print('Validation replay',j+1,'/ 11',c)
        pair=Pair();guard=Confirmed();count=0;diff=0;pg=0
        for i,(r,_) in enumerate(contents(d,c,750)):
            tracks=[{k:p[k] for k in ('id','cls','box','xy')} for p in r['tracks']]
            base,_=pair.step(i,r['epoch'],tracks)
            t=time.perf_counter_ns()
            alt=guard.step(i,r['epoch'],base)
            costs.append((time.perf_counter_ns()-t)/1e6)
            check(len(base)==len(alt)==sum(p['xy'] is not None for p in tracks),'Lost observation')
            check(all((a['box'],a['cls'],a['xy'])==(b['box'],b['cls'],b['xy']) for a,b in zip(base,alt)),'Changed geometry')
            count+=len(base);pg+=sum(p['cls']==2 for p in base)
            diff+=sum(p['id']!=q['id'] for p,q in zip(base,alt))
        check(pair.repair.events==guard.detector.events,'Proposal mismatch')
        rows.append(dict(clip=c,positioned=count,outfield=pg,proposals=len(pair.repair.events),confirmed=len(guard.events),renamed=diff,
                         input_sha256=sha(d/(c+'.jsonl'))))
        evs.extend([dict(clip=c,frame0=f,epoch=e,kind=kind,ID1=a,ID2=b) for kind,events in
             [('proposed',pair.repair.events),('confirmed',guard.events)] for f,e,a,b in events])
    save('validation_interventions.csv',rows)
    if evs:save('events.csv',evs)
    sums={k:sum(r[k] for r in rows) for k in ('positioned','proposals','confirmed','renamed')}
    return ('11 validation clips | confirmed rule replay | no labels, test predictions or geometry changes\n'+str(sums)+
        '\nRenamed observations can differ for an entire trajectory. They do not count correct repairs.\n'+
        'CPU step only (ms) '+str(percentile(costs))+'. No new pipeline timing or accuracy claim.')
def main():
    plan=dict(budgets_ms=budgets,code={p.name:sha(p) for p in out.glob('*.py')},numpy=np.__version__,
              python=sys.version.split()[0],platform=platform.platform(),protocol='Read only. No annotation access. Frozen records for latency and prior curves. Proposed ID change on 11 validation clips only.')
    if (out/'plan.json').exists():check(read(out/'plan.json')==json.loads(json.dumps(plan)),'Code/environment changed')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    lines=['=== P1A SECTION 9 SUMMARY ==='];errors=[]
    for step in (timing,benchmark,validation):
        try:lines.append(step())
        except Exception as ex:
            traceback.print_exc();errors.append(step.__name__);lines.append('CHECK '+step.__name__+' '+str(ex))
    lines+=['Needs attention '+str(errors),'Saved '+str(out)]
    msg='\n'.join(lines)+'\n';(out/'summary.txt').write_text(msg);print(msg)
    if errors:raise SystemExit(1)
if __name__=='__main__':main()
PYCODE
cat > "$dst/stress.py" <<'PYCODE'
"""Independent truth-first engineering controls. No video, train/test labels or inference timing."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from crossing import Crossing,Confirmed
from continuity import Continuity
from link import Link
N=90
def truth(seed):
    """Generate trajectories before any measurement noise or tracker IDs exist."""
    rng=np.random.default_rng(seed)
    t=(np.arange(N)-45)/25.
    dx=rng.uniform(2,5,2)
    sep=rng.uniform(.2,2.3)
    scene=np.zeros((N,10,2))
    scene[:,0,0]=dx[0]*t;scene[:,1,0]=-dx[1]*t
    scene[:,0,1]=sep/2;scene[:,1,1]=-sep/2
    for i in range(2,10):
        scene[:,i,:]=[(i%4)*8-14,(-1)**i*(8+i)]+t[:,None]*rng.uniform(-1.5,1.5,2)
    scene.setflags(write=False)
    return scene
def sensor(scene,seed,noise,inject):
    """Return the noisy stream and a score key never passed to the ID algorithms."""
    rng=np.random.default_rng(150000+seed)
    n,m=scene.shape[:2]
    ids=rng.permutation(np.arange(101,101+m))
    pitch=scene+rng.normal(0,noise,scene.shape)+rng.normal(0,.06,(n,1,2))
    screen=scene*[22,18]+[950,515]+rng.normal(0,1.2,scene.shape)
    screen[:,:,0]+=np.arange(n)[:,None]*1.8
    swap_at=int(rng.integers(43,48))
    stream=[];key=[]
    for t in range(n):
        if (t==swap_at and inject) or (t==swap_at+1 and inject==2):ids[[0,1]]=ids[[1,0]]
        order=rng.permutation(m); tracks=[]
        for k in order:
            x,y=screen[t,k]
            tracks.append(dict(id=int(ids[k]),xy=pitch[t,k].tolist(),cls=2,box=[x-12,y-48,x+12,y]))
        stream.append(tracks);key.append(order.tolist())
    return stream,key,swap_at

class Pair:
    def __init__(self):
        self.shift=Continuity(window=25,pan=True,soft=False)
        self.link=Link(12,False);self.repair=Crossing();self.epoch=None
    def step(self,t,e,tracks):
        if e!=self.epoch:self.shift.reset();self.epoch=e
        img=[]
        for p in tracks:
            x,y,r,b=p['box'];img.append([p['id'],[x,y,r-x,b-y]])
        ids=self.shift.step(img,[p['cls'] for p in tracks])
        combo=self.link.step(t,e,[dict(p,id=k,team=p.get('team')) for p,(k,_) in zip(tracks,ids)])
        corrected=self.repair.step(t,e,combo)
        return combo,corrected

def evaluate(pred,key):
    arr=np.array(pred,int)
    # An observation's true source is known from generation, including at crossings.
    by=np.take_along_axis(arr,np.argsort(np.asarray(key),axis=1),axis=1)
    switches=int((by[1:]!=by[:-1]).sum())
    _,ix=np.unique(by,return_inverse=True)
    ix=ix.reshape(by.shape)
    counts=np.zeros((by.shape[1],int(ix.max())+1),int)
    np.add.at(counts,(np.tile(np.arange(by.shape[1]),by.shape[0]),ix.ravel()),1)
    return switches,int(counts[linear_sum_assignment(-counts)].sum()),int(by.size)

def run(out,count=64,start=9001):
    summary=[];details=[]
    for sigma in (.10,.35):
        for inject in (0,1,2):
            control=[];cand=[];safe=[];confirmed=0;actions=0;full=0;affected=0;worse=0;better=0
            for seed in range(start,start+count):
                scene=truth(seed)
                stream,key,event=sensor(scene,seed,sigma,inject)
                alg=Pair();base=[];alt=[];extra=[];guard=Confirmed()
                for i,frame in enumerate(stream):
                    a,b=alg.step(i,0,frame)
                    assert len(a)==len(b)==len(frame)
                    assert all(x['xy']==y['xy']==z['xy'] for x,y,z in zip(a,b,frame))
                    base.append([p['id'] for p in a]);alt.append([p['id'] for p in b])
                    extra.append([p['id'] for p in guard.step(i,0,a)])
                sc=evaluate(base,key);ns=evaluate(alt,key);gs=evaluate(extra,key)
                safe.append(gs);confirmed+=len(guard.events)
                assert sc[0]==2*inject
                actions+=len(alg.repair.events);affected+=bool(alg.repair.events)
                full+=int(ns[0]==0);worse+=int(ns[1]<sc[1]);better+=int(ns[1]>sc[1])
                control.append(sc);cand.append(ns)
                details.append(dict(noise_m=sigma,inject=int(inject),seed=seed,exchange_frame=event if inject else '',
                      scene_sha256=hashlib.sha256(scene.tobytes()).hexdigest(),original_switches=sc[0],
                      repaired_switches=ns[0],original_id_matches=sc[1],repaired_id_matches=ns[1],
                      confirmed_changes=gs[0],confirmed_id_matches=gs[1],confirmed_events=str(guard.events),observations=sc[2],proposals=str(alg.repair.events)))
            def totals(vals):
                s,tp,n=np.sum(vals,axis=0)
                return int(s),round(float(100*tp/n),3)
            a,b=totals(control);c,d=totals(cand);e,f=totals(safe)
            row=dict(noise_m=sigma,exchange=int(inject),scenes=count,acted_scenes=affected,events=actions,
                 base_changes=a,repair_changes=c,base_identity_pct=b,repair_identity_pct=d,better=better,worse=worse,no_changes=full,confirmed=confirmed,confirmed_changes=e,confirmed_identity_pct=f,confirmed_better=sum(x[1]>y[1] for x,y in zip(safe,control)),confirmed_worse=sum(x[1]<y[1] for x,y in zip(safe,control)))
            print(row,flush=True);summary.append(row)
    for name,rows in [('synthetic_summary',summary),('synthetic_trials',details)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    # Fixed follow-up by default. A second run with --dev reproduces the pilot scenes.
    d=Path(__file__).resolve().parent
    if '--dev' in sys.argv:
        d=d/'dev';d.mkdir(exist_ok=True);run(d,start=4310)
    else:run(d)
PYCODE
if [ "$mode" = synthetic ]; then
  python3 -u "$dst/stress.py" --dev
  python3 -u "$dst/stress.py"
  echo "Saved $dst/synthetic_summary.csv and $dst/dev/synthetic_summary.csv"
  exit 0
fi
cat > "$dst/resume.sh" <<'SH'
#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already active. Check with tail -n 20 $d/run.log"; exit 1; }
touch "$d/run.log"
nohup .venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "P1a section 9 | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 12 $d/run.log"
echo "Summary: cat $d/summary.txt"
echo "If interrupted, restart the read-only scan with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
SH
bash "$dst/resume.sh"
)
