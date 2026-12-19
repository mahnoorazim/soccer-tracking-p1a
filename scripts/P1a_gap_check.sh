(
set -eu
umask 077
cd "$HOME/soccer_tracking"
test -x .venv/bin/python || { echo "Missing VM environment"; exit 1; }
src="$PWD/results/section9_ggSGevNW"
test -s "$src/validation_interventions.csv" || { echo "Missing Section 9 results at $src"; exit 1; }
dst=$(mktemp -d "$PWD/results/p1a_gaps_XXXXXXXX")
echo "Output $dst"
cp "$src/crossing.py" "$dst/"
(cd "$dst" && echo "5a238d40d600937b7cba4736471c6ab7b8df9a8514cfd9bd36c0416fd40037a1  crossing.py" | sha256sum --check --status -) || { echo "Source changed: crossing.py"; exit 1; }
cp "$src/link.py" "$dst/"
(cd "$dst" && echo "1b5efb04d70a6c67f577b06db42e839fa58af99fad7751411666a5408f1e48b6  link.py" | sha256sum --check --status -) || { echo "Source changed: link.py"; exit 1; }
cp "$src/continuity.py" "$dst/"
(cd "$dst" && echo "108c6620e17ee690e8edb119f685db17862cc3fed2813c4bb1ae75f0779f792f  continuity.py" | sha256sum --check --status -) || { echo "Source changed: continuity.py"; exit 1; }
cp "$src/stress.py" "$dst/"
(cd "$dst" && echo "87de63febf573509bc3460a70efd37dd98186f6f7e60fde6d3e725de2ad6bf06  stress.py" | sha256sum --check --status -) || { echo "Source changed: stress.py"; exit 1; }
cat > "$dst/frag.py" <<'PYDATA'
"""A provisional causal re-linking rule. It never creates or moves observations."""
from collections import Counter,deque
import math
import numpy as np

class Gap:
    def __init__(self):
        self.epoch=None
        self.n=Counter()
        self.actions=[]
        self.conflicts=[]
    def step(self,i,epoch,rows):
        if self.epoch!=epoch:
            self.epoch=epoch
            self.history={}
            self.seen=set()
            self.alias={}
            self.used=set()
        live={x['id'] for x in rows}
        if len(live)!=len(rows):raise ValueError('duplicate input')
        # The original ID always has priority if it returns, even after a long gap.
        for a,b in list(self.alias.items()):
            if b in live:
                self.conflicts.append((i,epoch,a,b,a in live))
                del self.alias[a]
        self.history={a:h for a,h in self.history.items() if i-h[-1][0]<=50}
        new=[p for p in rows if p['cls']==2 and p['id'] not in self.seen]
        self.n['starts']+=len(new)
        edges=[]
        if new:
            for old,h in self.history.items():
                if old in live or old in self.used or len(h)<6:continue
                step=i-h[-1][0]
                if not 2<=step<=50:continue
                xy=np.array([v[1] for v in h])
                if not np.isfinite(xy).all():continue
                p0=xy[:3].mean(axis=0);p1=xy[-3:].mean(axis=0)
                v=(p1-p0)/(len(h)-3)
                if np.linalg.norm(v)*25>8.5:continue
                target=p1+v*(step+1)
                last_team=h[-1][2]
                for p in new:
                    pos=np.asarray(p['xy'],float)
                    if not np.isfinite(pos).all():continue
                    d=float(np.linalg.norm(pos-target))
                    # Include alternatives beyond the gate for the uniqueness check.
                    if d>1.8+1.5*step/25:continue
                    self.n['near_pairs']+=1
                    team=p.get('team')
                    if last_team is None or team is None or team!=last_team:
                        self.n['team_reject']+=1;continue
                    edges.append((d,old,p['id'],step))
        for d,old,raw,step in edges:
            if d>.8+1.5*step/25:continue
            if any((b==old or a==raw) and (b,a)!=(old,raw) and cost<d+1.0 for cost,b,a,_ in edges):
                self.n['ambiguous']+=1;continue
            if old in self.used or raw in self.used:raise ValueError('non-unique join')
            self.used.update((old,raw))
            self.alias[raw]=old
            self.actions.append((i,epoch,old,raw,step-1,round(d,4)))
        out=[]
        for p in rows:
            r=p['id']
            if p['cls']==2:
                h=self.history.setdefault(r,deque(maxlen=10))
                if h and h[-1][0]!=i-1:h.clear()
                h.append((i,p['xy'],p.get('team')))
            else:self.history.pop(r,None)
            out.append(dict(p,id=self.alias.get(r,r)))
        self.seen.update(live)
        if len({p['id'] for p in out})!=len(rows):raise ValueError('duplicate gap ID')
        return out
PYDATA
cat > "$dst/guard.py" <<'PYDATA'
"""A causal filter only for re-used Combo IDs with a new underlying image ID.
No rewriting of past frames. Promotes a split only on the third consecutive conflict.
"""
from collections import deque,Counter

class TeamGuard:
    def __init__(self):
        self.epoch=None
        self.events=[]
        self.n=Counter()
    def step(self,t,epoch,base,raw):
        if self.epoch!=epoch:
            self.epoch=epoch;self.last={};self.pending={};self.alias={};self.fresh=0
        if len(base)!=len(raw):raise ValueError('Image ID mismatch')
        out=[]
        for p,r in zip(base,raw):
            k=p['id'];team=p.get('team')
            if k<=0:raise ValueError('Expected positive input ID')
            known=team in ('left','right') and p['cls']==2
            prior=self.last.get(k)
            if prior is None or prior[1]!=r or prior[0]!=t-1:
                self.pending.pop(k,None)
                if prior is not None and prior[1]!=r and 2<=t-prior[0]<=25:
                    self.n['new_raw_after_gap']+=1
                    if prior[3]>=5 and known:
                        self.n['stable_and_known']+=1
                        if prior[2]!=team:
                            self.n['opposite_at_return']+=1
                            self.pending[k]=(prior[0],prior[1],team)
                run=int(known)
            elif known and prior[2]==team:
                run=prior[3]+1
            else:
                self.pending.pop(k,None)
                run=int(known)
            if k in self.pending and run==3:
                start,old,opp=self.pending.pop(k)
                if opp!=team:raise ValueError('Team changed')
                self.fresh-=1
                self.alias[k]=self.fresh
                self.events.append((t,epoch,k,old,r,t-2-start-1))
            self.last[k]=(t,r,team,run)
            out.append(dict(p,id=self.alias.get(k,k)))
        if len(set(p['id'] for p in out))!=len(base):raise ValueError('Duplicate output ID')
        return out
PYDATA
cat > "$dst/control.py" <<'PYDATA'
"""Truth-first return and replacement controls with identical random draws across conditions."""
from stress import Pair
from frag import Gap
import numpy as np
from collections import Counter

def simulate(seed,gap,case):
    # Reference identities exist before either measurement stream. Team and raw tracker IDs are observed.
    rng=np.random.default_rng(seed)
    start=14;ret=start+gap
    t=np.arange(ret+5)
    vel=rng.uniform(1,5)
    xy=np.zeros((len(t),7,2),float)
    xy[:,0,0]=(t-start)*vel/25.
    xy[:,0,1]=0.4*np.sin(t/25)
    for k in range(1,7):
        xy[:,k]=[(-1)**k*14,(k-3)*5]+t[:,None]*rng.uniform(-.04,.04,2)
    # The old player leaves. A new one approaches out of view in the replacement conditions.
    true_id=np.zeros(len(t),int)
    if case!='return':
        true_id[ret:]=7
        if case=='offset':xy[ret:,0,1]+=1.5
    team_changed=(case=='opponent')
    screen=xy*[19,15]+[960,545]+rng.normal(0,2,xy.shape)
    screen[:,:,0]+=t[:,None]*1.7
    pitch=xy+rng.normal(0,.18,xy.shape)+rng.normal(0,.06,(len(t),1,2))
    pair=Pair();gaprule=Gap()
    history=[]
    for i in t:
        if start<=i<ret:
            # Simulate a single missing player while keeping the camera and the others in motion.
            order=rng.permutation(np.arange(1,7))
        else:order=rng.permutation(7)
        frame=[]
        for k in order:
            x,y=screen[i,k]
            frame.append(dict(id=int(k+10 if k or i<ret else 100),cls=2,team='right' if k>3 or (k==0 and i>=ret and team_changed) else 'left',box=[x-16,y-70,x+16,y],xy=pitch[i,k].tolist()))
        base,_=pair.step(int(i),0,frame)
        alt=gaprule.step(int(i),0,base)
        if i==start-1 or i==ret:
            j=list(order).index(0)
            history.append((true_id[i],base[j]['id'],alt[j]['id']))
    return tuple(int(a==b) for a,b in zip(*history))

def run(reps=32):
    rows=[]
    for gap in (4,16,30,45,55):
        counts=Counter()
        for seed in range(50181,50181+reps):
            for case in ('return','opponent','offset'):
                same,b,a=simulate(seed,gap,case)
                assert same==int(case=='return')
                counts[(case,0)]+=b;counts[(case,1)]+=a
        rows.append(dict(missing=gap,trials=reps,**{case+'_'+m:counts[case,j] for case in ('return','opponent','offset') for j,m in enumerate(['combo','gap'])}))
        print(rows[-1],flush=True)
    return rows
if __name__=='__main__':run()
PYDATA
cat > "$dst/verify_guard.py" <<'PYDATA'
"""Truth-first return and replacement controls with identical random draws across conditions."""
from stress import Pair
from guard import TeamGuard
import numpy as np
from collections import Counter

def simulate(seed,gap,case):
    # Reference identities exist before either measurement stream. Team and raw tracker IDs are observed.
    rng=np.random.default_rng(seed)
    start=14;ret=start+gap
    t=np.arange(ret+5)
    vel=rng.uniform(1,5)
    xy=np.zeros((len(t),7,2),float)
    xy[:,0,0]=(t-start)*vel/25.
    xy[:,0,1]=0.4*np.sin(t/25)
    for k in range(1,7):
        xy[:,k]=[(-1)**k*14,(k-3)*5]+t[:,None]*rng.uniform(-.04,.04,2)
    # The old player leaves. A new one approaches out of view in the replacement conditions.
    true_id=np.zeros(len(t),int)
    if case in ('opponent','offset'):
        true_id[ret:]=7
        if case=='offset':xy[ret:,0,1]+=1.5
    flip_for=dict(opponent=10000,glitch=1,bias=10000).get(case,0)
    screen=xy*[19,15]+[960,545]+rng.normal(0,2,xy.shape)
    screen[:,:,0]+=t[:,None]*1.7
    pitch=xy+rng.normal(0,.18,xy.shape)+rng.normal(0,.06,(len(t),1,2))
    pair=Pair();rule=TeamGuard()
    history=[]
    for i in t:
        if start<=i<ret:
            # Simulate a single missing player while keeping the camera and the others in motion.
            order=rng.permutation(np.arange(1,7))
        else:order=rng.permutation(7)
        frame=[]
        for k in order:
            x,y=screen[i,k]
            frame.append(dict(id=int(k+10 if k or i<ret else 100),cls=2,team='right' if k>3 or (k==0 and ret<=i<ret+flip_for) else 'left',box=[x-16,y-70,x+16,y],xy=pitch[i,k].tolist()))
        base,_=pair.step(int(i),0,frame)
        alt=rule.step(int(i),0,base,[p["id"] for p in frame])
        if i==start-1 or i==ret+4:
            j=list(order).index(0)
            history.append((true_id[i],base[j]['id'],alt[j]['id']))
    return tuple(int(a==b) for a,b in zip(*history))

def run(reps=64):
    rows=[]
    for gap in (4,16,30):
        counts=Counter()
        for seed in range(70181,70181+reps):
            for case in ('return','opponent','offset','glitch','bias'):
                same,b,a=simulate(seed,gap,case)
                assert same==int(case not in ('opponent','offset'))
                counts[(case,0)]+=b;counts[(case,1)]+=a
        rows.append(dict(missing=gap,trials=reps,**{case+'_'+m:counts[case,j] for case in ('return','opponent','offset','glitch','bias') for j,m in enumerate(['combo','guard'])}))
        print(rows[-1],flush=True)
    return rows
if __name__=='__main__':run()
PYDATA
cat > "$dst/trace_crossing.py" <<'PYDATA'
from collections import Counter
stages=['six_shared_frames', 'sufficient_history_frames', 'possible_pairs', 'reciprocal', 'both_large_errors', 'both_small_alternatives', 'improvement_margin', 'close_before', 'unique']
"""Conservative, causal correction for a reciprocal ID exchange after linking."""
from collections import deque
import numpy as np

class Crossing:
    """Input IDs are already unique within a frame. Only the ID field is updated.
    A correction is persistent and bijective within the shot. No interpolation.
    """
    def __init__(self):
        self.epoch=None
        self.events=[];self.counts=Counter()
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
            self.counts['six_shared_frames']+=1
            drift=np.median([pos[k]-self.hist[k][-1][1] for k in kept],axis=0)
            good=[k for k in kept if typ[k]==2 and len(self.hist[k])==5 and
                  all(kls==2 for _,_,kls in self.hist[k]) and self.cool.get(k,-100)<t]
            if len(good)>=2 and np.linalg.norm(drift)<.70:
                self.counts['sufficient_history_frames']+=1
                self.counts['possible_pairs']+=len(good)*(len(good)-1)//2
                old=np.array([[a[1] for a in self.hist[k]] for k in good])
                # Fit a five-frame local linear trajectory, predicting one step ahead.
                forecast=np.einsum('ijc,j->ic',old,[-.4,-.1,.2,.5,.8])+drift
                now=np.array([pos[k] for k in good])
                e=np.linalg.norm(forecast[:,None,:]-now[None,:,:],axis=2)
                near=e.argmin(axis=1)
                for a,b in enumerate(near):
                    if a>=b or near[b]!=a:continue
                    self.counts['reciprocal']+=1
                    if min(e[a,a],e[b,b])<.85 :continue
                    self.counts['both_large_errors']+=1
                    if max(e[a,b],e[b,a])>.50:continue
                    self.counts['both_small_alternatives']+=1
                    if min(e[a,a]-e[a,b],e[b,b]-e[b,a])<.65:continue
                    self.counts['improvement_margin']+=1
                    if np.linalg.norm(old[a,-1]-old[b,-1])>3:continue
                    self.counts['close_before']+=1
                    if min(np.partition(e[a],1)[1]-e[a,b],np.partition(e[b],1)[1]-e[b,a])<.4:continue
                    self.counts['unique']+=1
                    ka,kb=good[a],good[b]
                    self.perm[pid[ka]]=kb;self.perm[pid[kb]]=ka
                    self.cool[ka]=self.cool[kb]=t+5
                    self.events.append([int(t),int(epoch),int(pid[ka]),int(pid[kb])])
        out=[dict(p,id=self.perm.get(p['id'],p['id'])) for p in people]
        if len(set(p['id'] for p in out))!=len(out):raise ValueError("Duplicate output ID")
        for p in out:
            self.hist.setdefault(p['id'],deque(maxlen=5)).append((t,np.asarray(p['xy'],float),p['cls']))
        return out
PYDATA
cat > "$dst/study.py" <<'PYDATA'
"""Read the 11 validation streams only. No image, reference, annotation or test stream."""
from pathlib import Path
from collections import Counter
import json,csv,hashlib,traceback,time
import numpy as np
from stress import Pair
from guard import TeamGuard
from frag import Gap
import trace_crossing
out=Path(__file__).resolve().parent
root=Path.cwd()/'results'
gs=root/'frozen_gsr_V8T97i35'
extra=root/'p1a_exit_qFeAm3aK'/'base'
src=root/'section9_ggSGevNW'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(v,m):
    if not v:raise ValueError(m)
def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(n,rows):
    if not rows:return
    p=out/n
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def limits(clip,clock,players):
    # Count in the same 1s EMISSION bins as the frozen results. Hypothetical
    # ceilings hold the time stamps fixed and never credit an actual output.
    b={}; reasons=Counter(); rec=[]
    for j in range(30):
        b[j]=Counter()
    firstmap=False
    for i,(s,pg) in enumerate(zip(clock,players)):
        sec=int(float(s['output_s']))
        mapped=int(s['mapped']);live=s['state']=='live'
        if int(s['reset']) or not live:firstmap=False
        if mapped:firstmap=True
        if sec>=30:continue
        n=b[sec]
        if float(s['latency_ms'])>2000:k='late'
        elif pg==1:k='pg'
        elif not live:k='gate'
        elif int(s['skip']):k='skip'
        elif not int(s['raw_boxes']):k='empty'
        elif not int(s['boxes']):k='filtered' if mapped else 'filter_and_map'
        elif not mapped:k=('no_map_warmup' if not firstmap else 'no_map_lost') if pg==0 else 'no_pg_box'
        else:k='other_no_pg'
        n[k]+=1
    for j,n in b.items():
        z=n['pg'];a=n['no_map_warmup']+n['no_map_lost'];f=n['filtered']
        if z<10:reasons.update(n)
        rec.append(dict(clip=clip,second=j,actual=z,map_ceiling=z+a,filter_ceiling=z+f,both_ceiling=z+a+f+n['filter_and_map']))
    return rec,reasons
def main():
    clips=[(gs,'SNGS-'+c) for c in ['021','039','078','022','040']]+[(extra,'SNGS-'+c) for c in ['024','025','042','043','080','081']]
    ref={r['clip']:r for r in table(src/'validation_interventions.csv')}
    check(set(ref)=={c for d,c in clips},'Unexpected validation clips')
    rows=[];secs=[];miss=Counter();stages=Counter();events=[];group=Counter();gcounts=Counter();guards=Counter()
    for d,c in clips:
        print('Checking',c,flush=True)
        expected=ref[c];stream=d/(c+'.jsonl');clock=table(d/(c+'.csv'))
        check(sha(stream)==expected['input_sha256'] and len(clock)==750,'Source changed '+c)
        pair=Pair();trace=trace_crossing.Crossing();guard=TeamGuard();gap=Gap()
        pg=[];n=0;last=-1
        with stream.open() as f:
            for i,line in enumerate(f):
                rec=json.loads(line);s=clock[i]
                check(i==rec['frame0']==int(s['frame0']) and rec['wall_time_unix_ns']==int(s['wall_time_unix_ns']),c+' timing')
                end=float(s['output_s']);lag=float(s['latency_ms'])
                check(end>=last and 0<=lag and abs(1000*(end-i/25)-lag)<.02,'Timing mismatch')
                last=end
                pts=[{k:p[k] for k in ('id','xy','team','cls','box')} for p in rec['tracks']]
                e=rec['epoch'];base,_=pair.step(i,e,pts)
                check(len(pts)==int(s['boxes']) and len(base)==int(s['positions']),'Position count mismatch')
                trace.step(i,e,base)
                a=gap.step(i,e,base)
                b=guard.step(i,e,base,[p['id'] for p in pts if p['xy'] is not None])
                for variant in (a,b):
                    check(len(variant)==len(base) and all(all(x[k]==y[k] for k in ('xy','box','team','cls')) for x,y in zip(variant,base)),'Geometry changed')
                n+=len(base)
                pg.append(1 if any(p['cls'] in (1,2) for p in base) else 0 if any(p['cls'] in (1,2) for p in pts) else -1)
        check(len(pg)==750 and n==int(expected['positioned']),'Wrong clip count')
        check(trace.events==pair.repair.events and len(trace.events)==int(expected['proposals'])==0,'Old crossing result changed')
        stages.update(trace.counts)
        by,why=limits(c,clock,pg);secs.extend(by);miss.update(why)
        gcounts.update(gap.n);guards.update(guard.n)
        for i,e,old,new,missing,distance in gap.actions:
            group['1-11' if missing<=11 else '12-24' if missing<25 else '25-49']+=1
            events.append(dict(clip=c,kind='gap',frame=i,epoch=e,prior=old,next_id=new,absent_frames=missing))
        for i,e,combo,old,new,missing in guard.events:
            events.append(dict(clip=c,kind='split_raw',frame=i,epoch=e,prior=old,next_id=new,absent_frames=missing))
        rows.append(dict(clip=c,positioned=n,good_seconds=sum(s['actual']>=10 for s in by),gap_joins=len(gap.actions),
            old_return=len(gap.conflicts),coexist=sum(int(f[-1]) for f in gap.conflicts),guard_splits=len(guard.events),timing_hash=sha(d/(c+'.csv')),input_hash=sha(stream)))
    check(sum(r['positioned'] for r in rows)==124797 and len(secs)==330,'Different baseline')
    save('per_clip.csv',rows);save('per_second.csv',secs);save('events.csv',events)
    save('crossing.csv',[dict(stage=k,count=stages[k]) for k in trace_crossing.stages])
    totals={k:sum(r[k] for r in rows) for k in ['gap_joins','old_return','coexist','guard_splits']}
    q={key:sum(s[key]>=10 for s in secs) for key in ('actual','map_ceiling','filter_ceiling','both_ceiling')}
    lines=['=== P1A GAP SUMMARY ===','11 validation clips | 8250 frames | 124797 positioned observations | no labels',
      'Crossing | eligible frames and surviving pairs at each condition',str({k:stages[k] for k in trace_crossing.stages}),
      'PG seconds with 10+ emissions by 2s out of 330 | observed and optimistic ceilings',str(q),
      'Emission reasons in seconds below 10 | '+str(dict(miss)),
      'Map ceiling assumes every missing map yields a PG position where PG boxes survived.',
      'Filter ceiling assumes every rejected nonempty detection set with a map yields a PG position.',
      'Both includes simultaneous failures. Frozen timing, no added processing cost or accuracy claim.',
      'Two ID rules tested separately on Combo outputs',str(totals),
      'Gap joins by absent frames '+str(dict(group)),'Gap candidates '+str(dict(gcounts)),'Team evidence '+str(dict(guards)),
      'Old return = previously joined ID reappeared. Coexist = both seen on its return frame.',
      'ID changes are interventions only. Geometry and observations unchanged. No new live timings.',
      'Saved '+str(out)]
    s='\n'.join(lines)+'\n';(out/'summary.txt').write_text(s);print(s,flush=True)
if __name__=='__main__':main()
PYDATA
cat > "$dst/resume.sh" <<'SH'
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Running already. See $d/run.log"; exit 1; }
nohup .venv/bin/python -u "$d/study.py" > "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "PID $pid | Ctrl+C stops viewing only | tail -n 20 $d/run.log"
tail -n 4 -f --pid="$pid" "$d/run.log"
wait "$pid"
SH
bash "$dst/resume.sh"
)
