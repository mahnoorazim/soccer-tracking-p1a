(
set -eu
umask 077
cd "$HOME/soccer_tracking"
test -x .venv/bin/python && test -s results/p1a_map_WOFAwLw1/settings.json || { echo "Missing environment or saved run"; exit 1; }
dest=$(mktemp -d "$PWD/results/p1a_roles_XXXXXXXX")
echo "Output $dest"
cat > "$dest/adapt.py" <<'ROLEFILE'
"""Translate an existing formation only after sustained spatial evidence. Causal."""
import numpy as np
from roles import Slots,SHAPE,GATE,assign,usable

class Shift:
    def __init__(self):
        self.base=Slots()
        self.events=[]
        self.pending={}
        self.last={}
    def step(self,i,tracks):
        for side,sign in [('left',1),('right',-1)]:
            players=[p for p in tracks if p['cls']==2 and p['team_history']==side and usable(p)]
            ok=6<=len(players)<=10 and i-self.last.get(side,-100)>25
            if ok:
                x=sign*np.array([p['xy'] for p in players],float)
                ok=np.ptp(x[:,0])>=13 and np.ptp(x[:,1])>=18
            if not ok:
                self.pending.pop(side,None);continue
            # A team can be partially out of view. Retain the current centre
            # unless the proposed translation explains at least two more players.
            c=self.base.center[side]
            def score(centre):
                d=np.linalg.norm(x[:,None]-(SHAPE+centre)[None],axis=2)
                pairs=assign(d,0)
                cost=sum(d[j,k] for j,k in pairs)+GATE*(len(x)-len(pairs))
                return pairs,cost
            cur,loss=score(c)
            if len(cur)>len(x)-2:
                self.pending.pop(side,None);continue
            prop=np.clip(x.mean(axis=0)-SHAPE.mean(axis=0),[-30,-13],[30,13])
            for _ in range(2):
                pairs,_=score(prop)
                if len(pairs)<5:break
                prop=np.clip(np.median([x[j]-SHAPE[k] for j,k in pairs],axis=0),[-30,-13],[30,13])
            pairs,loss2=score(prop)
            if len(pairs)<max(5,len(cur)+2) or loss-loss2<2*len(x) or np.linalg.norm(prop-c)>32:
                self.pending.pop(side,None);continue
            q=self.pending.setdefault(side,[])
            if q and np.linalg.norm(prop-np.median(q,axis=0))>4:q.clear()
            q.append(prop)
            if len(q)<5:continue
            proposal=np.median(q,axis=0)
            final,loss3=score(proposal)
            if len(final)>=max(5,len(cur)+2) and loss-loss3>=2*len(x):
                self.events.append((i,side,len(cur),len(final),round(float(np.linalg.norm(proposal-c)),3)))
                self.base.center[side]=proposal
                self.last[side]=i
            q.clear()
        return self.base.step(i,tracks)
ROLEFILE
cat > "$dest/control.py" <<'ROLEFILE'
"""Synthetic role check. Latent lineup and role identities are set before noisy measurements.
Use this only as a controlled engineering test, never as match accuracy.
"""
from adapt import Shift
from roles import Slots
import numpy as np
def scene(seed,case):
    rng=np.random.default_rng(seed)
    # Deliberately not the model's template. Anonymous defender, midfielder and forward slots.
    initial=np.array([[-15,-19],[-18,-6],[-18,6],[-15,19],[2,-21],[0,-6],[0,6],[2,21],[16,-6],[16,6]],float)
    n=30
    ids=rng.permutation(np.arange(1,11))
    shift={'home':-14,'high':13,'cropped':-14,'mixed':5,'high_crop':13,'narrow':10,'wrong_team':13}[case]
    c=np.array([shift,rng.uniform(-5,5)])
    latent=initial*[rng.uniform(.85,1.12),rng.uniform(.8,1.12)]+rng.normal(0,1.7,(10,2))+c
    if case=='mixed':latent[:,0]+=rng.normal(0,5,10)
    if case=='narrow':latent=(latent-c)*[.65,.5]+c
    v=rng.uniform(-.09,.09,(10,2))
    order=np.arange(10)
    labels=['LB','LCB','RCB','RB','LM','LCM','RCM','RM','LF','RF']
    for t in range(n):
        truths=latent+t*v
        observed=truths+rng.normal(0,.45,(10,2))
        available=np.ones(10,bool)
        if case=='cropped':available=truths[:,0]>=np.partition(truths[:,0],4)[4]
        if case=='high_crop':available=truths[:,0]<=np.partition(truths[:,0],5)[5]
        if case=='mixed':available=rng.random(10)>.16
        inds=rng.permutation(order[available])
        players=[dict(id=int(ids[k]),cls=2,xy=observed[k].tolist(),team_history='left') for k in inds]
        if case=='wrong_team':
            for p,k in zip(players,inds):
                if k in (3,4):p['team_history']='right'
        yield players,[labels[k] if p['team_history']=='left' else 'incorrect_team' for k,p in zip(inds,players)]
def simulate(n=24,start=21500):
    rows=[]
    for case in ['home','high','cropped','mixed','high_crop','narrow','wrong_team']:
        total=0;assigned=np.zeros(2,int);correct=np.zeros(2,int);events=0
        for seed in range(start,start+n):
            policies=[Slots(),Shift()]
            for i,(ps,y) in enumerate(scene(seed,case)):
                total+=len(ps)
                for j,policy in enumerate(policies):
                    z=policy.step(i,ps)
                    assigned[j]+=sum(p['stable'] is not None for p in z)
                    correct[j]+=sum(p['stable']==ref for p,ref in zip(z,y))
            events+=len(policies[1].events)
        rows.append(dict(scene=case,trials=n,visible=total,baseline_assigned=int(assigned[0]),shift_assigned=int(assigned[1]),
                base_correct_all=round(100*int(correct[0])/total,2),shift_correct_all=round(100*int(correct[1])/total,2),shifts=events))
    return rows
if __name__=='__main__':
    for row in simulate():print(row)
ROLEFILE
cat > "$dest/study.py" <<'ROLEFILE'
"""P1a role availability study. Only saved predictions and clock logs from 11 validation clips."""
from pathlib import Path
import json,sys,shutil,hashlib,csv,time
from collections import Counter
import numpy as np
out=Path(__file__).resolve().parent
src=Path.cwd()/'results/p1a_map_WOFAwLw1'
clips=['SNGS-'+s for s in ('021','039','078','022','040','024','025','042','043','080','081')]
keys=['pg','team','inside','cap','base','shift']
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
    if not rows:return
    p=out/(name+'.csv');t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    t.replace(p)
def vec(a):return '/'.join(str(int(v)) for v in a)
def people(r,arm):
    # Preserve original ordering and underlying image ID. No access to reference annotations.
    if arm=='base50':
        q=r['tracks'];key='id'
    else:q=r['alternatives'][arm];key='raw_id'
    return [dict(id=p[key],cls=p['cls'],team_history=p['team'],xy=p['xy']) for p in q if p['cls'] in (1,2) and p['xy'] is not None], [p['role_slot'] for p in q if p['cls'] in (1,2) and p['xy'] is not None]
def counts(fr,old,new):
    team=[p for p in fr if p['team_history'] in ('left','right')]
    usable=[p for p in team if roles.usable(p)]
    groups=Counter((p['team_history'],p['cls']) for p in usable)
    cap=sum(min(n,1 if k==1 else 10) for (s,k),n in groups.items())
    b=sum(p['stable'] is not None for p in old)
    a=sum(p['stable'] is not None for p in new)
    check(max(a,b)<=cap,'More slots than eligible observations')
    return [len(fr),len(team),len(usable),cap,b,a]
def reason(p,model):
    if p['stable'] is not None:return 'assigned'
    side=p['team_history']
    if side is None:return 'no_team'
    if not roles.usable(p):return 'outside_bounds'
    if p['cls']==1:return 'extra_keeper'
    loc=(1 if side=='left' else -1)*np.array(p['xy'])
    d=np.linalg.norm(loc-roles.SHAPE-model.center[side],axis=1)
    if min(d)>roles.GATE:return 'outside_18m'
    return 'slot_competition'
def replay(c,arm,log,timing):
    from adapt import Shift
    old=roles.Slots();new=Shift()
    ev=[];dt=[];losses=Counter();tot=Counter();prior={}
    h=np.zeros((30,2,len(keys)),int)
    misses=[Counter() for _ in range(30)]
    costs=[[],[]];epoch=None;seen=False
    for i,(r,t) in enumerate(zip(log,timing)):
        end=float(t['output_s']);s=int(end);lag=float(t['latency_ms'])
        check(r['frame0']==int(t['frame0'])==i and int(t['wall_time_unix_ns'])==r['wall_time_unix_ns'],'Record alignment')
        check(0<=lag<=250 and abs(1000*(end-i/25)-lag)<.02,'Timing')
        if r['epoch']!=epoch or r['reset']:
            epoch=r['epoch'];old=roles.Slots();new=Shift();prior={}
        fr,saved=people(r,arm)
        check(len({p['id'] for p in fr})==len(fr),'Duplicate ID')
        base=old.step(i,fr)
        check([p['stable'] for p in base]==saved,f'Baseline disagrees {c} {arm} {i}')
        n=len(new.events)
        start=time.perf_counter_ns();shift=new.step(i,fr);dt.append((time.perf_counter_ns()-start)*1e-6)
        for frame,side,a,b,d in new.events[n:]:
            ev.append(dict(clip=c,arm=arm,frame0=frame,team=side,before=a,after=b,centre_shift_m=d))
        for variant in [base,shift]:
            pairs=[(p['team_history'],p['stable']) for p in variant if p['stable'] is not None]
            check(len(set(pairs))==len(pairs),'Repeated slot')
        numbers=np.asarray(counts(fr,base,shift))
        if s<30:
            h[s,0]+=numbers>=1;h[s,1]+=numbers>=10
            if not numbers[-2]:
                kind='empty' if not numbers[0] else 'team' if not numbers[1] else 'bounds' if not numbers[2] else 'distance'
                misses[s][kind]+=1
        for j,v in enumerate((base,shift)):
            costs[j].extend(p['stable_m'] for p in v if p['stable_m'] is not None)
        curr={}
        for p,q in zip(base,shift):
            losses[reason(p,old)]+=1
            if p['cls']!=2 or p['stable'] is None or q['stable'] is None:continue
            key=(p['id'],p['team_history'])
            curr[key]=(p['stable'],q['stable'])
            if key in prior:
                tot['links']+=1
                tot['base_changes']+=prior[key][0]!=p['stable']
                tot['shift_changes']+=prior[key][1]!=q['stable']
        prior=curr
    seconds=[]
    for s in range(30):
        seconds.append(dict(arm=arm,clip=c,sec=s,**{key+tag:int(h[s,k,v]) for k,tag in enumerate(['1','10']) for v,key in enumerate(keys)},
            **{'no_slot_'+key:misses[s][key] for key in ['empty','team','bounds','distance']}))
    return dict(seconds=seconds,h=h,costs=costs,events=ev,loss=losses,tot=tot,ms=dt)
def rate(a,b):return round(100*a/b,3) if b else 'NA'
def pooled(arm,items,strict=True):
    h=np.concatenate([x['h'] for x in items],axis=0);count=(h>=10).sum(axis=0)
    rows=[r for item in items for r in item['seconds']]
    if strict:
        a,b,c,d,e=([323,322,318,286,138] if arm=='base50' else [330,329,325,291,138])
        check([count[0,0],count[0,1],count[0,4],count[1,0],count[1,4]]==[a,b,c,d,e],'Coverage changed for '+arm)
    events=[r for item in items for r in item['events']]
    ctr=sum((x['tot'] for x in items),Counter())
    loss=sum((x['loss'] for x in items),Counter())
    stages=['assigned','no_team','outside_bounds','extra_keeper','outside_18m','slot_competition']
    cost=[np.array([d for item in items for d in item['costs'][j]]) for j in (0,1)]
    times=np.concatenate([x['ms'] for x in items])
    save(arm+'_seconds',rows);save(arm+'_shifts',events)
    fail=[q for q in rows if q['pg1']>=10 and q['base1']<10]
    col=['clip','sec','pg1','team1','inside1','base1','shift1','no_slot_empty','no_slot_team','no_slot_bounds','no_slot_distance']
    lines=[arm+' | seconds reaching 10 emissions | PG / team / inside / capacity / base / shifted',
           '>=1 per emission  '+vec(count[0]),'>=10 per emission '+vec(count[1])]
    for j in (0,1):
        b=h[:,j,4]>=10;a=h[:,j,5]>=10
        lines.append('Requirement %d | gained %d | lost %d'%([1,10][j],(a&~b).sum(),(b&~a).sum()))
    lines+=['Baseline PG observations '+str({k:int(loss[k]) for k in stages}),
            'Shifts '+str(len(events))+' | clips affected '+str(len({r['clip'] for r in events})),
            'Common adjacent links '+str(ctr['links'])+' | changes per 100 base/shift '+str([rate(ctr[k],ctr['links']) for k in ['base_changes','shift_changes']]),
            'Outfield slots assigned base/shift '+str([len(v) for v in cost])+' | median template distance m '+str([round(float(np.median(v)),3) if len(v) else 'NA' for v in cost]),
            'Shifted slot computation alone p95 ms '+str(round(float(np.percentile(times,95)),3))]
    if arm=='base50':
        lines.append(','.join(col));lines.extend(','.join(str(q[k]) for k in col) for q in fail)
    return lines
def main():
    global roles
    meta=json.loads((src/'settings.json').read_text())
    check(set(meta['clips'])==set(clips) and meta['fps']==25,'Unexpected clips')
    check(sha(src/'roles.py')==meta['code']['roles.py'],'Slot source changed')
    shutil.copyfile(src/'roles.py',out/'roles.py')
    import roles,control
    check(roles.GATE==18. and len(roles.SHAPE)==10,'Slot policy changed')
    samples=control.simulate()
    save('controlled',samples)
    settings=dict(input=str(src),source_gpu=meta['gpu'],source_config=sha(src/'settings.json'),clips=clips,seed=21500,trials=24,
        design='Replay on saved times only. All PG image IDs, team and geometry fixed. 5-frame proposal persistence. No scored reference files or test set. Synthetic controls separate.',
        inputs={p.name:sha(p) for c in clips for p in [src/(c+'.csv'),src/(c+'.jsonl')]},code={p.name:sha(p) for p in out.glob('*.py')})
    (out/'settings.json').write_text(json.dumps(settings,indent=2))
    pool={k:[] for k in ('base50','guard250')};per=[]
    for j,c in enumerate(clips):
        print('[%d/11] %s'%(j+1,c),flush=True)
        with (src/(c+'.csv')).open() as f:t=list(csv.DictReader(f))
        with (src/(c+'.jsonl')).open() as f:log=[json.loads(s) for s in f]
        check(len(log)==len(t)==750,c+' incomplete')
        for arm in pool:
            q=replay(c,arm,log,t);pool[arm].append(q)
            n=(q['h']>=10).sum(axis=0)
            per.append(dict(clip=c,arm=arm,one_base=n[0,4],one_shift=n[0,5],ten_base=n[1,4],ten_shift=n[1,5],
                moves=len(q['events']),links=q['tot']['links'],changes_base=q['tot']['base_changes'],changes_shift=q['tot']['shift_changes'],
                **{k:q['loss'][k] for k in ['assigned','no_team','outside_bounds','extra_keeper','outside_18m','slot_competition']}))
    save('per_clip',per)
    lines=['=== P1A ROLE CHECK SUMMARY ===','11 validation clips | 330 s | '+str(meta['gpu'])+' | original 25 fps, 2s records | saved emission times',
           'Labels, test data and video untouched. PG = positioned players and keepers. Capacity caps each team at 10 outfield + 1 keeper.']
    for k in pool:lines+=pooled(k,pool[k])
    lines+=['Synthetic controls only | known team and slot correct / all visible, % | 24 simulated scenes per condition',
            'scene,base,shift']+[str(r['scene'])+','+str(r['base_correct_all'])+','+str(r['shift_correct_all']) for r in samples]
    lines+=['Real data measure availability, not tactical correctness. Changes use same raw ID and team, both methods assigned.',
            'The new rule is offline replay, with no new end-to-end latency claim.','Saved '+str(out)]
    s='\n'.join(lines)+'\n';(out/'summary.txt').write_text(s);print(s,flush=True)
if __name__=='__main__':main()
ROLEFILE
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running. See $d/run.log"; exit 1; }
touch "$d/run.log"
nohup .venv/bin/python -u "$d/study.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 39 $d/run.log"
echo "If interrupted, rerun with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
