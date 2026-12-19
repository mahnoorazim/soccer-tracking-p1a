"""Causal template choices on saved base50 tracks. No accuracy scoring on the clips."""
from pathlib import Path
import json,sys,shutil,hashlib,csv,time
from collections import Counter
import numpy as np
out=Path(__file__).resolve().parent
src=Path.cwd()/'results/p1a_map_WOFAwLw1'
clips=['SNGS-'+s for s in ('021','039','078','022','040','024','025','042','043','080','081')]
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
modes=['base','flip','pair']
def rate(a,b):return round(100*a/b,3) if b else 'NA'
def replay(c,log,timing):
    import paired
    # Only the flip sensitivity arm inverts the two outfield directions.
    counts=np.zeros((30,2,4),int)
    counters=Counter()
    dist=[[],[],[]]
    rows=[];prior={};epoch=None;elapsed=[]
    for i,(r,t) in enumerate(zip(log,timing)):
        end=float(t['output_s']);s=int(end);lag=float(t['latency_ms'])
        check(r['frame0']==int(t['frame0'])==i and int(t['wall_time_unix_ns'])==r['wall_time_unix_ns'],'Record alignment '+c)
        check(0<=lag<=250 and abs(1000*(end-i/25)-lag)<.02,'Timing '+c)
        if i==0 or r['epoch']!=epoch or r['reset']:
            epoch=r['epoch'];old=roles.Slots();flip=roles.Slots();new=paired.PairPlace();prior={}
        ps=[p for p in r['tracks'] if p['cls'] in (1,2) and p['xy'] is not None]
        fr=[dict(id=p['id'],cls=p['cls'],team_history=p['team'],xy=p['xy']) for p in ps]
        check(len({p['id'] for p in fr})==len(fr),'Duplicate ID')
        base=old.step(i,fr)
        check([p['stable'] for p in base]==[p['role_slot'] for p in ps],f'Baseline changed {c} {i}')
        rev=flip.step(i,paired.opposite(fr))
        n=new.moves
        start=time.perf_counter_ns()
        pair=new.step(i,fr)
        elapsed.append((time.perf_counter_ns()-start)*1e-6)
        counters['moves']+=new.moves-n
        groups=[[p['xy'][0] for p in fr if p['cls']==2 and roles.usable(p) and p['team_history']==side] for side in ('left','right')]
        direction='sparse';up=False
        if min(map(len,groups))>=4:
            l,rgt=map(np.median,groups)
            direction='reversed' if rgt-l < -5 else 'expected' if rgt-l > 5 else 'near'
            up=bool(min(l,rgt)>10 or max(l,rgt)<-10)
        counters[direction]+=1;counters['upfield']+=up
        numbers=[len(fr)]
        for j,(mode,variant,model) in enumerate(zip(modes,(base,rev,pair),(old,flip,new.slots))):
            check(len(variant)==len(fr),'Unexpected observation change')
            slots=[(p['team_history'],p['stable']) for p in variant if p['stable'] is not None]
            check(len(set(slots))==len(slots),'Repeated slot')
            numbers.append(len(slots))
            for p,q in zip(variant,ps):
                check(p['id']==q['id'] and p['xy']==q['xy'] and p['cls']==q['cls'],'Geometry/ID changed')
                if mode!='flip':check(p['team_history']==q['team'],'Team changed')
                if p['cls']!=2:continue
                key=reason(p,model)
                counters[mode+'_'+key]+=1
                if key=='outside_18m':counters[mode+'_'+direction+'_far']+=1;counters[mode+'_up_far']+=up
                if p['stable'] is not None:
                    check(0<=p['stable_m']<=18,'Distance violation')
                    dist[j].append(p['stable_m'])
        if s<30 and lag<=2000:
            counts[s,0]+=np.array(numbers)>=1
            counts[s,1]+=np.array(numbers)>=10
        curr={}
        for p,q in zip(base,pair):
            if p['cls']!=2 or p['stable'] is None or q['stable'] is None:continue
            key=p['id'],p['team_history']
            curr[key]=(p['stable'],q['stable'])
            if key in prior:
                counters['links']+=1
                counters['base_changes']+=prior[key][0]!=p['stable']
                counters['pair_changes']+=prior[key][1]!=q['stable']
        prior=curr
    for s in range(30):
        rows.append(dict(clip=c,second=s,**{name+str(k):int(counts[s,j,m]) for j,k in enumerate([1,10]) for m,name in enumerate(['pg']+modes)}))
    return counts,counters,dist,rows,elapsed
def main():
    global roles
    meta=json.loads((src/'settings.json').read_text())
    check(set(meta['clips'])==set(clips) and meta['fps']==25,'Unexpected clips')
    check(sha(src/'roles.py')==meta['code']['roles.py'],'Slot source changed')
    shutil.copyfile(src/'roles.py',out/'roles.py')
    import roles,sim
    check(roles.GATE==18. and len(roles.SHAPE)==10,'Slot policy changed')
    settings=dict(input=str(src),source_gpu=meta['gpu'],source_config=sha(src/'settings.json'),clips=clips,seed=31400,trials=16,
        design='All 11 validation clips, base50 observations and saved clocks. No labels or test files. Compare base to pair on identical observations, teams and 18 m gate. Outfield flip is sensitivity only. Never select a direction by clip. Synthetic controls separate.',
        inputs={p.name:sha(p) for c in clips for p in [src/(c+'.csv'),src/(c+'.jsonl')]},code={p.name:sha(p) for p in out.glob('*.py')})
    (out/'settings.json').write_text(json.dumps(settings,indent=2))
    items=[];per=[]
    print('Testing known synthetic formations separately',flush=True)
    samples=sim.controls()
    save('simulation',samples)
    for j,c in enumerate(clips):
        print('[%d/11] %s'%(j+1,c),flush=True)
        with (src/(c+'.csv')).open() as f:t=list(csv.DictReader(f))
        with (src/(c+'.jsonl')).open() as f:log=[json.loads(s) for s in f]
        check(len(log)==len(t)==750,c+' incomplete')
        item=replay(c,log,t);items.append(item)
        b,q,d,rows,elapsed=item
        n=(b>=10).sum(axis=0)
        per.append(dict(clip=c,observed=750-q['sparse'],reversed=q['reversed'],upfield=q['upfield'],
            **{mode:len(d[k]) for k,mode in enumerate(modes)},
            **{mode+'10':int(n[1,k+1]) for k,mode in enumerate(modes)},
            **{mode+'1':int(n[0,k+1]) for k,mode in enumerate(modes)},
            **{mode+'_far':q[mode+'_outside_18m'] for mode in modes},
            **{k:q[k] for k in ['links','base_changes','pair_changes','moves']}))
    save('per_clip',per)
    seconds=[r for x in items for r in x[3]]
    save('seconds',seconds)
    b=np.concatenate([x[0] for x in items],axis=0)
    n=(b>=10).sum(axis=0)
    check(n[:,0].tolist()==[323,286] and n[:,1].tolist()==[318,138],'Baseline coverage changed')
    total=sum((x[1] for x in items),Counter())
    d=[[v for x in items for v in x[2][j]] for j in range(3)]
    ms=np.concatenate([x[4] for x in items])
    lines=['=== P1A ORIENTATION SUMMARY ===','11 validation clips | base50 | all 8250 baseline frames verified | saved 25 fps, 2000 ms clocks | '+str(meta['gpu']),
        'Flip inverts outfield directions for diagnosis. Pair moves both formations while retaining teams and the 18 m limit.',
        'Seconds with 10+ emissions / 330 | PG,base,flip,pair']
    for j,k in enumerate([1,10]):
        before=b[:,j,1]>=10;after=b[:,j,3]>=10
        lines.append('At least %d per emission %s | pair gained %d lost %d'%(k,n[j].tolist(),(after&~before).sum(),(before&~after).sum()))
    lines+=['Outfield assignments base/flip/pair '+str(list(map(len,d))),
            'Beyond 18 m base/flip/pair '+str([total[k+'_outside_18m'] for k in modes]),
            'Median template distance m '+str([round(float(np.median(a)),3) if a else 'NA' for a in d]),
            'Base beyond 18 m by team order '+str({k:total['base_'+k+'_far'] for k in ['expected','near','reversed','sparse']}),
            'Common adjacent links '+str(total['links'])+' | changes per 100 base/pair '+str([rate(total[k+'_changes'],total['links']) for k in ['base','pair']]),
            'Pair step alone p95 ms '+str(round(float(np.percentile(ms,95)),3)),
            'Observed = 4+ usable outfield per team. Reversed = left median x > right by over 5 m. Upfield = both beyond same 10 m line.']
    col=list(per[0])[:10]
    lines.append(','.join(col));lines.extend(','.join(str(q[k]) for k in col) for q in per)
    lines+=['Synthetic only | correct team and slot / all visible (%) | 16 trials each','scene,base,pair']
    lines.extend(','.join(str(r[k]) for k in ['scene','base_pct','pair_pct']) for r in samples)
    lines+=['Team order cannot establish true orientation. Real clips measure availability and stability only.',
            'Offline replay only. No new live timing, reference labels, or test data.','Saved '+str(out)]
    s='\n'.join(lines)+'\n';(out/'summary.txt').write_text(s);print(s,flush=True)
if __name__=='__main__':main()
