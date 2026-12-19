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
