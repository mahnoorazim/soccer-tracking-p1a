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
