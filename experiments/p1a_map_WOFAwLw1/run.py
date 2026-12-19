"""Paired, paced, validation-only map recovery. Ages count input frames since the source of the last accepted calibration."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,sys,os,tempfile,zipfile,subprocess,shutil,gc
import cv2,numpy as np
dst=Path(__file__).resolve().parent
root=Path.cwd()
src=root/'results/loose4_live_yrZpLqKb'
ref=root/'results/p1a_gaps_B9ZZcy2E'
archive=root/'resources/p1a_dec13/data/SN-GSR-2024/valid.zip'
names=['SNGS-'+c for c in ('021','039','078','022','040','024','025','042','043','080','081')]
limits=[40,60,80,100,125,150,200,250,500,1000,2000]
arms=['base50','guard125','guard250']
def need(v,s):
    if not v:raise RuntimeError(s)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,items):
    if not items:return
    t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    t.replace(p)
def prepare():
    cfg=load(src/'settings.json')
    for k,h in cfg['code'].items():
        if k=='run.py':continue
        need(Path(k).name==k and k.endswith('.py') and sha(src/k)==h,'Source changed '+k)
        shutil.copyfile(src/k,dst/k)
    en=dst/'engine.py'
    s=en.read_text()
    def patch(a,b):
        nonlocal s
        need(s.count(a)==1,'Engine mismatch '+a[:60]);s=s.replace(a,b)
    patch('    linker=Link(12,False)','''    linker=Link(12,False)
    from bridge import Bridge,Outputs
    bridge=Bridge()
    branches={125:Outputs(),250:Outputs()}''')
    patch('            sent=applied=0','''            sent=applied=0
            T=None
            response="none"''')
    patch('                cand,ms=job.result()', '''                cand,ms=job.result()
                response="invalid" if not motion.valid(cand) else "age_or_shot"''')
    patch('                    for j,U in chain:', '''                    response="chain_failed"
                    for j,U in chain:''')
    patch('            people=core.positions(boxes,H) if keep else []','''            if applied:response="accepted"
            t_recover=pc()
            bonus,diag=bridge.advance(i,passed,reset or cut,H,src,prev,T,scale,inv,boxes if keep else [],applied)
            if bonus is not None:
                check(H is None and passed and not cut and not reset and 0<diag["extension_age"]<=250 and i-diag["extension_age"]>=valid_from,"Unsafe extension")
            ext_ms=(pc()-t_recover)*1000.
            people=core.positions(boxes,H) if keep else []''')
    patch('            rec.update(clock_stub.stamp(first+i))','''            alts={}
            for cap,processor in branches.items():
                use=bonus is not None and diag['extension_age']<=cap
                alts['guard'+str(cap)]=processor.update(i,epoch,reset,tracks,boxes,bonus if use else None)
            rec['alternatives']=alts
            rec['extended_from']=int(i-diag['extension_age']) if bonus is not None else None
            rec.update(clock_stub.stamp(first+i))''')
    patch('            rows.append(dict(frame0=first+i,ready_ms=', '''            rows.append(dict(frame0=first+i,**diag,response=response,recovery_ms=ext_ms,ready_ms=''')
    en.write_text(s)
def PG(items):
    p=[k for k in items if k['cls'] in (1,2) and k['xy'] is not None]
    return len(p),sum(k['team'] is not None and k['role_slot'] is not None for k in p)
def analyse(c):
    timing=table(dst/(c+'.csv'));need(len(timing)==750,'Incomplete timing '+c)
    arr=[];checks=[];counts=Counter();last=-1.;boundary=-1
    with (dst/(c+'.jsonl')).open() as f:
        for i,line in enumerate(f):
            r=json.loads(line);t=timing[i]
            need(i==r['frame0']==int(t['frame0']) and r['wall_time_unix_ns']==int(t['wall_time_unix_ns']),'Clock')
            end=float(t['output_s']);lag=float(t['latency_ms'])
            need(end>=last and 0<=lag and abs(1000*(end-i/25)-lag)<.02,'Delay')
            last=end
            if r['view']!='live' or r['reset'] or r['cut']:boundary=i
            src0=r['anchor_frame0'];e=r['extended_from']
            need(src0 is None or 0<=i-src0<=50,'Anchor chronology')
            b={p['id']:p for p in r['tracks']};need(len(b)==len(r['tracks']),'ID collision')
            vals=list(PG(r['tracks']))
            for cap in [125,250]:
                a=r['alternatives']['guard'+str(cap)]
                ids={p['raw_id'] for p in a}
                need(len(ids)==len(a)==len({p['pitch_id'] for p in a}) and ids<=set(b),'Extra observation')
                if src0 is not None:
                    need(ids=={k for k,v in b.items() if v['xy'] is not None},'Lost positions')
                    need(all(p['xy']==b[p['raw_id']]['xy'] for p in a),'Changed baseline geometry')
                elif a:
                    need(e is not None and 0<i-e<=cap and boundary<=e and r['view']=='live','Invalid extra position')
                    need(all(abs(p['xy'][0])<=54.5 and abs(p['xy'][1])<=36 for p in a),'Out of bounds')
                vals+=list(PG(a))
            need(vals[0]<=vals[2]<=vals[4],'Non-nested position counts')
            arr.append([end,lag]+vals)
            if src0 is None and any(v['cls'] in (1,2) for v in b.values()):
                counts['base_missing']+=1
                counts['cause_'+t['origin']]+=1
                counts['status_'+t['reason']]+=1
            if t['return_m']!='':
                checks.append(dict(clip=c,frame0=i,age=int(t['extension_age']),people=int(t['return_n']),median_m=float(t['return_m']),p90_m=float(t['return_q90_m'])))
            if t['key_check']!='none':counts['key_'+t['key_check']]+=1
            if t['response']!='none':counts['cal_'+t['response']]+=1
            counts['similarity']+=int(t['sim'])
    need(len(arr)==750,'Frame count')
    return np.array(arr),counts,checks
def metrics(arr,deadline):
    end=arr[:,:,0];timely=arr[:,:,1]<=deadline
    bins=np.floor(end).astype(int)+30*np.arange(len(arr))[:,None]
    out={};records=[]
    for j,name in enumerate(arms):
        def hist(mask):
            return np.bincount(bins[timely&mask&(end<30)],minlength=len(arr)*30)
        a=arr[:,:,2+2*j];b=arr[:,:,3+2*j]
        x=hist(a>0);w=hist(b>0)
        if j==0:base=x
        out[name]=x
        records.append(dict(ms=deadline,arm=name,late_frames=int((~timely).sum()),timely_pg_frames=int((timely&(a>0)).sum()),
            pg10_s=int((x>=10).sum()),slot10_s=int((w>=10).sum()),gained_s=int(((base<10)&(x>=10)).sum()),
            lost_s=int(((base>=10)&(x<10)).sum()),min_pg=int(x.min()),added_pg_observations=int(((a-arr[:,:,2])*timely).sum())))
    return records,out
def summary(title,keys,items,prior):
    a=np.stack([it[0] for it in items]);ct=sum((it[1] for it in items),Counter())
    checks=[z for it in items for z in it[2]]
    curve=[r for d in limits for r in metrics(a,d)[0]]
    save(dst/'availability.csv',curve);save(dst/'reacquisition.csv',checks)
    times=a[:,:,1].ravel();pct=np.percentile(times,[50,95,99,100]).round(2).tolist()
    bins=metrics(a,2000)[1]
    changes=[]
    for idx,c in enumerate(keys):
        for s in range(30):
            z=idx*30+s
            changes.append(dict(clip=c,second=s,old=int(prior[c,s]),**{m:int(bins[m][z]) for m in arms}))
    save(dst/'seconds.csv',changes)
    old=sum(q['old']>=10 for q in changes)
    n=len(keys)
    lines=['=== P1A MAP RECOVERY SUMMARY ===',title,
           f'{n} validation clips | {n*750} inputs | {n*30} seconds | 25 fps | 2000 ms | arrival to flushed local JSONL',
           'Shared workload for all arms | p50/p95/p99/max ms '+str(pct)+' | lowest input Hz '+str(round(min(750/max(30,e[-1,0]) for e in a),3)),
           'Prior saved PG10 seconds '+str(old)+' | new same-run baseline '+str(int((bins['base50']>=10).sum())),
           'ms,arm,late_frames,timely_pg_frames,pg10_s,slot10_s,gained_s,lost_s,min_pg,added_pg_observations']
    lines += [','.join(str(x) for x in r.values()) for r in curve if r['ms'] in (80,100,250,2000)]
    lines+=['Below 10 in original or new base, first 16 | clip,second,old,base50,guard125,guard250']
    lines += [','.join(str(x) for x in row.values()) for row in [q for q in changes if min(q['old'],q['base50'])<10][:16]]
    lines+=['Counts '+str(dict(ct)),'Reacquisition checks '+str(len(checks))+' | median and max of per-event median disagreement in metres '+(str(np.round([np.median([v['median_m'] for v in checks]),max(v['median_m'] for v in checks)],3).tolist()) if checks else 'NA'),
            'Availability only. A PG frame contains at least one player or goalkeeper. Slot requires team and assigned slot.',
            'Fresh and propagated maps share video. Disagreement is a consistency diagnostic. No reference accuracy or independent timing by arm.',
            'Saved '+str(dst)]
    s='\n'.join(lines)+'\n';(dst/'summary.txt').write_text(s);print(s,flush=True)
def main():
    prior={(r['clip'],int(r['second'])):int(r['actual']) for r in table(ref/'per_second.csv')}
    need(set(prior)=={(c,j) for c in names for j in range(30)} and sum(v>=10 for v in prior.values())==323,'Wrong previous validation results')
    prepare()
    import core,engine,tracker
    cv2.setNumThreads(2)
    py=core.pilot/'.venv/bin/python'
    need(py.is_file() and shutil.disk_usage(dst).free>3*1024**3,'Check calibration environment and disk space')
    card=tracker.torch.cuda.get_device_name(0)
    meta=dict(gpu=card,cv=cv2.__version__,torch=str(tracker.torch.__version__),clips=names,
        code={p.name:sha(p) for p in dst.glob('*.py')},prior_sha=sha(ref/'per_second.csv'),fps=25,deadlines=limits,interval=10,
        design='Paired live validation. Loose4 opt120 motion12. Same detection, output, timing, flows, 50-frame original calibration policy. Guarded paths capped at 125/250 frames. No annotation files.')
    conf=dst/'settings.json'
    if conf.exists():need(load(conf)==meta,'Source or runtime changed. Start in a new folder.')
    else:conf.write_text(json.dumps(meta,indent=2))
    print('Map recovery |',card,'| 11 paired 30-second clips | previous results unchanged',flush=True)
    print('Calibration worker starting. A pause at startup is expected.',flush=True)
    proc=subprocess.Popen([str(py),'-u',str(dst/'anchor.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    done=[]
    try:
        need(core.receive(proc)=='ready','Calibration worker failed')
        with zipfile.ZipFile(archive) as z:
            files=set(z.namelist())
            for ix,c in enumerate(names,1):
                print(f'[{ix}/11] {c}',flush=True)
                paths=[k[:-10] for k in files if k.endswith('/'+c+'/img1/000001.jpg') or k==c+'/img1/000001.jpg']
                need(len(paths)==1,c+' needs one validation image directory')
                p=dst/(c+'.csv');q=dst/(c+'.jsonl')
                if not (p.exists() and q.exists() and len(table(p))==750):
                    for old in [p,q]:
                        if old.exists():old.replace(dst/(old.name+'.partial'))
                    with tempfile.TemporaryDirectory(dir=dst) as tmp:
                        ims=[Path(tmp)/f'{j:06d}.jpg' for j in range(1,751)]
                        for im in ims:im.write_bytes(z.read(paths[0]+im.name))
                        cv2.setRNGSeed(0)
                        engine.stream(c,750,0,lambda i:cv2.imread(str(ims[i])),None,proc,(1080,1920,3),Path(tmp)/'frame.npy',interval=10,opt=True,threshold=120)
                item=analyse(c);done.append(item)
                print('PG10 seconds out of 30 | 50,125,250 frames', [r['pg10_s'] for r in metrics(item[0][None,:,:],2000)[0]],flush=True)
                gc.collect();tracker.torch.cuda.empty_cache()
        proc.stdin.write('null\n');proc.stdin.flush()
        need(proc.wait(timeout=60)==0,'Calibration worker failed on close')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    summary(card,names,done,prior)
if __name__=='__main__':main()
