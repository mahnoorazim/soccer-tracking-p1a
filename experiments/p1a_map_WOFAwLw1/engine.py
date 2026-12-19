"""P1-a integrated development test. One GPU. Fresh frame-by-frame inference."""
from pathlib import Path
import sys,time,hashlib,json,os,subprocess,shutil,tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
out=Path(__file__).resolve().parent
base=Path('results')
pc=time.perf_counter
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def cfg(p):return json.loads((p/'settings.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare():
    for sub,old,new,key in [('pitch_core_BcNYO0UV','run.py','core.py','code'),
                          ('team_pilot_pjm3d9xm','team.py','team.py','team_sha256'),
                          ('roles_n7HAPrqO','roles.py','roles.py','code')]:
        p=base/sub
        check(sha(p/old)==cfg(p)[key],'Source mismatch in '+sub)
        shutil.copyfile(p/old,out/new)
    import core
    core.prepare()
    src=(core.oldtrk/'run.py').read_text()
    (out/'gate.py').write_text('import cv2,numpy as np,bisect,json\nfrom core import require as check\n'+src[src.index('def measurements('):src.index('def stream(')])
    # One in-flight anchor. Send each selected decoded BGR frame losslessly.
    p=out/'anchor.py'
    s=p.read_text()
    check(s.count('im=cv2.imread(file)')==1,'Unexpected calibration worker')
    p.write_text(s.replace('im=cv2.imread(file)','im=np.load(file,allow_pickle=False)'))
    return core

def anchor(proc,img,path):
    import core
    np.save(path,img,allow_pickle=False)
    return core.request(proc,path)

def stream(name,n,first,reader,model,proc,shape,tmp,interval=10,opt=False,threshold=40):
    import core,gate,tracker,clock_stub,motion
    from roles import Slots
    from team import Teams
    output=out/(name+'.jsonl')
    timing=out/(name+'.csv')
    if output.exists() and timing.exists():
        import csv
        with timing.open() as f:rows=list(csv.DictReader(f))
        check(len(rows)==n,'Partial timing file')
        print('Reusing',name)
        return rows
    infer=tracker.make_dark(shape)
    from link import Link
    linker=Link(12,False)
    from bridge import Bridge,Outputs
    bridge=Bridge()
    branches={125:Outputs(),250:Outputs()}
    state=gate.Gate(model)
    teams,roles=Teams(),Slots()
    epoch=0
    chain=deque(maxlen=50)
    prev=H=job=None
    src=asked=-1
    skipped=False
    rows=[]
    # Single-frame read ahead, never before the scheduled source arrival.
    def read(i,arrival):
        pause=arrival-pc()
        if pause>0:time.sleep(pause)
        t=pc()
        im=reader(i)
        check(im is not None and im.shape==shape,'Unexpected frame at '+str(i))
        decoded=pc()
        packet=state.step(im,i) if opt else None
        return im,decoded,(decoded-t)*1000,packet,(pc()-decoded)*1000
    scale=np.diag([640/shape[1],360/shape[0],1.])
    inv=np.linalg.inv(scale)
    print("Starting",name,n,"frames")
    with ThreadPoolExecutor(3) as pool, output.with_suffix('.part').open('w') as f:
        start=pc()
        pending=pool.submit(read,0,start)
        for i in range(n):
            due=start+i/25
            wait_start=pc()
            img,decoded,decode_ms,packet,gate_ms=pending.result()
            ready=max(decoded,wait_start) if opt else pc()
            if i+1<n:pending=pool.submit(read,i+1,due+.04)
            if packet is None:
                t=pc()
                packet=state.step(img,i)
                gate_ms=(pc()-t)*1000
            view,cut,reset,score,green,hit=packet
            passed=view=='live'
            if reset:
                epoch+=1
                teams,roles=Teams(),Slots()
            if reset or not passed:
                chain.clear()
                prev=H=None
                src=-1
                valid_from=i if passed else i+1
            elif i==0:valid_from=0
            flow=pool.submit(core.propagate,prev,img,scale,inv) if passed else None
            # Invalidate any outstanding calibration from before an interruption.
            sent=applied=0
            T=None
            response="none"
            if passed and job is None and (asked<valid_from or i-asked>=interval):
                job=pool.submit(anchor,proc,img,tmp)
                asked=i
                sent=1
            skipped=bool(passed and not reset and prev is not None and ready-due>=threshold/1000 and not skipped)
            detect=passed and not skipped
            t=pc()
            boxes=infer(img,reset) if detect else []
            detector_ms=(pc()-t)*1000
            t=pc()
            if opt:
                keep=bool(detect and len(boxes)>=4 and green>=.30 and np.median([(b[4]-b[2])/img.shape[0] for b in boxes])<=.25)
            else:
                keep=bool(detect and gate.measurements(img,boxes)[2])
            filter_ms=(pc()-t)*1000
            motion_ms=0.
            if passed:
                prev,T,motion_ms=flow.result()
                chain.append((i,T))
                H=motion.compose(H,T)
                if H is None or i-src>50:
                    H=None
                    src=-1
            if job is not None and job.done():
                cand,ms=job.result()
                response="invalid" if not motion.valid(cand) else "age_or_shot"
                job=None
                if passed and valid_from<=asked<=i and i-asked<=50 and motion.valid(cand):
                    response="chain_failed"
                    for j,U in chain:
                        if j>asked:cand=motion.compose(cand,U)
                    if cand is not None:
                        H=cand
                        src=asked
                        applied=1
            if applied:response="accepted"
            t_recover=pc()
            bonus,diag=bridge.advance(i,passed,reset or cut,H,src,prev,T,scale,inv,boxes if keep else [],applied)
            if bonus is not None:
                check(H is None and passed and not cut and not reset and 0<diag["extension_age"]<=250 and i-diag["extension_age"]>=valid_from,"Unsafe extension")
            ext_ms=(pc()-t_recover)*1000.
            people=core.positions(boxes,H) if keep else []
            tracks=roles.step(i,teams.step(i,img,people))
            for p in tracks:
                p['team']=p.pop('team_history')
                p['role_slot']=p.pop('stable')
                p['visible']=True
                for k in ('team_color','margin','stable_m','spatial','spatial_m'):p.pop(k,None)
            before=pc()
            joined=linker.step(i,epoch,tracks)
            it=iter(joined)
            for p in tracks:
                p['pitch_id']=next(it)['id'] if p['xy'] is not None else None
            pos=len(joined)
            link_ms=1000*(pc()-before)
            full=sum(p['cls'] in (1,2) and p['xy'] is not None and p['team'] is not None and p['role_slot'] is not None for p in tracks)
            rec=dict(source=name,view=view,cut=bool(cut),logo=bool(hit),epoch=epoch,reset=bool(reset),skip=skipped,
                     anchor_frame0=first+src if H is not None else None,tracks=tracks)
            alts={}
            for cap,processor in branches.items():
                use=bonus is not None and diag['extension_age']<=cap
                alts['guard'+str(cap)]=processor.update(i,epoch,reset,tracks,boxes,bonus if use else None)
            rec['alternatives']=alts
            rec['extended_from']=int(i-diag['extension_age']) if bonus is not None else None
            rec.update(clock_stub.stamp(first+i))
            f.write(json.dumps(rec,allow_nan=False)+'\n')
            f.flush()
            end=pc()
            rows.append(dict(frame0=first+i,**diag,response=response,recovery_ms=ext_ms,ready_ms=(ready-due)*1000,decode_ms=decode_ms,gate_ms=gate_ms,
                detector_ms=detector_ms,filter_ms=filter_ms,motion_ms=motion_ms,raw_boxes=len(boxes),state=view,cut=int(cut),reset=int(reset),logo=int(hit),skip=int(skipped),
                detect=int(detect),sent=sent,applied=applied,mapped=int(H is not None),boxes=len(tracks),positions=pos,
                complete=full,link_ms=link_ms,joins=len(linker.events),wall_time_unix_ns=rec['wall_time_unix_ns'],latency_ms=(end-due)*1000,output_s=end-start))
            if (i+1)%(250 if n<=750 else 1500)==0:print(name,i+1,'/',n,'elapsed',round(end-start,1),'s')
        if job is not None:job.result()
    output.with_suffix('.part').replace(output)
    core.save(timing,rows)
    return rows

def evaluate(files,labels,src,rows):
    import core
    gt=core.references(labels,files)
    records=[json.loads(x) for x in src.read_text().splitlines()]
    check(len(records)==len(files)==len(rows),'Missing GSR records')
    pred=[]; timely=[]
    for i,(r,s) in enumerate(zip(records,rows)):
        check(r['frame0']==i and r['wall_time_unix_ns']==int(s['wall_time_unix_ns']),'Frame mismatch')
        p=[q for q in r['tracks'] if q['xy'] is not None]
        pred.append(p)
        timely.append(p if float(s['latency_ms'])<=2000 else [])
    scores=[dict(scope=k,**core.quality(gt,p)) for k,p in [('all',pred),('by2s',timely)]]
    core.save(out/'scores.csv',scores)
    data=json.loads(labels.read_text())
    ims=sorted(data['images'],key=lambda r:int(Path(r['file_name']).stem))
    per={str(im['image_id']):[] for im in ims}
    for a in data['annotations']:
        attr=a.get('attributes') or {}
        b=a.get('bbox_image')
        if a.get('supercategory')!='object' or attr.get('role')=='ball' or not b:continue
        x,y=b['x'],b['y']
        per[str(a['image_id'])].append(dict(box=[x,y,x+b['w'],y+b['h']],team=attr.get('team'),role=attr.get('role')))
    total=assigned=correct=slotted=0
    for im,ps in zip(ims,timely):
        gs=per[str(im['image_id'])]
        def valid(g):return g['role'] in ('player','goalkeeper') and g['team'] in ('left','right')
        total+=sum(valid(g) for g in gs)
        if not gs or not ps:continue
        sim=core.ious(gs,ps)
        aa,bb=core.match(sim,sim>=.5)
        for a,b in zip(aa,bb):
            g,p=gs[a],ps[b]
            if not valid(g) or p['team'] is None:continue
            assigned+=1
            if g['team']==p['team']:
                correct+=1
                slotted+=int(p['role_slot'] is not None)
    return [(out/'scores.csv').read_text().strip(),f"Timely GSR team results | references {total} | IoU-matched positions with teams {assigned} | correct teams {correct} | also slotted {slotted}"]

def stats(name,rows,tags):
    n=len(rows)
    def col(k):return np.array([float(r[k]) for r in rows])
    t=col('output_s')
    lag=col('latency_ms')
    ok=lag<=2000
    pos=col('positions')>0
    full=col('complete')>0
    tags=np.asarray(tags)
    check(len(tags)==n and n%25==0,'Timing alignment mismatch')
    centre=tags=='live_center'
    sec=n//25
    eligible=centre.reshape(sec,25).all(1)
    def count(m):return int(m.sum())
    def bins(m):
        v=np.bincount(np.floor(t[ok&m&centre&(t<sec)]).astype(int),minlength=sec)
        return v[eligible]
    def q(x,k):return round(float(np.percentile(x,k)),2) if x.size else 'NA'
    rec=dict(run=name,input_Hz=round(n/max(sec,float(t[-1])),3),record_p95_ms=q(lag,95),max_ms=q(lag,100),
        pos_p95_ms=q(lag[pos],95),late_records=count(~ok),late_pos=count(pos&~ok),skips=int(col('skip').sum()),
        cuts=int(col('cut').sum()),resets=int(col('reset').sum()),logo_hits=int(col('logo').sum()),
        maps_applied=int(col('applied').sum()),eligible_sec=count(eligible),sec_10pos=count(bins(pos)>=10),
        sec_10full=count(bins(full)>=10))
    groups=[]
    for g in sorted(set(tags)):
        mask=tags==g
        groups.append(dict(run=name,group=g if name!='gsr' else 'all_clip',frames=count(mask),box_frames=count(mask&(col('boxes')>0)),
            pos_frames=count(mask&pos),pos_by2s=count(mask&pos&ok),full_by2s=count(mask&full&ok)))
    return rec,groups

def main():
    core=prepare()
    import gate,tracker
    cv2.setNumThreads(2)
    labels=Path('data/gsr/pilot/SNGS-060/Labels-GameState.json')
    if not labels.exists():
        found=list(Path('data').rglob('SNGS-060/Labels-GameState.json'))
        check(len(found)==1,'Missing or ambiguous labels')
        labels=found[0]
    check(sha(labels)==cfg(base/'pitch_core_BcNYO0UV')['labels'],'GSR labels changed')
    files=sorted([p for p in labels.parent.rglob('*.jpg') if p.stem.isdigit()],key=lambda p:int(p.stem))
    check([int(f.stem) for f in files]==list(range(1,751)),'Missing GSR pictures')
    ann=Path('resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json')
    check(sha(ann)=='8c6bd7f346a7c951cd514ae2a76ae604547cf8c07c580b337bd4542e98765148','Camera labels changed')
    cues=base/'replay_cues_r1P8ftIM/cues.npz'
    old=cfg(core.oldtrk)
    check(sha(cues)==old['model'],'Template changed')
    with np.load(cues,allow_pickle=False) as z:model=z['template'].copy(),float(z['logo_threshold'])
    video=Path(old['video'])
    check(video.is_file(),'Missing Chelsea-Burnley')
    start=13*60*25
    n=360*25
    settings=dict(gpu=tracker.torch.cuda.get_device_name(),torch=str(tracker.torch.__version__),cv=tracker.cv2.__version__,
        detector='Darkmyter and ByteTrack',classes={'1':'goalkeeper','2':'player','3':'referee'},
        broadcast=str(video),first=start,frames=n,template=sha(cues),camera_labels=sha(ann),gsr_labels=sha(labels),
        code={p.name:sha(p) for p in out.glob('*.py')},fps=25,interval=10,
        notes='Development. SNGS-060 view/cut gate without Chelsea logo. Chelsea 13-19 view/cut/paired logo. No future predictions. Skip detector on >=40ms backlog, never twice. Reset after gate reset, invalidate maps on all gaps. History teams, assumed 4-4-2. On new views team direction can be wrong.',
        timing='Scheduled input to flushed JSONL, no load, warmup or scoring. One or more predicted people with xy counts as position frame. Full requires at least one player or goalkeeper with xy, team and slot. 10/s by emission second on all GSR seconds or fully live-centre broadcast seconds.')
    if (out/'settings.json').exists():check(settings==cfg(out),'Settings changed, launch a new run')
    tracker.dump(out/'settings.json',settings)
    print('Warming up',settings['gpu'])
    proc=subprocess.Popen([str(core.pilot/'.venv/bin/python'),'-u',str(out/'anchor.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    try:
        check(core.receive(proc)=='ready','Worker setup failed')
        with tempfile.TemporaryDirectory(dir=out) as d:
            tmp=Path(d)/'frame.npy'
            gs=stream('gsr',750,0,lambda i:cv2.imread(str(files[i])),None,proc,(1080,1920,3),tmp)
            score=evaluate(files,labels,out/'gsr.jsonl',gs)
            print(*score,sep='\n')
            tracker.torch.cuda.empty_cache()
            cap=gate.open_at(video,start)
            shape=(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),3)
            try:br=stream('broadcast',n,start,lambda i:gate.decode(cap,start+i),model,proc,shape,tmp)
            finally:cap.release()
        proc.stdin.write('null\n')
        proc.stdin.flush()
        check(proc.wait(timeout=60)==0,'Worker failed')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    tags,_=gate.labels(ann,start,n)
    a,u=stats('gsr',gs,['live_center']*750)
    b,v=stats('broadcast',br,tags)
    core.save(out/'timing.csv',[a,b])
    core.save(out/'groups.csv',u+v)
    lines=['=== INTEGRATED SUMMARY ===','SNGS-060 + Chelsea-Burnley 13-19 min | development samples',
        (out/'timing.csv').read_text().strip(),(out/'groups.csv').read_text().strip(),*score,
        'Full counts frames with at least one positioned player or goalkeeper with team and assigned slot.',
        'Local 2 m scores on GSR only. Broadcast has no player truth. Slot correctness unknown.','Saved '+str(out)]
    (out/'summary.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
