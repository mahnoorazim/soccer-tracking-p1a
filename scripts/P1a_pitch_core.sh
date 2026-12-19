#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/pitch_core_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Two fresh 25 Hz development runs. Calibration and tracking share GPU 0."""
import csv, json, os, hashlib, sys, time, subprocess, shutil
from pathlib import Path
from collections import deque,defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment
root=Path.cwd()
out=Path(__file__).resolve().parent
t0=time.perf_counter
clip="SNGS-060"
oldmap=root/"results/hybrid_pitch_f7vNgUrs"
oldtrk=root/"results/logo_paced_Y4oTFBoq"
pilot=root/"results/tracklab_gsr_8kfyvshr/sn"
steps=[10,25]

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def prepare():
    # Copy checked code only, never use prior maps or player predictions.
    for folder,key in [(oldmap,'script'),(oldtrk,'source')]:
        meta=json.loads((folder/'settings.json').read_text())
        require(sha(folder/'run.py')==meta[key],"Source changed in "+str(folder))
    src=(oldmap/'run.py').read_text()
    def part(a,b):
        i=src.index(a)
        return src[i:src.index(b,i)]
    (out/'motion.py').write_text("import numpy as np, cv2\n"+part('def valid(H):','def smooth('))
    worker=part('import sys, csv','def project_error(')+'\ndef build():\n'+part('    import torch,yaml','    settings=dict(')+part('    def load_model(','    with ThreadPoolExecutor(')+'    return compute\n'
    worker+="""
compute=build()
for _ in range(4):compute(np.zeros((1080,1920,3),np.uint8))
print("@@ready",flush=True)
for line in sys.stdin:
    file=json.loads(line)
    if file is None:break
    t=clock()
    im=cv2.imread(file)
    check(im is not None,"Cannot read "+file)
    H,_=compute(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    print("@@"+json.dumps([None if H is None else H.tolist(),(clock()-t)*1000],allow_nan=False),flush=True)
"""
    (out/'anchor.py').write_text(worker)
    source=(oldtrk/'run.py').read_text().split('def measurements(')[0]
    # Include class in each tracked box for later role and team experiments.
    token='[tid,*boxes[j,:5].tolist()]'
    require(source.count(token)==1,'Unexpected tracker source')
    source=source.replace(token,'[tid,*boxes[j,:5].tolist(),int(boxes[j,5])]')
    (out/'tracker.py').write_text(source)
    (out/'clock_stub.py').write_text('''"""Replace stamp(frame0) with a service returning a JSON object.
frame0 is the zero-based clip frame. wall_time_unix_ns is UTC Unix time
in ns sampled just before record serialization. Use monotonic time for latency.
"""
import time
def stamp(frame0):
    return dict(frame0=int(frame0),wall_time_unix_ns=time.time_ns())
''')

def receive(proc):
    while True:
        raw=proc.stdout.readline()
        require(raw,'Calibration worker stopped. Check the traceback in run.log.')
        if raw.startswith('@@'):return raw[2:].strip()
        print('Calibration:',raw.strip())

def request(proc,path):
    proc.stdin.write(json.dumps(str(path))+'\n')
    proc.stdin.flush()
    H,ms=json.loads(receive(proc))
    return (None if H is None else np.asarray(H,float)),ms

def read_at(file,due):
    wait=due-t0()
    if wait>0:time.sleep(wait)
    a=t0()
    image=cv2.imread(str(file))
    require(image is not None,'Cannot read '+str(file))
    return image,(t0()-a)*1000

def propagate(prev,im,S,inv):
    import motion
    a=t0()
    grey=cv2.cvtColor(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    T=motion.motion(prev,grey,S,inv) if prev is not None else None
    return grey,T,(t0()-a)*1000

def positions(boxes,H):
    tracks=[]
    for tid,x,y,r,b,conf,cls in boxes:
        xy=None
        if H is not None:
            h=H@np.array([(x+r)*.5,b,1.])
            if abs(h[2])>1e-9 and np.isfinite(h).all():xy=(h[:2]/h[2]).tolist()
        tracks.append(dict(id=int(tid),box=[x,y,r,b],confidence=conf,cls=cls,xy=xy))
    return tracks

def run(step,files,proc,infer,pool):
    import motion,clock_stub
    stem=out/("step"+str(step))
    chain=deque(maxlen=50)
    prev=H=job=None
    src=asked=-1
    skipped=False
    timing=[]
    print("Starting step",step,"| 25 Hz, adaptive detection")
    with stem.with_suffix('.jsonl').open('w') as f:
        start=t0()
        read=pool.submit(read_at,files[0],start)
        for i,file in enumerate(files):
            due=start+i/25
            im,read_ms=read.result()
            now=t0()
            if i+1<len(files):read=pool.submit(read_at,files[i+1],start+(i+1)/25)
            if i==0:
                hh,ww=im.shape[:2]
                S=np.diag([640/ww,360/hh,1.])
                inv=np.linalg.inv(S)
            require(im.shape[:2]==(hh,ww),'Input dimensions changed')
            delta=pool.submit(propagate,prev,im,S,inv)
            # Never build an anchor queue. Anchors use their own timed JPEG decode.
            sent=0
            if i%step==0 and job is None:
                asked=i
                job=pool.submit(request,proc,file)
                sent=1
            behind=(now-due)*1000
            skipped=bool(i>0 and behind>=40 and not skipped)
            a=t0()
            boxes=[] if skipped else infer(im)
            detect_ms=(t0()-a)*1000
            prev,T,motion_ms=delta.result()
            chain.append((i,T))
            H=motion.compose(H,T)
            if H is None or i-src>50:H=None;src=-1
            applied=0
            anchor_ms=None
            if job is not None and job.done():
                new,anchor_ms=job.result()
                job=None
                if motion.valid(new) and i-asked<=50:
                    for j,U in chain:
                        if j>asked:new=motion.compose(new,U)
                    if new is not None:
                        H=new
                        src=asked
                        applied=1
            tracks=positions(boxes,H)
            n=sum(tr['xy'] is not None for tr in tracks)
            rec=dict(frame=file.name,tracks=tracks,has_map=H is not None,anchor_frame0=src,
                     H=H.tolist() if H is not None else None,skipped=skipped)
            rec.update(clock_stub.stamp(i))
            f.write(json.dumps(rec,allow_nan=False)+'\n')
            f.flush()
            end=t0()
            timing.append(dict(frame0=i,wall_time_unix_ns=rec['wall_time_unix_ns'],latency_ms=(end-due)*1000,
                output_s=end-start,positions=n,boxes=len(tracks),read_ms=read_ms,ready_ms=behind,
                detect_ms=detect_ms,motion_ms=motion_ms,submitted=sent,applied=applied,anchor_ms=anchor_ms,
                motion_ok=int(T is not None),skipped=int(skipped),mapped=int(H is not None)))
            if (i+1)%250==0:print(step,i+1,'/',len(files),'| elapsed',round(end-start,1),'s')
    if job is not None:job.result()
    save(stem.with_suffix('.csv'),timing)
    return timing

def references(labels,files):
    data=json.loads(labels.read_text())
    images=sorted(data["images"],key=lambda r:int(Path(r["file_name"]).stem))
    require(len(images)==len(files) and int(data['info']['frame_rate'])==25,'Unexpected clip structure')
    ids={str(im['image_id']):i for i,im in enumerate(images)}
    require(all(Path(im['file_name']).name==f.name for im,f in zip(images,files)),'Frame mismatch')
    refs=[[] for _ in images]
    for a in data['annotations']:
        if a.get("supercategory")!="object" or (a.get("attributes") or {}).get("role")=="ball":continue
        b=a.get('bbox_image')
        p=a.get('bbox_pitch')
        if not b or not p:continue
        xy=[p['x_bottom_middle'],p['y_bottom_middle']]
        if None in xy or not np.isfinite(xy).all():continue
        x,y=b['x'],b['y']
        i=ids[str(a['image_id'])]
        refs[i].append(dict(id=a.get('track_id'),xy=xy,box=[x,y,x+b['w'],y+b['h']]))
    require(sum(map(len,refs))>0,'No reference people')
    return refs

def match(sim,ok):
    # Maximum count among eligible pairs, then maximum similarity.
    i,j=linear_sum_assignment(-np.where(ok,1+min(ok.shape)+sim,0.))
    return i[ok[i,j]],j[ok[i,j]]

def ious(g,p):
    a=np.array([t['box'] for t in g],float)[:,None,:]
    b=np.array([t['box'] for t in p],float)[None,:,:]
    v=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    return v/np.maximum(1e-9,(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-v)

def quality(refs,preds):
    # IDF1 gives each trajectory pair a weight equal to all its within-2m co-occurrences.
    # F1 uses separate frame-wise one-to-one matches. No interpolation of missing predictions.
    nr=sum(map(len,refs))
    npred=sum(map(len,preds))
    tp=0
    potential=Counter()
    idok=True
    med=[]
    for gt,pr in zip(refs,preds):
        for z in (gt,pr):
            ids=[t['id'] for t in z]
            if None in ids or len(set(ids))!=len(ids):idok=False
        if not gt or not pr:continue
        d=np.linalg.norm(np.array([t['xy'] for t in gt])[:,None,:]-np.array([t['xy'] for t in pr])[None,:,:],axis=2)
        ok=d<=2
        tp+=len(match(1-d/2,ok)[0])
        for a,b in zip(*np.where(ok)):potential[(gt[a]['id'],pr[b]['id'])]+=1
        overlap=ious(gt,pr)
        a,b=match(overlap,overlap>=.5)
        if len(a):med.append(float(np.median(d[a,b])))
    outid=0
    if potential and idok:
        g={i:j for j,i in enumerate(set(k[0] for k in potential))}
        p={i:j for j,i in enumerate(set(k[1] for k in potential))}
        mat=np.zeros((len(g),len(p)),dtype=int)
        for (a,b),n in potential.items():mat[g[a],p[b]]=n
        outid=int(mat[linear_sum_assignment(-mat)].sum())
    den=nr+npred
    return dict(ref=nr,pred=npred,matched=tp,F1_2m=round(200*tp/den,2) if den else 'NA',
        IDF1_2m=round(200*outid/den,2) if den and idok else 'NA',
        paired_frames=len(med),box_matched_median_m=round(float(np.median(med)),3) if med else 'NA')

def report(files,labels,by_step):
    gt=references(labels,files)
    perf=[];scores=[]
    sec=len(files)//25
    for step,logs in by_step.items():
        src=out/('step'+str(step)+'.jsonl')
        records=[json.loads(l) for l in src.read_text().splitlines()]
        require(len(records)==len(logs)==len(files),'Missing output')
        require(all(r['frame0']==i and r['frame']==files[i].name and r['anchor_frame0']<=i
                    and r['wall_time_unix_ns']==logs[i]['wall_time_unix_ns'] for i,r in enumerate(records)),'Alignment failure')
        preds=[[p for p in r['tracks'] if p['xy'] is not None] for r in records]
        lag=np.array([r['latency_ms'] for r in logs])
        t=np.array([r['output_s'] for r in logs])
        present=np.array([bool(p) for p in preds])
        live=(lag<=2000)&present
        bins=np.bincount(np.floor(t[live&(t<sec)]).astype(int),minlength=sec)
        def pct(x,q):return round(float(np.percentile(x,q)),2) if len(x) else 'NA'
        total=max(sec,float(t[-1]))
        perf.append(dict(step=step,input_hz=round(len(files)/total,2),applied=sum(r['applied'] for r in logs),
             mapped=sum(r['mapped'] for r in logs),skips=sum(r['skipped'] for r in logs),position_frames=int(present.sum()),
             ontime_hz=round(float(live.sum()/total),2),min_updates=int(bins.min()),sec_ge10=int((bins>=10).sum()),
             p95_ms=pct(lag,95),max_ms=pct(lag,100),pos_p95_ms=pct(lag[present],95),late_records=int((lag>2000).sum()),
             late_position_frames=int((present & ~live).sum()),first_pos_ms=pct(t[present][:1]*1000,50)))
        for name,p in [('all',preds),('by2s',[xs if ms<=2000 else [] for xs,ms in zip(preds,lag)])]:
            scores.append(dict(step=step,scope=name,**quality(gt,p)))
        save(out/('seconds_'+str(step)+'.csv'),[dict(second=i,ontime_positions=int(b)) for i,b in enumerate(bins)])
    save(out/'timing.csv',perf)
    save(out/'scores.csv',scores)
    lines=['=== PITCH CORE SUMMARY ===',clip+' | 25 FPS | adaptive Darkmyter + ByteTrack + automatic flow map | clock stub',
           (out/'timing.csv').read_text().strip(),'All reference frames included. Unavailable positions count as misses. by2s excludes late predictions.',
           (out/'scores.csv').read_text().strip(),'Local 2 m scores. Median error uses IoU >= 0.5 box matches only. No replay gate, team or tactical roles in this test.',
           'Saved '+str(out)]
    (out/'summary.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

def main():
    prepare()
    import tracker
    from tracker import torch
    labels=root/'data/gsr/pilot'/clip/'Labels-GameState.json'
    if not labels.exists():
        matches=list((root/'data').rglob(clip+'/Labels-GameState.json'))
        require(len(matches)==1,'Could not locate unique clip')
        labels=matches[0]
    files=sorted((p for p in labels.parent.rglob("*.jpg") if p.stem.isdigit()),key=lambda x:int(x.stem))
    require([int(p.stem) for p in files]==list(range(1,751)),'Expected 750 frames')
    require(sha(labels)==json.loads((oldmap/'settings.json').read_text())['label_sha256'],'Labels changed')
    cv2.setNumThreads(2)
    settings=dict(clip=clip,steps=steps,fps=25,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
        version=str(tracker.ultralytics.__version__),opencv=cv2.__version__,code=sha(Path(__file__)),
        calibration=sha(oldmap/'run.py'),tracker=sha(oldtrk/'run.py'),labels=sha(labels),
        classes={'1':'goalkeeper','2':'player','3':'referee'},adaptive='Skip at 40 ms or more since arrival at decode readiness, never twice in a row.',
        scope='Single shot. No broadcast gate, team or formation. Source is paced JPEGs, with a second decode for anchors. Model load and blank warmup excluded.',
        latency='Scheduled arrival to flushed JSONL. Clock stamps are UTC immediately before serialization. Blank records counted in record latency only.',
        output='xy = projected detector box bottom centre, metres from pitch centre. No position carry-over. Anonymous track ID, visibility by detection, confidence, detector class.',
        quality='All 750 frames. Per-frame max-cardinality match up to 2 m, global association at 2 m. Median of per-frame median errors on IoU >= .5 matched boxes. No official GS-HOTA claim.')
    tracker.dump(out/'settings.json',settings)
    print('Warming up NBJW on',settings['gpu'])
    proc=subprocess.Popen([str(pilot/'.venv/bin/python'),'-u',str(out/'anchor.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    by_step={}
    try:
        require(receive(proc)=='ready','Calibration setup failed')
        with ThreadPoolExecutor(max_workers=3) as pool:
            for step in steps:
                infer=tracker.make_dark((1080,1920,3))
                by_step[step]=run(step,files,proc,infer,pool)
                del infer
        proc.stdin.write('null\n')
        proc.stdin.flush()
        require(proc.wait(timeout=60)==0,'Camera worker failed')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    report(files,labels,by_step)
if __name__=='__main__':main()
PY
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export YOLO_AUTOINSTALL=false
nohup .venv/bin/python -u "$dest/run.py" > "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Pitch core | PID $pid | Ctrl+C stops the display only"
echo "Check later with tail -n 20 ~/soccer_tracking/$dest/run.log"
tail -n 3 --pid="$pid" -f "$dest/run.log"
wait "$pid"
)

