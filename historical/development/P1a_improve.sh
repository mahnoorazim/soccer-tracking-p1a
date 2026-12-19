#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
test -x .venv/bin/python || { echo "Project environment missing"; exit 1; }
dest=$(mktemp -d results/p1a_improve_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
from pathlib import Path
from collections import Counter
import csv, sys, shutil, json, os, tempfile, subprocess, zipfile, hashlib, gc, importlib.util, traceback
import cv2,numpy as np
work=Path(__file__).resolve().parent
root=Path.cwd()
src=root/'results/loose4_live_yrZpLqKb'
gs=root/'results/frozen_gsr_V8T97i35'
bc=root/'results/frozen_broadcast_oDmqXqs8'
ann=root/'resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json'
cues=root/'results/replay_cues_r1P8ftIM/cues.npz'
valid=['SNGS-021','SNGS-039','SNGS-078','SNGS-022','SNGS-040']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    if not rows:return
    with p.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def need(x,msg):
    if not x:raise RuntimeError(msg)
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def pct(x,y):return round(100*x/y,2) if y else 'NA'
def misses(name,rr,center):
    n=len(rr)
    need(n==len(center) and not n%25,'Window length')
    valid=np.asarray(center).reshape(-1,25).all(1)
    by=np.zeros(n//25,int)
    def reason(r):
        if r['state']!='live':return 'gate'
        if int(r['skip']):return 'skip'
        if not int(r['raw_boxes']):return 'empty'
        if not int(r['boxes']):return 'filtered'
        if not int(r['mapped']):return 'no_map'
        if not int(r['positions']):return 'no_xy'
        if float(r['latency_ms'])>2000:return 'late'
        return 'ok'
    for i,r in enumerate(rr):
        sec=int(float(r['output_s']))
        if center[i] and sec<len(by) and int(r['positions']) and float(r['latency_ms'])<=2000:by[sec]+=1
    ans=[]
    for s in np.where(valid&(by<10))[0]:
        ct=Counter(reason(r) for r in rr[25*s:25*s+25])
        ans.append(dict(run=name,second=int(s),emissions=int(by[s]),**{k:ct[k] for k in ('gate','skip','empty','filtered','no_map','no_xy','late','ok')}))
    return ans
def audit():
    # Read-only. No test output informs an inference parameter.
    rows=[]
    clips=read(gs/'settings.json')['clips']['test']
    need(len(clips)==49,'Unexpected test clip count')
    for c in clips:
        rr=table(gs/(c+'.csv'));need(len(rr)==750,'Partial timing '+c)
        rows+=misses(c,rr,[True]*750)
    old=load('labels_only',src/'gate.py')
    tags,_=old.labels(ann,28500,39000)
    center=np.zeros(67500,bool);center[28500:]=np.array(tags)=='live_center'
    other=misses('later',table(bc/'half.csv'),center)
    save(work/'missed_seconds.csv',rows+other)
    lines=[]
    for name,rr,total in [('GSR',rows,85),('broadcast',other,21)]:
        need(len(rr)==total,'Check the original second convention for '+name+' '+str(len(rr)))
        lines.append(name+' missed '+str(len(rr))+' seconds | input frame counts '+str({k:sum(r[k] for r in rr) for k in list(rr[0])[3:]}))
    lines.append('GSR missed seconds by clip '+str(Counter(r['run'] for r in rows).most_common()))
    lines.append('Input reasons and emission bins may differ at boundaries. No test retuning.')
    (work/'audit.txt').write_text('\n'.join(lines));print(*lines,sep='\n')

def swap(p,old,new):
    s=p.read_text();need(s.count(old)==1,'Version mismatch in '+p.name+': '+old[:50])
    p.write_text(s.replace(old,new))
def prepare(d,mode):
    cfg=read(src/'settings.json')
    for k,h in cfg['code'].items():
        if k=='run.py':continue
        need(Path(k).name==k and k.endswith('.py') and sha(src/k)==h,'Changed source '+k)
        shutil.copyfile(src/k,d/k)
    shutil.copyfile(work/'upgrade.py',d/'upgrade.py')
    tr=d/'tracker.py';en=d/'engine.py'
    if mode in ['low','enhanced']:
        # Restore the low-confidence association band without lowering track initiation.
        swap(tr,'verbose=False,conf=.25,iou=.7','verbose=False,conf=.10,iou=.7')
    if mode=='generic':
        need((root/'models/yolo11s.pt').is_file(),'Missing YOLO11s')
        raw=tr.read_text()
        i=raw.index('    model=YOLO(str(weights))');j=raw.index('    for _ in range(5):detect(',i)
        tr.write_text(raw[:i]+'''    model=YOLO('models/yolo11s.pt')
    check(model.names[0]=='person','Expected person class')
    people={2}
    def detect(im):
        v=model.predict(im,imgsz=640,device=0,classes=[0],verbose=False,conf=.25,iou=.7)[0].boxes.data.cpu().numpy().copy()
        v[:,5]=2
        return v
'''+raw[j:])
    if mode=='enhanced':
        swap(d/'team.py','class Teams:', 'from upgrade import shirt\nclass Teams:')
        swap(d/'motion.py','def motion(a,b,S,Sinv):','def projective(a,b,S,Sinv):')
        with (d/'motion.py').open('a') as f:f.write("""
from upgrade import fallback
def motion(a,b,S,Sinv):
    m=projective(a,b,S,Sinv)
    return fallback(a,b,S,Sinv) if m is None else m
""")
        ga=d/'gate.py'
        swap(ga,'        self.model=model','        self.model=model\n        from upgrade import Confirm\n        self.confirm=Confirm() if model is not None else None\n        self.overrides=0')
        swap(ga,'        if self.in_replay:\n            state=', '''        override=False
        if self.confirm is not None:
            override=self.confirm.step(im,i,hit,self.in_replay,self.last_logo,cut)
        if override:self.overrides+=1
        if self.in_replay and not override:
            state=''')
        swap(en,'    state=gate.Gate(model)','    from upgrade import wide\n    last_strong=-100\n    state=gate.Gate(model)')
        swap(en,'            filter_ms=(pc()-t)*1000','''            if reset or not passed:last_strong=-100
            keep=bool(detect and wide(boxes,img.shape,green,i-last_strong<=5))
            if keep and len(boxes)>=4:last_strong=i
            filter_ms=(pc()-t)*1000''')
        swap(en,'    output.with_suffix(\'.part\').replace(output)',"""    print('Overlay override candidates',state.overrides)
    output.with_suffix('.part').replace(output)""")
    return cfg

def evaluate_team(label,c,rr,folder,core):
    from collections import defaultdict
    gt=read(label)
    ims=sorted(gt['images'],key=lambda im:int(Path(im['file_name']).stem))
    by=defaultdict(list);ct=Counter()
    for a in gt['annotations']:
        b=a.get('bbox_image'); attr=a.get('attributes') or {}
        if a.get('supercategory')!='object' or not b or attr.get('role')=='ball':continue
        x,y=b['x'],b['y']
        by[str(a['image_id'])].append(dict(box=[x,y,x+b['w'],y+b['h']],team=attr.get('team'),role=attr.get('role')))
    def target(g):return g['role'] in ('player','goalkeeper') and g['team'] in ('left','right')
    with (folder/(c+'.jsonl')).open() as f:
        for i,im in enumerate(ims):
            rec=json.loads(next(f))
            if not all(im.get(k) for k in ('has_labeled_person','has_labeled_pitch','has_labeled_camera')):continue
            g=by[str(im['image_id'])]
            ct['ref_team']+=sum(map(target,g))
            if float(rr[i]['latency_ms'])>2000:continue
            ps=[p for p in rec['tracks'] if p['xy'] is not None]
            if not g or not ps:continue
            a=core.ious(g,ps)
            for j,k in zip(*core.match(a,a>=.5)):
                if not target(g[j]) or ps[k]['team'] is None:continue
                ct['assigned']+=1
                if g[j]['team']==ps[k]['team']:
                    ct['correct']+=1
                    ct['slotted']+=int(ps[k]['role_slot'] is not None)
    return {k:ct[k] for k in ['ref_team','assigned','correct','slotted']}

def trial(mode):
    d=work/mode;d.mkdir(exist_ok=True)
    cfg=prepare(d,mode)
    sys.path.insert(0,str(d))
    import core, engine, gate, upgrade
    old=load('loose',src/'run.py');old.core=core;old.engine=engine
    cv2.setNumThreads(2)
    video=Path(cfg['broadcast'])
    need(sha(ann)==cfg['camera_labels'] and sha(cues)==cfg['template'],'Broadcast settings changed')
    need(video.is_file() and cfg['first']==19500 and cfg['frames']==9000,'Input file mismatch')
    with np.load(cues,allow_pickle=False) as z:model=z['template'].copy(),float(z['logo_threshold'])
    tags,_=gate.labels(ann,19500,9000)
    if mode=='enhanced' and not (d/'overlay.npz').exists():upgrade.fit(gate,video,ann)
    elif mode=='enhanced':
        with np.load(d/'overlay.npz',allow_pickle=False) as f:need('enabled' in f,'Incomplete overlay')
    record=dict(mode=mode,src=sha(src/'settings.json'),script=sha(Path(__file__)),modules={p.name:sha(p) for p in d.glob('*.py')},
         overlay=sha(d/'overlay.npz') if (d/'overlay.npz').is_file() else None,
         generic_model=sha(Path('models/yolo11s.pt')) if mode=='generic' else None,
         validation=valid,dev=[c for c,g,key in cfg['clips']],protocol='Compare monitored repeated footage only, same .25 track threshold, latency scheduled to flush. Low changes detector floor only. Enhanced adds shirt features, affine rescue, view filter, score graphic. Generic uses COCO person mapped to player. No frozen test inference.')
    setup=d/'plan.json'
    if setup.exists():need(read(setup)==record,'Configuration changed on resume')
    else:setup.write_text(json.dumps(record,indent=2))
    proc=None
    if mode!='saved':
        import tracker
        print('Device',tracker.torch.cuda.get_device_name())
        proc=subprocess.Popen([str(core.pilot/'.venv/bin/python'),'-u',str(d/'anchor.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    def clean(name,n):
        p=d/(name+'.csv');q=d/(name+'.jsonl')
        if p.is_file() and q.is_file() and len(table(p))!=n:p.replace(p.with_suffix('.partial'))
    scores=[];bad=[]
    try:
        if proc:need(core.receive(proc)=='ready','Calibration worker failed')
        with zipfile.ZipFile(old.archive) as z:
            keys={Path(k).parent.name:k for k in z.namelist() if k.endswith('/Labels-GameState.json')}
            jobs=[('dev',c,key) for c,g,key in cfg['clips']]+[('valid',c,keys[c]) for c in valid]
            need(len(set(c for _,c,_ in jobs))==9,'Unexpected clip set')
            for cohort,c,key in jobs:
                old.out=d
                with tempfile.TemporaryDirectory(dir=d) as tmp:
                    files,take,gt=old.data(z,c,key,Path(tmp))
                    label=d/(c+'_labels.json')
                    baseline=src if cohort=='dev' else gs
                    ref=src/(c+'_labels.json') if cohort=='dev' else gs/'labels'/'valid'/c/'Labels-GameState.json'
                    need(sha(ref)==sha(label),'Reference mismatch '+c)
                    old.out=baseline if mode=='saved' else d
                    if mode=='saved':rows=table(baseline/(c+'.csv'))
                    else:
                        clean(c,750)
                        rows=old.stream(c,750,0,lambda i:cv2.imread(str(files[i])),None,proc,(1080,1920,3),Path(tmp)/'frame.npy')
                    need(len(rows)==750,'Incomplete '+c)
                    vals=old.score(c,rows,take,gt)[-1]
                    need(vals['ms']==2000,'Deadline mismatch')
                    timing,_=old.timing(c,rows,['live_center']*750)
                    extra=evaluate_team(label,c,rows,old.out,core)
                    rec=dict(mode=mode,cohort=cohort,**vals,**timing,**extra)
                    scores.append(rec)
                    bad+=misses(c,rows,[True]*750)
                    save(d/'comparison.csv',scores)
                    print(mode,c,'F1',rec['F1'],'IDF1',rec['motion_IDF1'],'team/all',pct(extra['correct'],extra['ref_team']),'10Hz',timing['sec_10pos'],'/30',flush=True)
                gc.collect()
                if proc:tracker.torch.cuda.empty_cache()
        if mode!='low':
            old.out=src if mode=='saved' else d
            if mode=='saved':br=table(src/'broadcast.csv')
            else:
                clean('broadcast',9000)
                with tempfile.TemporaryDirectory(dir=d) as tmp:
                    cap=gate.open_at(video,19500)
                    shape=(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),3)
                    try:br=old.stream('broadcast',9000,19500,lambda i:gate.decode(cap,19500+i),model,proc,shape,Path(tmp)/'frame.npy')
                    finally:cap.release()
            need(len(br)==9000,'Incomplete broadcast')
            old.check_records('broadcast',br,19500,False)
            tm,groups=old.timing('broadcast',br,tags)
            need(tm['eligible_sec']==170,'Live view label mismatch')
            save(d/'views.csv',groups);save(d/'broadcast_timing.csv',[tm])
            bad+=misses('broadcast',br,np.array(tags)=='live_center')
        if bad:save(d/'misses.csv',bad)
        if proc:
            proc.stdin.write('null\n');proc.stdin.flush()
            need(proc.wait(timeout=60)==0,'Worker failure')
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    (d/'DONE').write_text('completed\n')

def report():
    lines=['=== P1A IMPROVEMENT SUMMARY ===']
    for name in ['audit.txt','m7.txt']:
        if (work/name).is_file():lines.append((work/name).read_text().strip())
    tab=[];btab=[]
    for mode in ['saved','low','enhanced','generic']:
        d=work/mode
        if not (d/'DONE').exists():continue
        for cohort in ['dev','valid']:
            rows=[r for r in table(d/'comparison.csv') if r['cohort']==cohort]
            def total(k):return sum(int(r[k]) for r in rows)
            def avg(k):return round(float(np.mean([float(r[k]) for r in rows])),3)
            tab.append(dict(mode=mode,group=cohort,F1=avg('F1'),IDF1=avg('motion_IDF1'),
                team_assigned_pct=pct(total('correct'),total('assigned')),team_all_pct=pct(total('correct'),total('ref_team')),
                team_and_slot=total('slotted'),pos10=total('sec_10pos'),slot10=total('sec_10full'),sec=30*len(rows),mean_p95_ms=avg('record_p95_ms'),max_ms=max(float(r['max_ms']) for r in rows),late=total('late_records')))
        if mode=='low':continue
        groups={r['group']:r for r in table(d/'views.csv')}
        t=table(d/'broadcast_timing.csv')[0]
        btab.append(dict(mode=mode,**{k:groups[k]['pos_by2s'] for k in ['live_center','live_side','live_closeup','replay','staff','other']},
            replay_boxes=groups['replay']['box_frames'],staff_boxes=groups['staff']['box_frames'],pos10=t['sec_10pos'],slot10=t['sec_10full'],p95_ms=t['record_p95_ms'],max_ms=t['max_ms'],late=t['late_records']))
    if tab:
        save(work/'paired.csv',tab)
        lines+=['4 dev + 5 prior validation clips. Equal clip means at 2m / 2s. Team counts pooled. Slot availability only.',(work/'paired.csv').read_text().strip()]
    if btab:
        save(work/'views.csv',btab)
        lines+=['Same broadcast 13-19 | timely positions by view | replay/staff boxes all | 170 full center seconds',(work/'views.csv').read_text().strip()]
    lines+=['Saved original vs new runs. Low changes confidence floor only. Enhanced bundles changes. Generic is YOLO11s person-only with common tracker, no true class inference. No independent test gain claimed.']
    return lines

if __name__=='__main__':
    if len(sys.argv)>1:
        if sys.argv[1]=='audit':sys.path.insert(0,str(src));audit()
        else:trial(sys.argv[1])
    else:
        fail=[]
        for stage in ['audit','saved','low','enhanced','generic','m7']:
            if stage in ('audit','m7'):
                if (work/(stage+'.txt')).exists():continue
            elif (work/stage/'DONE').exists():continue
            print('=== Starting',stage,'===',flush=True)
            cmd=[sys.executable,'-u',str(work/'m7.py')] if stage=='m7' else [sys.executable,'-u',str(Path(__file__).resolve()),stage]
            if subprocess.run(cmd).returncode:fail.append(stage)
        lines=report()+['Stages needing attention '+str(fail),'Saved '+str(work)]
        (work/'summary.txt').write_text('\n'.join(lines)+'\n');print(*lines,sep='\n',flush=True)
        sys.exit(int(bool(fail)))
PY
cat > "$dest/upgrade.py" <<'PY'
"""Streaming additions. No test or camera labels at inference."""
import numpy as np, cv2
from collections import deque
from pathlib import Path
out=Path(__file__).resolve().parent

def shirt(im,box):
    # Describe brightness and normalized colour separately to resist shadows.
    x,y,r,b=box; h=b-y;w=r-x
    if w<4 or h<10:return None
    a=im[max(0,int(y+.16*h)):min(len(im),int(y+.52*h)+1),
         max(0,int(x+.20*w)):min(im.shape[1],int(x+.80*w)+1)]
    if a.size<24:return None
    rgb=a.reshape(-1,3)[:,::-1].astype(np.float32)
    R,G,B=rgb.T
    clean=rgb[~((G>R+8)&(G>B+6))]
    if len(clean)>=max(6,.22*len(rgb)):rgb=clean
    light=rgb.mean(1)
    chroma=(rgb-light[:,None])/(light[:,None]+35.)
    # Retain saturated areas even on striped shirts.
    lum=np.sort(light)
    tone=lum[(np.array([.2,.5,.8])*(len(lum)-1)).astype(int)]
    s=np.sort(chroma,axis=0)
    col=s[(np.array([.15,.5,.85])*(len(s)-1)).astype(int)]
    return np.r_[.23*tone,72*col.ravel()]

def fallback(a,b,S,Sinv):
    # A restricted similarity transformation when a projective update failed.
    # Never simply reuse the previous map.
    z=cv2.goodFeaturesToTrack(a,300,.008,7)
    if z is None or len(z)<20:return None
    t,m,_=cv2.calcOpticalFlowPyrLK(a,b,z,None,winSize=(17,17),maxLevel=3)
    if t is None:return None
    back,k,_=cv2.calcOpticalFlowPyrLK(b,a,t,None,winSize=(17,17),maxLevel=3)
    if back is None:return None
    use=(m.ravel()>0)&(k.ravel()>0)&(np.linalg.norm((back-z).reshape(-1,2),axis=1)<1.)
    if use.sum()<18:return None
    x=z[use].reshape(-1,2);y=t[use].reshape(-1,2)
    M,mask=cv2.estimateAffinePartial2D(y,x,method=cv2.RANSAC,ransacReprojThreshold=1.7)
    if M is None or mask is None or not np.isfinite(M).all() or mask.sum()<16 or mask.mean()<.55:return None
    ok=mask.ravel()>0
    if np.ptp(y[ok,0])<100 or np.ptp(y[ok,1])<45:return None
    if not (.97<=np.linalg.norm(M[:,0])<=1.03 and abs(M[1,0])<.025 and np.linalg.norm(M[:,2])<35):return None
    return Sinv@np.vstack([M,[0,0,1]])@S

def feature(im):
    # Top quarter of frame. Fixed-position high-contrast strokes of score graphic.
    t=cv2.resize(im[:im.shape[0]//4],(640,90),interpolation=cv2.INTER_AREA)
    a=cv2.cvtColor(t,cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.clip((a-cv2.GaussianBlur(a,(5,5),1.05))/18.,-1,1)

def fit(gate,video,labels):
    # 04:00-07:00 only. Every fifth frame. No fitting on scored windows.
    cap=gate.open_at(video,6000)
    tags,_=gate.labels(labels,6000,4500)
    x=[];y=[]
    try:
        for i in range(4500):
            im=gate.decode(cap,6000+i)
            if i%5==0 and tags[i] in ('live_center','replay'):
                x.append(feature(im));y.append(tags[i]=='live_center')
    finally:cap.release()
    x=np.stack(x); y=np.asarray(y)
    if min(y.sum(),(~y).sum())<20:raise ValueError('Too few early labels')
    a=x[y].mean(0); b=x[~y].mean(0)
    d=np.sign(a)*(a-b)
    mask=(np.abs(a)>.32)&(d>.19)
    mask &= cv2.boxFilter(mask.astype(np.float32),-1,(9,7),normalize=False)>=6
    row,col=np.where(mask)
    vec=a[mask].copy();vec/=max(.001,float(vec@vec))
    score=x[:,row,col]@vec
    lo=float(np.quantile(score[y],.15));hi=float(np.max(score[~y]))
    enabled=bool(len(row)>=20 and lo-hi>.04)
    threshold=(lo+hi)/2
    np.savez(out/'overlay.npz',row=row,col=col,vec=vec,enabled=enabled,threshold=threshold)
    print('Overlay trained on 04-07 only | enabled',enabled,'| pixels',len(row),'| live p15/replay max',round(lo,4),round(hi,4))
    return enabled

class Confirm:
    def __init__(self):
        self.votes=deque(maxlen=10); self.enabled=False
        with np.load(out/'overlay.npz',allow_pickle=False) as z:
            self.enabled=bool(z['enabled']);self.th=float(z['threshold'])
            self.r=z['row'];self.c=z['col'];self.vec=z['vec']
    def step(self,img,i,hit,in_replay,last_logo,cut):
        if hit or cut or not in_replay:self.votes.clear()
        if not self.enabled or not in_replay or i-last_logo<12:return False
        self.votes.append(float(feature(img)[self.r,self.c]@self.vec)>self.th)
        return len(self.votes)==10 and sum(self.votes)>=9

def wide(boxes,shape,green,was_kept):
    # Reject close views dominated by tall boxes. Allow a three-person wide
    # view only with clear turf, horizontal spread and prior accepted output.
    if len(boxes)<3 or green<.30:return False
    h,w=shape[:2]
    heights=np.array([(b[4]-b[2])/h for b in boxes])
    span=np.ptp([(b[1]+b[3])/(2*w) for b in boxes])
    med=np.median(heights)
    if med>.195 or (med>.135 and span<.38):return False
    if len(boxes)>=4:return True
    return was_kept and med<.135 and span>.31 and green>.55
PY
cat > "$dest/m7.py" <<'PY'
"""Fixed panorama only. Link anonymous IDs online on identical saved boxes."""
from run import load,work,need,read,table,save,root
from math import hypot
import json, os
from pathlib import Path
src=root/'results/panorama_mXj1R3Rk'
prior=root/'results/m7_sensitivity_REZMKZ62'

class Stitch:
    def __init__(self):
        self.active={};self.owner={};self.serial=0;self.joins=0
    def step(self,i,tracks):
        pts={}
        for p in tracks:
            k,x,y,r,b,_,cls=p[:7]
            if int(cls) not in (1,2):continue
            pts[int(k)]=((x+r)/2,b,max(5,b-y),int(cls))
        need(len(pts)==sum(int(t[6]) in (1,2) for t in tracks),'Repeated raw ID')
        self.active={k:v for k,v in self.active.items() if i-v[0]<=35}
        # Prefer an existing association and never steal an active identity.
        left={};right={}
        for k,(x,y,h,cls) in pts.items():
            if k in self.owner:continue
            for a,(j,prev,u,v,oldh,cl,vx,vy,age) in self.active.items():
                if prev in pts or cl!=cls or not .65<h/oldh<1.55 or age<3:continue
                gap=i-j;scale=(h+oldh)/2
                err=hypot(x-u-vx*min(gap,20),y-v-vy*min(gap,20))/scale
                limit=min(.70,.20+.018*gap)
                if err>limit or hypot(x-u,y-v)/scale>.25+.078*gap:continue
                dist=err+.12*abs(h/oldh-1)+.003*gap
                left.setdefault(k,[]).append((dist,a))
                right.setdefault(a,[]).append((dist,k))
        def unique(opts):
            s=sorted(opts)
            return s[0][1] if len(s)==1 or s[1][0]-s[0][0]>.16 else None
        for k,options in left.items():
            a=unique(options)
            if a is None or unique(right[a])!=k:continue
            old=self.active[a][1]
            del self.owner[old]
            self.owner[k]=a;self.joins+=1
        changed=[]
        for p in tracks:
            if int(p[6]) not in (1,2):changed.append(p);continue
            k=int(p[0]);x,y,h,cls=pts[k]
            if k not in self.owner:
                self.serial+=1;self.owner[k]=self.serial
            a=self.owner[k];vx=vy=0.;age=0
            if a in self.active:
                j,_,u,v,_,_,dx,dy,age=self.active[a]
                vx=.75*dx+.25*(x-u)/(i-j);vy=.75*dy+.25*(y-v)/(i-j)
                damp=max(1.,hypot(vx,vy)/(.068*h))
                vx/=damp;vy/=damp
            self.active[a]=(i,k,x,y,h,cls,vx,vy,age+1)
            # Negative space is unused. Offset IDs to keep refs and non-target classes distinct.
            changed.append([100000000+a,*p[1:]])
        need(len(set(int(p[0]) for p in changed))==len(changed),'Linked identity collision')
        return changed

def main():
    d=work/'panoramic';d.mkdir(exist_ok=True)
    st=load('original_m7',src/'run.py');sc=load('sens_m7',prior/'run.py')
    st.out=sc.out=d
    cfg=read(src/'settings.json');orig=read(src/'metrics.json')
    lab=root/'data/soccertrack_v2'/cfg['revision']/cfg['annotations']
    need(sc.sha(lab)==cfg['annotation_sha'] and cfg['frames']==67625,'Different M7 files')
    # Finish linking before loading any annotations. Same box coordinates, scores and order.
    new=d/'linked.jsonl'
    linker=Stitch()
    with (src/'tracks.jsonl').open() as f,new.with_suffix('.part').open('w') as out:
        for i,line in enumerate(f):
            r=json.loads(line)
            need(r['frame0']==i,'Frame order changed')
            t=linker.step(i,r['tracks'])
            need(len(t)==len(r['tracks']) and all(p[1:]==q[1:] for p,q in zip(t,r['tracks'])),'Boxes changed')
            out.write(json.dumps(dict(frame0=i,tracks=t))+'\n')
            if (i+1)%15000==0:print('M7 linked',i+1,flush=True)
    need(i+1==cfg['frames'],'Incomplete M7')
    new.with_suffix('.part').replace(new)
    refs,_,_=sc.scan(lab,cfg['frames'],cfg['width'],cfg['height'])
    m,_=st.score(refs,new,25)
    counts,rows,blocks,drift=sc.measure(refs,new,25)
    need(all(m[k]==orig[k]==counts[k] for k in ('pred','ref')),'Different M7 denominators')
    save(d/'foot_metrics.csv',rows);save(d/'foot_blocks.csv',blocks);save(d/'foot_lag.csv',drift)
    lines=['M7 exploratory | identical player boxes | motion joins '+str(linker.joins),
        'IoU .50 raw -> linked | '+', '.join(k+' '+str(orig[k])+' -> '+str(m[k]) for k in ('IDF1','switches','pred_ids'))]
    base=table(prior/'metrics.csv');lag=table(prior/'persistence.csv')
    lines.append('radius,old_IDF1,new_IDF1,old_switches,new_switches,old_same5,new_same5,old_same30,new_same30')
    for v in rows:
        radius=v['radius_px']
        old=next(r for r in base if int(r['radius_px'])==radius)
        need(int(old['matches'])==v['matches'],'Foot matches changed')
        seq=[radius,old['local_IDF1'],v['local_IDF1'],old['switches'],v['switches']]
        for t in [5,30]:
            a,b=[next(r for r in data if int(r['radius_px'])==radius and int(r['lag_s'])==t) for data in [lag,drift]]
            need(int(a['matched_pairs'])==int(b['matched_pairs']),'Matched endpoints changed')
            seq.extend([a['conditional_pct'],b['conditional_pct']])
        lines.append(','.join(map(str,seq)))
    lines.append('Fixed panoramic, same M7 half. No genuine re-entry events available. No live timing.')
    (work/'m7.txt').write_text('\n'.join(lines));print(*lines,sep='\n')
if __name__=='__main__':main()
PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running. Check with tail -n 25 $d/run.log"; exit 1; }
touch "$d/run.log"
nohup .venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "P1a improvement run | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 30 $d/run.log"
echo "After interruption, resume the same folder with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
