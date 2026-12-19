(
set -eu
umask 077
cd "$HOME/soccer_tracking"
test -x .venv/bin/python && test -s results/p1a_map_WOFAwLw1/settings.json || { echo "Missing environment or map run"; exit 1; }
dest=$(mktemp -d "$PWD/results/p1a_drift_XXXXXXXX")
echo "Run directory $dest"
cat > "$dest/audit.py" <<'PYFILE'
"""P1-a output diagnostics. Never reads a test clip or label file. No reference accuracy."""
from pathlib import Path
from collections import Counter
import csv,sys,json,hashlib,os,shutil,zipfile,traceback
import cv2,numpy as np
out=Path(__file__).resolve().parent
run=Path.cwd()/'results/p1a_map_WOFAwLw1'
archive=Path.cwd()/'resources/p1a_dec13/data/SN-GSR-2024/valid.zip'
clips=['SNGS-'+k for k in ('021','039','078','022','040','024','025','042','043','080','081')]
arms=['base50','guard125','guard250']
focus='SNGS-080'
def need(yes,msg):
    if not yes:raise RuntimeError(msg)
def data(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rr):
    if not rr:return
    p=out/(name+'.csv');t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    t.replace(p)
def quant(v):
    return [round(float(x),3) for x in np.percentile(v,[50,90,100])] if len(v) else 'NA'
def old(c):
    with (run/(c+'.csv')).open() as f:clock=list(csv.DictReader(f))
    with (run/(c+'.jsonl')).open() as f:log=[json.loads(s) for s in f]
    need(len(log)==len(clock)==750,c+' length')
    for i,(r,t) in enumerate(zip(log,clock)):
        need(r['frame0']==int(t['frame0'])==i and r['wall_time_unix_ns']==int(t['wall_time_unix_ns']),c+' clock')
        need(0<=float(t['latency_ms'])<250 and abs(1000*(float(t['output_s'])-i/25)-float(t['latency_ms']))<.02,c+' delay')
    return log,clock
def people(r,m):
    q=r['tracks'] if m=='base50' else r['alternatives'][m]
    return [p for p in q if p['cls'] in (1,2) and p['xy'] is not None]
def audit(strict=True):
    hist=np.zeros((3,len(clips),30,6),int)
    keys=['pg','five_pg','ten_pg','team','slot','ten_slots']
    extra=[];by=[];dif=[]
    for j,c in enumerate(clips):
        log,clock=old(c)
        for i,(r,t) in enumerate(zip(log,clock)):
            sec=int(float(t['output_s']))
            counts=[]
            for k,arm in enumerate(arms):
                ps=people(r,arm)
                tm=sum(p['team'] is not None for p in ps)
                slot=sum(p['team'] is not None and p['role_slot'] is not None for p in ps)
                counts.append(len(ps))
                if 0<=sec<30:hist[k,j,sec]+=[len(ps)>0,len(ps)>=5,len(ps)>=10,tm>0,slot>0,slot>=10]
            if counts[2]>counts[0]:
                need(counts[0]==0 and r['extended_from'] is not None and t['reason']=='extended','Unexplained addition')
                age=i-r['extended_from']
                need(0<age<=250 and age==int(t['extension_age']),'age')
                extra.append(dict(clip=c,frame0=i,sec=sec,age=age,pg=counts[-1],team=tm,slot=slot,also125=int(counts[1]>0)))
            if t['key_diff_m']!='':dif.append(float(t['key_diff_m']))
        for s in range(30):
            by.append(dict(clip=c,second=s,**{arm+'_'+key:int(hist[k,j,s,v]) for k,arm in enumerate(arms) for v,key in enumerate(keys)}))
    save('seconds',by);save('extensions',extra)
    z=(hist>=10).sum(axis=(1,2))
    if strict:
        need(z[:,0].tolist()==[323,326,330] and z[:,4].tolist()==[318,321,325],'Check earlier counts')
        need(len(extra)==187 and sum(x['pg'] for x in extra)==1825,'Not the reported run')
    short=[r for r in by if r['guard250_slot']<10]
    save('slot_misses',short)
    lines=['Seconds with 10+ timely emissions | PG,5+ PG,10+ PG,team,slot,10+ slots per emission']
    for k,n in enumerate(arms):lines.append(n+' '+str(z[k].tolist()))
    lines+=['Guard250 slot misses | clip,second,PG emissions,with team,with slot']
    for r in short[:8]:
        lines.append(','.join(str(r[key]) for key in ('clip','second','guard250_pg','guard250_team','guard250_slot')))
    lines+=['Added frames by clip '+str(dict(Counter(x['clip'] for x in extra))),
            'Key check differences in m | count, median/p90/max '+str(len(dif))+' '+str(quant(dif))]
    for lower,upper in [(1,125),(126,250)]:
        sub=[p for p in extra if lower<=p['age']<=upper]
        if sub:lines.append('Age %d-%d frames | %d frames, %d PG observations, %d with team and slot'%(min(q['age'] for q in sub),max(q['age'] for q in sub),len(sub),sum(q['pg'] for q in sub),sum(q['slot'] for q in sub)))
    return lines,extra

class Images:
    def __init__(self,z):
        self.z=z
        keys=[k for k in z.namelist() if k.endswith('/img1/000001.jpg')]
        self.prefix={}
        for c in clips:
            paths=[k[:-10] for k in keys if Path(k).parts[-3]==c]
            need(len(paths)==1,c+' images')
            self.prefix[c]=paths[0]
    def image(self,c,i):
        key=self.prefix[c]+('%06d.jpg'%(i+1))
        a=cv2.imdecode(np.frombuffer(self.z.read(key),np.uint8),cv2.IMREAD_COLOR)
        need(a is not None and a.shape==(1080,1920,3),'image '+key)
        return a

def project(H,xy):
    q=np.column_stack([xy,np.ones(len(xy))])@H.T
    if (np.abs(q[:,2])<1e-9).any() or not np.isfinite(q).all():return None
    return q[:,:2]/q[:,2:]
def unpack(r,extra=False):
    if extra:pos={p['raw_id']:p['xy'] for p in r['alternatives']['guard250']}
    else:pos={p['id']:p['xy'] for p in r['tracks'] if p['xy'] is not None}
    ps=[p for p in r['tracks'] if p['id'] in pos]
    feet=np.array([[(p['box'][0]+p['box'][2])/2,p['box'][3]] for p in ps],float).reshape(-1,2)
    xy=np.array([pos[p['id']] for p in ps],float).reshape(-1,2)
    return feet,xy
def decode_H(r,extra=False):
    # Recover the recorded transform, using exact point correspondences. This residual
    # checks numerical reconstruction only and cannot measure camera accuracy.
    a,b=unpack(r,extra)
    if len(a)<5 or cv2.contourArea(cv2.convexHull(a.astype(np.float32)))<1000:return None
    H,_=cv2.findHomography(a,b,0)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H)!=3:return None
    v=project(H,a)
    return H if v is not None and np.linalg.norm(v-b,axis=1).max()<.002 else None

def landmarks(im,r,sift):
    # Keep likely ground texture and field markings. Exclude boxes before feature matching.
    a=cv2.resize(im,(1280,720),interpolation=cv2.INTER_AREA)
    mask=cv2.inRange(cv2.cvtColor(a,cv2.COLOR_BGR2HSV),(28,25,28),(96,255,255))
    mask=(cv2.blur(mask,(35,35))>143).astype(np.uint8)*255
    mask[:55]=0;mask[-20:]=0;mask[:,:20]=0;mask[:,-20:]=0
    for p in r['tracks']:
        x,y,u,v=np.rint(np.array(p['box'])*2/3).astype(int)
        cv2.rectangle(mask,(int(x)-12,int(y)-12),(int(u)+12,int(v)+12),0,-1)
    kp,desc=sift.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),mask)
    return np.array([k.pt for k in kp],float).reshape(-1,2)*1.5,desc
def compare(ref,now,H0,H1):
    # Fit the image-to-image geometry without using any output pitch coordinates.
    # The homography is used only to filter inconsistent matches, never to change the map.
    a,x=ref;b,y=now
    r=dict(status='few_matches',pairs=0,inliers=0,med_m='',q90_m='')
    if x is None or y is None or min(len(x),len(y))<10:return r
    def accepted(s,t):
        return {p.queryIdx:p.trainIdx for p,q in cv2.BFMatcher().knnMatch(s,t,k=2) if p.distance<.78*q.distance}
    ab=accepted(x,y);ba=accepted(y,x)
    pairs=[(i,j) for i,j in ab.items() if ba.get(j)==i];r['pairs']=len(pairs)
    if len(pairs)<12:return r
    p,q=zip(*pairs);u=a[list(p)];v=b[list(q)]
    F,keep=cv2.findHomography(u,v,cv2.RANSAC,3.,maxIters=1500,confidence=.995)
    if F is None or keep is None:return r
    ok=keep.ravel().astype(bool);r['inliers']=int(ok.sum());r['status']='weak_support'
    if ok.sum()<12 or ok.mean()<.50:return r
    for pts in (u[ok],v[ok]):
        if np.ptp(pts[:,0])<300 or np.ptp(pts[:,1])<90 or cv2.contourArea(cv2.convexHull(np.float32(pts)))<25000:return r
    r['status']='no_map'
    if H0 is None or H1 is None:return r
    m0=project(H0,u[ok]);m1=project(H1,v[ok])
    if m0 is None or m1 is None:return r
    d=np.linalg.norm(m0-m1,axis=1)
    r.update(status='ok',med_m=round(float(np.median(d)),4),q90_m=round(float(np.percentile(d,90)),4))
    return r
def direct(images,extra):
    c=focus
    log,_=old(c)
    ix=[q['frame0'] for q in extra if q['clip']==c]
    if not ix:return ['No extensions in '+c]
    if not hasattr(cv2,'SIFT_create'):return ['SIFT unavailable. No direct matches checked.']
    s=cv2.SIFT_create(nfeatures=2000,contrastThreshold=.018)
    results=[];cache={}
    for k,i in enumerate(ix):
        if k%40==0:print('Field features',k+1,'/',len(ix),flush=True)
        anchor=i-1
        while anchor>=0 and log[anchor]['extended_from'] is not None:anchor-=1
        if anchor<0 or log[anchor]['anchor_frame0'] is None or log[i]['epoch']!=log[anchor]['epoch']:
            results.append(dict(frame0=i,anchor=anchor,status='no_previous',pairs=0,inliers=0,med_m='',q90_m=''));continue
        if anchor not in cache:cache[anchor]=(landmarks(images.image(c,anchor),log[anchor],s),decode_H(log[anchor]))
        a,H0=cache[anchor];current=landmarks(images.image(c,i),log[i],s)
        row=compare(a,current,H0,decode_H(log[i],True))
        results.append(dict(frame0=i,anchor=anchor,**row))
    save('scene_consistency',results)
    lines=['Actual '+c+' | direct field feature checks against the last base frame',
           str(dict(Counter(q['status'] for q in results)))]
    for l,u in [(1,75),(76,187)]:
        v=results[l-1:u];errs=[r['med_m'] for r in v if r['med_m']!='']
        lines.append('Extension %d-%d | usable %d/%d | apparent drift in m, median/p90/max %s'%(l,u,len(errs),len(v),quant(errs)))
    return lines

def stress(images):
    import bridge,motion
    scale=np.diag([1/3,1/3,1.]);inv=np.linalg.inv(scale)
    detail=[];trials=[]
    # One predetermined interval per other validation clip, selected without inspecting outcomes.
    # Seed using first applied automatic map from frame 200. No other map may enter the propagation.
    for c in clips:
        if c==focus:continue
        cv2.setRNGSeed(0)
        print('Withholding further fits in',c,flush=True)
        log,t=old(c)
        seed=next((j for j in range(200,300) if int(t[j]['applied']) and log[j]['anchor_frame0'] is not None),None)
        stats=dict(clip=c,seed=seed if seed is not None else '',result='no_seed',delivered=0,checks=0)
        trials.append(stats)
        if seed is None:continue
        H=decode_H(log[seed]);a=log[seed]['anchor_frame0']
        if H is None:stats['result']='could_not_unpack_seed';continue
        B=bridge.Bridge();last=None;stats['result']='complete'
        for i in range(seed,a+238):
            age=i-a;r=log[i];s=t[i]
            if i!=seed and (r['cut'] or r['reset'] or r['view']!='live' or r['epoch']!=log[seed]['epoch']):
                stats['result']='view_break';break
            im=images.image(c,i)
            g=cv2.cvtColor(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            T=motion.motion(last,g,scale,inv) if last is not None else None
            last=g
            boxes=[[p['id'],*p['box'],p.get('confidence',1.),p['cls']] for p in r['tracks']]
            if i>seed and age<=50:H=motion.compose(H,T)
            if age<=50 and H is None:stats['result']='chain_lost_before_51';break
            ext,m=B.advance(i,True,False,H if age<=50 else None,a if age<=50 else -1,g,T,scale,inv,boxes,i==seed)
            if age<=50:continue
            row=dict(clip=c,frame0=i,age=age,state=m['reason'],available=int(ext is not None),new_fit=int(s['applied']),pairs=0,med_m='',q90_m='')
            detail.append(row)
            if ext is None:continue
            stats['delivered']+=1
            # Fresh fits are compared after the fact on common box feet. Both estimates share video.
            if not int(s['applied']) or r['anchor_frame0'] is None or r['anchor_frame0']<=seed:continue
            pp=people(r,'base50')
            if len(pp)<4:continue
            feet=np.array([[(p['box'][0]+p['box'][2])*.5,p['box'][3]] for p in pp])
            z=project(ext,feet)
            if z is None:continue
            mask=np.array([bridge.inside(x) for x in z])
            if mask.sum()<4:continue
            d=np.linalg.norm(z[mask]-np.array([p['xy'] for p in pp])[mask],axis=1)
            row.update(pairs=int(mask.sum()),med_m=round(float(np.median(d)),4),q90_m=round(float(np.percentile(d,90)),4))
            stats['checks']+=1
        if stats['result']=='complete' and stats['delivered']<187:stats['result']='partial_recovery'
        save('outages',trials);save('outage_frames',detail)
    lines=['Forced outages | other ten validation clips | 187 requested extension frames per clip',
         str(dict(Counter(q['result'] for q in trials))),
         'Age | PG map frames / planned | comparisons to fresh fits, clips | median/p90/max of frame medians in m']
    for l,u in [(51,125),(126,237)]:
        rows=[q for q in detail if l<=q['age']<=u]
        good=[q for q in rows if q['med_m']!='']
        lines.append(f"{l}-{u} | {sum(q['available'] for q in rows)}/{len(trials)*(u-l+1)} | {len(good)}, {len(set(q['clip'] for q in good))} | {quant([q['med_m'] for q in good])}")
    lines+=['Clip,delivered,compared,reason']+[f"{t['clip']},{t['delivered']},{t['checks']},{t['result']}" for t in trials]
    return lines

def main():
    cv2.setNumThreads(2);cv2.setRNGSeed(0)
    cfg=data(run/'settings.json')
    need(set(cfg['clips'])==set(clips) and cfg['fps']==25,'Wrong input set')
    for k in ('bridge.py','motion.py','similarity.py'):
        need(sha(run/k)==cfg['code'][k],'Source mismatch '+k)
        shutil.copyfile(run/k,out/k)
    plan=dict(input=str(run),input_settings=sha(run/'settings.json'),audit_sha=sha(Path(__file__)),
            source_gpu=cfg['gpu'],numpy=np.__version__,cv=cv2.__version__,clips=clips,
            window='First automatic fit applied in frames 200..299 of each of the 10 other clips. Withhold all further anchors until age 237, never cross view interruptions. No test or annotation files.',
            features='Mutual SIFT matches on suspected turf, player regions masked. Require 12 RANSAC inliers spanning 300 x 90 px and hull area of 25000 px^2. Diagnostic only.')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    print('Reading saved paired validation only',flush=True)
    lines,extra=audit()
    summary=['=== P1A MAP AUDIT SUMMARY ===',str(cfg['gpu'])+' | saved paired run | 25 fps, 2000 ms | availability only']+lines
    issues=[]
    with zipfile.ZipFile(archive) as z:
        images=Images(z)
        for name,fn in [('direct',lambda:direct(images,extra)),('outages',lambda:stress(images))]:
            try:summary.extend(fn())
            except Exception as err:
                traceback.print_exc();issues.append(name);summary.append(name+' failed '+str(err))
    summary.extend(['No player truth or external sensor data. These checks measure internal agreement and support, not independent accuracy.',
                    'Offline audit only. No new live timing. Missing comparisons do not imply agreement.',
                    'Needs attention '+str(issues),'Saved '+str(out)])
    s='\n'.join(summary)+'\n'
    (out/'summary.txt').write_text(s);print(s,flush=True)
    if issues:raise SystemExit(1)
if __name__=='__main__':main()
PYFILE
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running. See $d/run.log"; exit 1; }
touch "$d/run.log"
nohup .venv/bin/python -u "$d/audit.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 25 $d/run.log"
echo "If interrupted, rerun with bash $d/resume.sh"
tail -n 4 -f --pid="$pid" "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
