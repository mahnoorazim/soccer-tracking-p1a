#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
test -x .venv/bin/python || { echo "Project environment missing"; exit 1; }
dest=$(mktemp -d results/p1a_exit_XXXXXXXX)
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
    sys.path.insert(0,str(src))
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
    shutil.copyfile(gs/'run.py',d/'scorer.py')
    shutil.copyfile(bc/'run.py',d/'broadcast_eval.py')
    if mode=='base':return cfg
    need(mode=='rescue','Unknown operating point')
    shutil.copyfile(work/'rescue.py',d/'rescue.py')
    tr=d/'tracker.py';en=d/'engine.py'
    # One pass per eligible input. No higher resolution on the first image of a shot.
    swap(tr,'def detect(im):return model.predict(im,imgsz=640','def detect(im,size=640):return model.predict(im,imgsz=size')
    swap(tr,'    def infer(image,reset=False):','''    detect_next=False
    detect_high=False
    def infer(image,reset=False,allow_high=True):
        nonlocal detect_next,detect_high''')
    swap(tr,'        boxes=detect(image)','''        detect_high=bool(allow_high and detect_next and not reset)
        boxes=detect(image,960 if detect_high else 640)
        infer.high=detect_high''')
    swap(tr,'        return tracks','''        detect_next=len(tracks)<4
        return tracks''')
    swap(en,'            boxes=infer(img,reset) if detect else []','''            boxes=infer(img,reset,allow_high=(ready-due<.060)) if detect else []
            high=int(detect and infer.high)''')
    swap(en,'raw_boxes=len(boxes),','raw_boxes=len(boxes),high=high,')
    # At least 3 current observations, wide field, plausibly small players and horizontal spread.
    swap(en,'            filter_ms=(pc()-t)*1000','''            if not keep and detect and len(boxes)==3 and green>=.50:
                heights=[(p[4]-p[2])/img.shape[0] for p in boxes]
                centers=[(p[1]+p[3])/(2*img.shape[1]) for p in boxes]
                keep=bool(max(heights)<.17 and np.ptp(centers)>.32 and min(p[5] for p in boxes)>=.35)
            filter_ms=(pc()-t)*1000''')
    # Never cross a cut or use a stale anchor. Re-request promptly after a lost map.
    swap(en,'asked<valid_from or i-asked>=interval','asked<valid_from or i-asked>=interval or (H is None and i-asked>=4)')
    swap(d/'motion.py','def motion(a,b,S,Sinv):','def projective(a,b,S,Sinv):')
    with (d/'motion.py').open('a') as f:f.write("""
from rescue import fallback
def motion(a,b,S,Sinv):
    m=projective(a,b,S,Sinv)
    return fallback(a,b,S,Sinv) if m is None else m
""")
    return cfg

archive=root/'resources/p1a_dec13/data/SN-GSR-2024/valid.zip'
def select(z):
    avoid=set(valid)|{c for c,g,key in read(src/'settings.json')['clips']}
    chosen=[];ct=Counter()
    for key in sorted(z.namelist()):
        if not key.endswith('/Labels-GameState.json'):continue
        c=Path(key).parent.name
        if not c.startswith('SNGS-') or c in avoid:continue
        meta=json.loads(z.read(key));g=str(meta['info']['game_id'])
        if g not in ('2','3','5') or ct[g]>=2:continue
        if len(meta['images'])!=750 or int(meta['info']['frame_rate'])!=25:continue
        if not any(all(a.get(k) for k in ['has_labeled_person','has_labeled_pitch','has_labeled_camera']) for a in meta['images']):continue
        if not all(str(Path(key).parent/'img1'/f'{j:06d}.jpg') in z.NameToInfo for j in range(1,751)):continue
        chosen.append([c,g,key]);ct[g]+=1;avoid.add(c)
        if len(chosen)==6:break
    need(len(chosen)==6,'Need two additional validation clips per game')
    return chosen

def mask(rows,center,key):
    n=len(rows);seconds=n//25
    good=np.array([int(r[key])>0 and float(r['latency_ms'])<=2000 for r in rows])
    t=np.array([float(r['output_s']) for r in rows])
    a=np.bincount(np.floor(t[good&center&(t<seconds)]).astype(int),minlength=seconds)
    return a[center.reshape(seconds,25).all(1)]

def compare(x,y):
    x=np.array(x);y=np.array(y)
    need(x.shape==y.shape,'Unpaired bins')
    return f'{sum(x>=10)}/{len(x)} -> {sum(y>=10)}/{len(y)} | gained {sum((x<10)&(y>=10))} | lost {sum((x>=10)&(y<10))} | minimum {min(x)} -> {min(y)}'

def stage(mode):
    if mode=='audit':return audit()
    d=work/mode;d.mkdir(exist_ok=True)
    cfg=prepare(d,mode)
    sys.path.insert(0,str(d))
    import core,engine,gate,tracker
    cv2.setNumThreads(2)
    need(shutil.disk_usage(work).free>4*1024**3,'Need space for new output logs')
    ev=load('scorer',d/'scorer.py')
    jobs=read(work/'selection.json')
    settings=dict(mode=mode,clips={'valid':[x[0] for x in jobs]},source_sha=sha(src/'settings.json'),
        code={p.name:sha(p) for p in d.glob('*.py')},job=sha(Path(__file__)),gpu=tracker.torch.cuda.get_device_name(),
        protocol='25 fps paced, 120 ms queue threshold, original gate and 10-frame anchors. Rescue tries 960 after sparse tracking when queue <60ms, restricted 3-person views, quicker map retry and validated similarity fallback. No holding players, no label-based filtering.')
    path=d/'settings.json'
    if path.exists():need(read(path)==settings,'New run needed, configuration changed')
    else:path.write_text(json.dumps(settings,indent=2))
    py=core.pilot/'.venv/bin/python'
    print(mode,'|',settings['gpu'],'| six validation clips',settings['clips']['valid'])
    proc=subprocess.Popen([str(py),'-u',str(d/'anchor.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    info=[];bad=[]
    try:
        need(core.receive(proc)=='ready','Calibration failed')
        with zipfile.ZipFile(archive) as z:
            for c,g,key in jobs:
                label=d/'labels'/'valid'/c/'Labels-GameState.json'
                label.parent.mkdir(exist_ok=True,parents=True)
                label.write_bytes(z.read(key))
                with tempfile.TemporaryDirectory(dir=d) as tmp:
                    files=[Path(tmp)/f'{j:06d}.jpg' for j in range(1,751)]
                    for f in files:f.write_bytes(z.read(str(Path(key).parent/'img1'/f.name)))
                    timing=d/(c+'.csv')
                    if timing.exists() and len(table(timing))!=750:timing.replace(timing.with_suffix('.partial'))
                    cv2.setRNGSeed(0)
                    rows=engine.stream(c,750,0,lambda i:cv2.imread(str(files[i])),None,proc,(1080,1920,3),Path(tmp)/'frame.npy',interval=10,opt=True,threshold=120)
                    rec=ev.evaluate('valid',c,files,label,rows)
                    rec['high_frames']=sum(int(r.get('high',0)) for r in rows)
                    info.append(rec)
                    bad+=misses(c,rows,[True]*750)
                    save(d/'clips.csv',info)
                    print(mode,c,'seconds',rec['sec_10pos'],'/30 | F1/IDF1',rec['by2s_F1_2m'],rec['by2s_IDF1_2m'],'| late',rec['late_records'])
                gc.collect();tracker.torch.cuda.empty_cache()
        proc.stdin.write('null\n');proc.stdin.flush()
        need(proc.wait(timeout=60)==0,'Worker exit error')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    save(d/'misses.csv',bad)
    subprocess.run([str(py),'-u',str(d/'scorer.py'),'valid'],check=True)
    (d/'DONE').touch()

def broadcast():
    d=work/'rescue'
    need((d/'DONE').is_file(),'Run validation first')
    sys.path.insert(0,str(d))
    import core,gate,tracker,engine
    cv2.setNumThreads(2)
    be=load('broadcast_eval',d/'broadcast_eval.py')
    cfg=read(src/'settings.json')
    video=Path(cfg['broadcast'])
    need(sha(ann)==cfg['camera_labels'] and sha(cues)==cfg['template'],'Broadcast inputs changed')
    need(be.digest(video)==read(bc/'settings.json')['video_sha'],'Video changed')
    with np.load(cues,allow_pickle=False) as z:model=z['template'].copy(),float(z['logo_threshold'])
    print('Rescue | continuous 45 min | first 67,500 frames | same prepared replay template')
    rows=be.run(video,model);be.check_rows(rows)
    tags,ends=gate.labels(ann,be.A,be.N-be.A)
    tags=['unscored']*be.A+list(tags)
    be.score(rows,tags,ends)
    orig=table(bc/'half.csv')
    need(len(orig)==len(rows)==67500,'Missing original broadcast timing')
    lines=[]
    for tag,folder in [('saved',bc),('rescue',d)]:
        t=table(folder/'timing.csv')[0]
        lines.append(tag+' broadcast Hz / p95 ms / max ms / late / timely positions '+str([t[k] for k in ('input_Hz','p95_ms','max_ms','late','timely_pos')]))
    for win,start,stop in [('dev_13_19',be.A,be.B),('later_19_45',be.B,be.N)]:
        center=np.array([start<=i<stop and v=='live_center' for i,v in enumerate(tags)])
        for key in ['positions','complete']:
            a,b=[mask(r,center,key) for r in [orig,rows]]
            lines.append(win+' '+key+' '+compare(a,b))
        for group in ['live_center','live_side','live_closeup','replay','staff']:
            pairs=[]
            for f in [bc,d]:
                pairs.extend([r for r in table(f/'groups.csv') if r['window']==win and r['group']==group])
            if not pairs:continue
            need(len(pairs)==2 and pairs[0]['frames']==pairs[1]['frames'],'Labels changed')
            lines.append(group+' / '+pairs[0]['frames']+' | boxes, timely positions '+ ' -> '.join(r['box_frames']+', '+r['pos_2s'] for r in pairs))
        save(d/(win+'_misses.csv'),misses('half',rows,center))
    lines.append('Same-match coverage only. Timely team/slot availability does not establish tactical correctness.')
    (work/'broadcast.txt').write_text('\n'.join(lines))
    print(*lines,sep='\n')

def summary():
    lines=['=== P1A EXIT SUMMARY ===']
    if (work/'audit.txt').exists():lines.append((work/'audit.txt').read_text().strip())
    curves=[];bins={}
    for mode in ['base','rescue']:
        d=work/mode
        if not (d/'DONE').exists():continue
        info=table(d/'clips.csv');need(len(info)==6,'Incomplete clips')
        tot=lambda k:sum(int(r[k]) for r in info)
        avg=lambda k:round(float(np.mean([float(r[k]) for r in info])),3)
        rr=[table(d/(r['run']+'.csv')) for r in info]
        lat=[float(s['latency_ms']) for block in rr for s in block]
        bins[mode]=[np.concatenate([mask(block,np.ones(750,bool),key) for block in rr]) for key in ('positions','complete')]
        lines.append(mode+' | low clip Hz / p95 ms / max ms / late / high-res frames '+str([min(float(r['input_Hz']) for r in info),round(float(np.percentile(lat,95)),2),round(max(lat),2),tot('late_records'),tot('high_frames')]))
        lines.append('timely positions %d/4500 | 10+ position / slot seconds %d / %d of 180 | correct teams/all refs %s%%'%(tot('pos_by2s'),tot('sec_10pos'),tot('sec_10full'),pct(tot('correct'),tot('team_ref'))))
        for ms in [100,250,500,1000,2000]:
            curves.append(dict(mode=mode,ms=ms,F1_2m=avg(str(ms)+'_F1_2m'),IDF1_2m=avg(str(ms)+'_IDF1_2m'),full_GS_HOTA=read(d/('valid_full_'+str(ms)+'.json'))['value']))
    if len(bins)==2:
        for j,k in enumerate(['positions','with team+slot']):lines.append('GSR '+k+' '+compare(bins['base'][j],bins['rescue'][j]))
    if curves:
        save(work/'curves.csv',curves);lines.append((work/'curves.csv').read_text().strip())
        lines.append('6 additional validation clips, same 3 games. Local scores equally weighted. No new test scores.')
    if (work/'broadcast.txt').exists():lines.append((work/'broadcast.txt').read_text())
    return lines

if __name__=='__main__':
    if len(sys.argv)>1:
        if sys.argv[1]=='broadcast':broadcast()
        else:stage(sys.argv[1])
    else:
        plan=work/'selection.json'
        if not plan.exists():
            with zipfile.ZipFile(archive) as z:jobs=select(z)
            plan.write_text(json.dumps(jobs,indent=2))
        print('Selected using metadata only',read(plan))
        failures=[]
        for task in ['audit','base','rescue','broadcast']:
            if task in ['audit','broadcast'] and (work/(task+'.txt')).exists():continue
            if (work/task/'DONE').exists():continue
            if task=='broadcast' and not (work/'rescue'/'DONE').exists():
                failures.append('broadcast');continue
            print('Starting',task,flush=True)
            if subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),task]).returncode:failures.append(task)
            if task=='rescue':print(*summary(),sep='\n',flush=True)
        lines=summary()+['Needs attention '+str(failures),'Saved '+str(work)]
        (work/'summary.txt').write_text('\n'.join(lines)+'\n');print(*lines,sep='\n',flush=True)
        sys.exit(int(bool(failures)))
PY
cat > "$dest/rescue.py" <<'PY'
import cv2,numpy as np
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
echo "P1a exit test | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 30 $d/run.log"
echo "After interruption, resume the same folder with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
