(
set -eu
umask 077
cd "$HOME/soccer_tracking"
test -x .venv/bin/python && test -s results/frozen_gsr_V8T97i35/settings.json && test -s results/p1a_orientation_ctCWcHES/settings.json || { echo "Missing project environment or previous run"; exit 1; }
dest=$(mktemp -d "$PWD/results/p1a_pair_transfer_XXXXXXXX")
echo "Run folder $dest"
cat > "$dest/paired.py" <<'PYBLOCK'
"""Causal team placement. No future frames, team relabelling, or gate changes."""
from collections import deque
import numpy as np
from roles import Slots,SHAPE,usable
class PairPlace:
    def __init__(self):
        self.slots=Slots()
        self.queue=deque(maxlen=5)
        self.moves=0
    def step(self,i,fr):
        # Use both visible blocks. Each side has equal weight, independent of the number visible.
        groups={k:[] for k in ('left','right')}
        for p in fr:
            if p['cls']==2 and usable(p):groups[p['team_history']].append(p['xy'])
        a,b=(np.asarray(g) for g in groups.values())
        ok=(min(len(a),len(b))>=4 and max(len(a),len(b))<=10 and len(a)+len(b)>=12)
        if ok:
            both=np.vstack((a,b))
            ok=np.ptp(both[:,0])>=18 and np.ptp(both[:,1])>=22
        if ok:
            l=a.mean(axis=0);r=b.mean(axis=0)
            mid=(l+r)/2
            # Preserve orientation. Use broad limits on the distance between team centres.
            half=float(np.clip(abs(l[0]-r[0])/2,5.,18.))
            targets=np.array([[sign*mid[0]-half-SHAPE[:,0].mean(),sign*mid[1]] for sign in [1,-1]])
            self.queue.append(np.clip(targets,[-30.,-13.],[30.,13.]))
        else:self.queue.clear()
        if len(self.queue)==self.queue.maxlen:
            q=np.array(self.queue);goal=np.median(q,axis=0)
            # Suppress unstable proposals. A centre is an estimate, not a tracked player's location.
            if np.linalg.norm(q-goal,axis=2).max()<=4:
                for k,t in zip(groups,goal):
                    c=self.slots.center[k];delta=t-c;length=np.linalg.norm(delta)
                    if length>3.:
                        self.slots.center[k]=c+delta*min(.25,1.4/length)
                        self.moves+=1
        return self.slots.step(i,fr)
def opposite(fr):
    # Diagnostic only, do not infer a team from template fit. Goalkeepers use an independent rule.
    return [dict(p,team_history={'left':'right','right':'left'}.get(p['team_history'])) if p['cls']==2 else dict(p) for p in fr]
PYBLOCK
cat > "$dest/analyse.py" <<'PYBLOCK'
"""Fixed role follow-up. Count emitting seconds, never treat slots as reference roles."""
import csv,hashlib,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
out=Path(__file__).resolve().parent
prev=Path('results/live_continuity_rdd83wmw')
frozen=Path('results/frozen_gsr_V8T97i35')
pilot=Path('results/p1a_orientation_ctCWcHES')
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**21),b''):h.update(b)
    return h.hexdigest()
def put(p,s):
    q=p.with_suffix('.tmp');q.write_text(s);q.replace(p)
def plan(p,info):
    if p.exists():check(read(p)==info,'Changed plan or source: '+p.name)
    else:put(p,json.dumps(info,indent=2))
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(p,rows):
    with p.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def pct(x,n):return round(100*int(x)/int(n),3) if n else 'NA'
def study(folder,name,n,live=False):
    from roles import Slots
    from paired import PairPlace
    rows=load(folder/(name+'.csv'))
    check(len(rows)==n,'Incomplete times '+name)
    stats=Counter();matrix=[];last={};epoch=None
    old=Slots();pair=PairPlace()
    with (folder/(name+'.jsonl')).open() as f:
        for i,line in enumerate(f):
            check(i<n,'Extra record')
            s=rows[i];r=json.loads(line)
            check(i==r['frame0']==int(s['frame0']) and int(s['wall_time_unix_ns'])==r['wall_time_unix_ns'],'Clock mismatch '+name)
            end=float(s['output_s']);lag=float(s['latency_ms'])
            check(lag>=0 and abs(1000*(end-i/25)-lag)<.02,'Timing mismatch')
            check(r['anchor_frame0'] is None or r['anchor_frame0']<=i,'Future map')
            if r['epoch']!=epoch or r['reset']:
                epoch=r['epoch'];old=Slots();pair=PairPlace();last={}
            source=r['tracks']
            obs=[dict(id=p['id'],team_history=p['team'],xy=p['xy'],cls=p['cls']) for p in source]
            check(len({p['id'] for p in obs})==len(obs)==int(s['boxes']),'Track count mismatch')
            a=old.step(i,obs);b=pair.step(i,obs)
            check([p['stable'] for p in a]==[p['role_slot'] for p in source],'Baseline mismatch '+name+' '+str(i))
            if live:check([p['stable'] for p in b]==[p['pair_slot'] for p in source],'Pair output mismatch')
            pg=sum(p['cls'] in (1,2) and p['xy'] is not None for p in obs)
            nums=[]
            for k,v in zip(['base','pair'],[a,b]):
                z=[(p['team_history'],p['stable']) for p in v if p['stable'] is not None]
                check(len(z)==len(set(z)) and len(z)<=pg,'Duplicated or invalid slot')
                nums.append(len(z))
                stats[k+'_out']+=sum(p['cls']==2 and p['stable'] is not None for p in v)
            check(nums[0]==int(s['complete']),'Slot count mismatch')
            now={}
            for p,q in zip(a,b):
                if p['cls']!=2 or p['stable'] is None or q['stable'] is None:continue
                key=p['id'],p['team_history']
                now[key]=p['stable'],q['stable']
                if key in last:
                    stats['links']+=1
                    stats['a']+=last[key][0]!=p['stable'];stats['b']+=last[key][1]!=q['stable']
            last=now
            matrix.append([end,lag,pg,*nums,len(source),int(s['positions']),int(s['logo']),int(s['state']=='suspected_replay')])
    check(len(matrix)==n,'Incomplete records '+name)
    m=np.asarray(matrix)
    check((np.diff(m[:,0])>=0).all(),'Clock order')
    return m,stats
def bins(m,deadline):
    secs=len(m)//25
    valid=(m[:,1]<=deadline)&(m[:,0]<secs)
    def good(x):
        idx=m[valid&x,0].astype(int)
        return np.bincount(idx,minlength=secs)>=10
    ans={'any_position':int(good(m[:,6]>0).sum()),'seconds':secs,'late':int(sum(m[:,1]>deadline))}
    for k in [1,10]:
        pg,a,b=[good(m[:,j]>=k) for j in (2,3,4)]
        for name,v in [('pg',pg),('base',a),('pair',b),('gain',b&~a),('loss',a&~b)]:
            ans[name+str(k)]=int(v.sum())
    return ans
def validate():
    cfg=read(prev/'plan.json');pilot_cfg=read(pilot/'settings.json')
    jobs=[(c,str(g)) for c,g,*_ in cfg['jobs']]
    check(len(jobs)==len(set(c for c,g in jobs))==44 and Counter(g for c,g in jobs)=={'2':13,'3':16,'5':15},'Validation cohort changed')
    check(not set(c for c,g in jobs).intersection(pilot_cfg['clips']),'Clip overlap')
    check(sha(out/'paired.py')==pilot_cfg['code']['paired.py']==sha(pilot/'paired.py'),'Pair rule changed')
    check(sha(out/'roles.py')==pilot_cfg['code']['roles.py']==cfg['code']['roles.py'],'Different base rule')
    plan(out/'validation.json',dict(paired=sha(out/'paired.py'),role=sha(out/'roles.py'),study=sha(out/'analyse.py'),
        origin=sha(prev/'plan.json'),gpu=cfg['gpu'],files={p.name:sha(p) for c,g in jobs for p in [prev/(c+'.csv'),prev/(c+'.jsonl')]},
        primary='Change in seconds with at least 10 emissions of at least 10 PG slots by 2s, saved times. Descriptive only. Also report losses, single-slot seconds and common-link changes.'))
    res=[];curve=[]
    for j,(c,g) in enumerate(jobs,1):
        if j==1 or j%5==0 or j==44:print('Role check',j,'/ 44',c,flush=True)
        m,cnt=study(prev,c,750)
        for ms in [40,60,80,100,150,250,2000]:
            r=dict(clip=c,game=g,ms=ms,**bins(m,ms))
            curve.append(r)
        res.append(dict(**r,**{k:cnt[k] for k in ['links','a','b','base_out','pair_out']}))
    table(out/'roles_clips.csv',res);table(out/'roles_deadlines.csv',curve)
    def total(k):return sum(x[k] for x in res)
    check((total('any_position'),total('base1'),total('late'))==(1299,1298,0),'Original availability does not match live continuity')
    lines=['=== P1A ROLE REPLICATION ===','44 other validation clips, same 3 games | 33000 baseline frames checked | saved 25 Hz times, 2s | '+str(cfg['gpu']),
        'game,seconds,base1,pair1,pg10,base10,pair10,gained10,lost10,clip_wins,ties,losses']
    for game in ['2','3','5','all']:
        sub=[r for r in res if game=='all' or r['game']==game]
        delta=[r['pair10']-r['base10'] for r in sub]
        vals=[sum(x[k] for x in sub) for k in ('seconds','base1','pair1','pg10','base10','pair10','gain10','loss10')]
        lines.append(','.join(map(str,[game,*vals,sum(x>0 for x in delta),delta.count(0),sum(x<0 for x in delta)])))
    lines+=['Common links '+str(total('links'))+' | changes per 100 base/pair '+str([pct(total(k),total('links')) for k in ['a','b']]),
            'Outfield assignment counts base/pair '+str([total('base_out'),total('pair_out')]),
            '1 and 10 indicate slots per emission, need >=10 emissions per second. PG10 counts positioned players/keepers. Offline availability only.']
    txt='\n'.join(lines)+'\n';put(out/'replication.txt',txt);print(txt,flush=True)
PYBLOCK
cat > "$dest/broadcast.py" <<'PYBLOCK'
"""An unedited broadcast and a separate controlled version. No annotation files."""
from analyse import check,read,sha,put,plan,table,load,bins,study,validate,out,frozen,pilot,pct
import json,shutil,gc,sys,subprocess,tempfile
from pathlib import Path
import numpy as np
import cv2
from collections import Counter
source=Path('results/frozen_broadcast_oDmqXqs8')
cue=Path('results/replay_cues_r1P8ftIM/cues.npz')
N=15000
fps=25
length=1500
def prepare():
    cfg=read(frozen/'settings.json')
    check((cfg['min_boxes'],cfg['threshold_ms'],cfg['interval'],cfg['fps'])==(4,120,10,25),'Frozen setup changed')
    for k,h in cfg['code'].items():
        if k=='run.py':continue
        check(k.endswith('.py') and Path(k).name==k and sha(frozen/k)==h,'Code changed '+k)
        shutil.copyfile(frozen/k,out/k)
    # Keep the frozen branch and add only a second slot field before the timed flush.
    en=out/'engine.py'
    s=en.read_text()
    def patch(a,b,n=1):
        nonlocal s
        check(s.count(a)==n,'Unexpected engine code '+a)
        s=s.replace(a,b)
    patch('    from roles import Slots','    from roles import Slots\n    from paired import PairPlace')
    patch('teams,roles=Teams(),Slots()','teams,roles,pcand=Teams(),Slots(),PairPlace()',2)
    patch('            tracks=roles.step(i,teams.step(i,img,people))','''            observations=teams.step(i,img,people)
            tracks=roles.step(i,observations)
            pair_start=pc()
            paired=pcand.step(i,observations)
            for p,q in zip(tracks,paired):
                p['pair_slot']=q['stable']
            pair_ms=1000*(pc()-pair_start)''')
    patch('complete=full,link_ms=link_ms','complete=full,pair_ms=pair_ms,link_ms=link_ms')
    en.write_text(s)
    compile(s,str(en),'exec')
def select(files,games):
    train={str(k).strip('/').replace(chr(92),'/') for k in games}
    f=[k for k in files if k.startswith('england_epl/') and k.endswith('/1_720p.mkv') and k.rsplit('/',1)[0] in train
       and 'chelsea' not in k.lower() and 'burnley' not in k.lower() and '..' not in Path(k).parts]
    check(f,'No matching first half in the EPL training metadata')
    return sorted(f,key=lambda k:(not k.startswith('england_epl/2014-2015/'),k))[0]
def video():
    from huggingface_hub import HfApi,hf_hub_download
    info=out/'match.json'
    repo='SoccerNet/SoccerNet_raw_HQ'
    if not info.exists():
        from SoccerNet.utils import getListGames
        api=HfApi(token=True)
        data=api.dataset_info(repo,revision='videos-720p')
        files=[k.rfilename for k in (data.siblings or [])]
        if not files:files=api.list_repo_files(repo,repo_type='dataset',revision=data.sha)
        games=getListGames(split='train')
        pick=select(files,games)
        plan(info,dict(repo=repo,sha=data.sha,file=pick,rule='First lexical EPL training first half excluding Chelsea and Burnley. Prefer 2014-2015. No viewing or tag selection.'))
    obj=read(info)
    check(obj['repo']==repo and obj['file'].startswith('england_epl/') and '..' not in Path(obj['file']).parts,'Invalid saved path')
    print('Second match',obj['file'],'| fetching or reusing one 720p half',flush=True)
    path=Path(hf_hub_download(repo_id=repo,repo_type='dataset',revision=obj['sha'],filename=obj['file'],token=True,
        local_dir='data/p1a_second_match',etag_timeout=60))
    return path,obj
def schedule():
    # Given to the source simulator only. Never passed to the online pipeline.
    return [dict(kind=k,start=m*length+i,stop=m*length+j,copy_from=m*length+200 if k=='repeat' else -1)
            for m in range(N//length) for k,i,j in [('repeat',500,650),('slate',1125,1225)]]
class Feed:
    def __init__(self,cap,variant,shape):
        self.cap=cap;self.variant=variant;self.pool=[];self.slate=np.zeros(shape,np.uint8)
        self.slate[:]=(49,31,19)
        cv2.putText(self.slate,'MATCH BREAK',(365,380),cv2.FONT_HERSHEY_SIMPLEX,2.2,(230,230,230),4,cv2.LINE_AA)
    def __call__(self,i):
        import gate
        im=gate.decode(self.cap,i)
        if self.variant=='original':return im
        k=i%length
        if k==0:self.pool.clear()
        # 6 s of earlier frames. No future frames or clip labelling, and no added replay graphic.
        if 200<=k<350:self.pool.append(im.copy())
        if 500<=k<650:return self.pool[k-500]
        if k==650:self.pool.clear()
        if 1125<=k<1225:return self.slate
        return im
def run(video_path,name,cues):
    import engine,core,tracker
    csvp=out/(name+'.csv');rec=out/(name+'.jsonl')
    if csvp.exists() and rec.exists() and len(load(csvp))==N:
        print('Already processed',name);return
    if csvp.exists():csvp.replace(out/(name+'.partial.csv'))
    proc=None
    cv2.setRNGSeed(0)
    cap=cv2.VideoCapture(str(video_path))
    try:
        check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-25)<.01,'Expected 25 Hz input')
        shape=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),3
        check(shape==(720,1280,3),'Unexpected frame shape')
        proc=subprocess.Popen([str(core.pilot/'.venv/bin/python'),'-u',str(out/'anchor.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        check(core.receive(proc)=='ready','Calibration worker failed')
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            engine.stream(name,N,0,Feed(cap,name,shape),cues,proc,shape,Path(tmp)/'frame.npy',interval=10,opt=True,threshold=120)
        proc.stdin.write('null\n');proc.stdin.flush()
        check(proc.wait(timeout=60)==0,'Worker exit error')
    finally:
        cap.release()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        gc.collect();tracker.torch.cuda.empty_cache()
def describe(mats,card,match):
    lines=['=== P1A SECOND BROADCAST ===',match,card+' | 25 Hz, 2s | scheduled frame to flushed JSONL | both role methods share timing',
           'pass,hz,p50_ms,p95_ms,p99_ms,max_ms,late,logo_hits,flag_frames,pg_frames,skips,pair_step_p95_ms']
    curve=[];time_rows=[];event_rows=[]
    for name,m in mats.items():
        times=load(out/(name+'.csv'))
        q=np.percentile(m[:,1],[50,95,99,100])
        timing=dict(run=name,hz=round(N/max(N/25,m[-1,0]),3),**dict(zip(['p50','p95','p99','max_ms'],map(lambda x:round(float(x),3),q))),
            late=int((m[:,1]>2000).sum()),logo_hits=int(m[:,7].sum()),flags=int(m[:,8].sum()),pg_frames=int((m[:,2]>0).sum()),
            skips=sum(int(x['skip']) for x in times),pair_p95=round(float(np.percentile([float(x['pair_ms']) for x in times],95)),3))
        time_rows.append(timing)
        lines.append(','.join(map(str,timing.values())))
        for ms in [40,60,80,100,150,250,500,1000,2000]:
            curve.append(dict(run=name,ms=ms,**bins(m,ms)))
    table(out/'timing.csv',time_rows);table(out/'curve.csv',curve)
    lines+=['Original, all 600 s | ms,late,PG1,base1,pair1,PG10,base10,pair10']
    for r in curve:
        if r['run']=='original':lines.append(','.join(str(r[k]) for k in ['ms','late','pg1','base1','pair1','pg10','base10','pair10']))
    trial=mats['controlled']
    for event in schedule():
        a,b=event['start'],event['stop']
        e=trial[a:b]
        prev=int(event['copy_from'])
        echo=trial[prev:prev+b-a] if prev>=0 else None
        count=lambda z:int(np.count_nonzero(z))
        entry=dict(**event,frames=len(e),flag=count(e[:,8]),boxes=count(e[:,5]),pg=count(e[:,2]),pg2s=count((e[:,2]>0)&(e[:,1]<=2000)),
            source_pg=count(echo[:,2]) if prev>=0 else None,repeat_pg_on_source_pg=count((e[:,2]>0)&(echo[:,2]>0)) if prev>=0 else None,
            original_window_pg=count(mats['original'][a:b,2]))
        for ms in [40,60,80,100,150,250,500,1000,2000]:
            entry['pg_'+str(ms)]=count((e[:,2]>0)&(e[:,1]<=ms))
        event_rows.append(entry)
    table(out/'inserts.csv',event_rows)
    lines+=['Controlled only | kind,events,frames,flagged,boxes,PG,PG_by2s,events_with_PG']
    for k in ['repeat','slate']:
        a=[r for r in event_rows if r['kind']==k]
        lines.append(','.join(map(str,[k,len(a),*[sum(r[z] for r in a) for z in ['frames','flag','boxes','pg','pg2s']],sum(r['pg']>0 for r in a)])))
    copied=[r for r in event_rows if r['kind']=='repeat']
    x=sum(r['repeat_pg_on_source_pg'] for r in copied);y=sum(r['source_pg'] for r in copied)
    lines+=['Repeat frames emitting PG when their earlier source emitted PG '+str(x)+'/'+str(y)+' ('+str(pct(x,y))+'%)',
        'PG = positioned player/keeper. Original is unlabelled. Counts are availability only. No natural replay or tactical accuracy claim.',
        'Controlled = 10 repeats of 6 s with no added cue and 10 artificial full-screen slates of 4 s. Inserts have a fixed source schedule.']
    txt='\n'.join(lines)+'\n';put(out/'broadcast.txt',txt);print(txt,flush=True)
def main():
    prepare()
    if sys.argv[1]=='validation':
        validate();return
    check(sys.argv[1]=='run','Invalid stage')
    check(sha(out/'paired.py')==read(pilot/'settings.json')['code']['paired.py'],'Pair changed')
    check(sha(cue)==read(source/'settings.json')['template'],'Cue has changed')
    check(shutil.disk_usage(out).free>=5*1024**3,'Less than 5 GiB free')
    import tracker
    cv2.setNumThreads(2)
    with np.load(cue,allow_pickle=False) as z:model=z['template'].copy(),float(z['logo_threshold'])
    card=tracker.torch.cuda.get_device_name(0)
    try:path,obj=video()
    except Exception as exc:
        print('Video access failed. Check .venv/bin/hf auth whoami on the VM. Resume from this run folder after restoring access.',flush=True)
        raise
    h=sha(path)
    check(h!=read(source/'settings.json')['video_sha'],'Old video selected')
    plan(out/'broadcast.json',dict(match=obj,video_sha=h,code={p.name:sha(p) for p in out.glob('*.py')},template=sha(cue),
        gpu=card,torch=str(tracker.torch.__version__),opencv=cv2.__version__,fps=25,ms=2000,frames=N,
        protocol='Original first 10 minutes then a separate scheduled source simulation. Cold state per run. No camera tags. Same two methods, same 18 m limit. Local flushed records. Exclude initialization, download and offline audits. Includes feed simulation.',
        inserts=schedule()))
    print('Running 2 x 10 minutes on',card,'| scheduled 25 Hz | 2 s budget',flush=True)
    mats={}
    for name in ['original','controlled']:
        run(path,name,model)
        print('Verifying',name,'including saved base and paired slots',flush=True)
        mats[name],_=study(out,name,N,live=True)
    describe(mats,card,obj['file'])
if __name__=='__main__':main()
PYBLOCK
cat > "$dest/steps.sh" <<'STEPS'
#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
echo "1/2 Verifying 44 saved validation clips. No inference in this stage."
ok=1
if [ ! -s "$d/replication.txt" ]; then
    .venv/bin/python -u "$d/broadcast.py" validation || { echo "Saved replay needs attention. Continuing the separate paced test."; ok=0; }
fi
echo "2/2 Loading one different first half via the existing approved VM login, then two 10-minute passes."
.venv/bin/python -u "$d/broadcast.py" run
{
    if [ -s "$d/replication.txt" ]; then cat "$d/replication.txt"; else echo "Stage 1 needs attention. See run.log"; fi
    cat "$d/broadcast.txt"
    echo "Saved $d"
} > "$d/summary.txt"
echo "Complete. Both summaries available with cat $d/summary.txt"
if [ "$ok" -ne 1 ]; then echo "Check the stage 1 error above."; exit 1; fi
STEPS
cat > "$dest/resume.sh" <<'RESUME'
#!/usr/bin/env bash
set -eu
umask 077
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already active. See $d/run.log"; exit 1; }
touch "$d/run.log"
nohup bash "$d/steps.sh" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "PID $pid | Ctrl+C stops log viewing only"
echo "Progress  tail -n 12 $d/run.log"
echo "Summary   cat $d/summary.txt"
echo "Resume    bash $d/resume.sh"
tail --pid="$pid" -n 5 -f "$d/run.log"
wait "$pid"
RESUME
bash "$dest/resume.sh"
)
