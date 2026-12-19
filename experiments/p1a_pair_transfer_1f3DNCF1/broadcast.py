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
