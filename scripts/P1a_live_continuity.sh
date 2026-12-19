#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
test -x .venv/bin/python || { echo "Project environment missing"; exit 1; }
dest=$(mktemp -d results/live_continuity_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Paired stream study: two ID assignments, one shared detection and map stream. Validation only."""
from pathlib import Path
import os,json,csv,sys,hashlib,zipfile,subprocess,tempfile,shutil,gc,time
from collections import Counter
import numpy as np
out=Path(__file__).resolve().parent
base=Path('results/frozen_gsr_V8T97i35')
shift=Path('results/player_continuity_eqZDeGd2')
prior=Path('results/pitch_continuity_8eHyLJBS')
archive=Path('resources/p1a_dec13/data/SN-GSR-2024/valid.zip')
def check(b,msg):
    if not b:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rr):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    tmp.replace(p)
def patch(path,a,b):
    s=path.read_text()
    check(s.count(a)==1,'Unexpected source in '+str(path)+' at '+a[:45])
    path.write_text(s.replace(a,b))
def prepare():
    cfg=read(base/'settings.json')
    for name,h in cfg['code'].items():
        if name=='run.py':continue
        check(Path(name).name==name and name.endswith('.py') and sha(base/name)==h,'Changed code '+name)
        shutil.copyfile(base/name,out/name)
    old=read(prior/'plan.json')
    check(sha(shift/'continuity.py')==old['shift'] and sha(prior/'study.py')==old['script'],'Previous study code changed')
    shutil.copyfile(shift/'continuity.py',out/'continuity.py')
    shutil.copyfile(prior/'study.py',out/'validation.py')
    patch(out/'validation.py',"check(float(row['latency_ms'])<=2000,'Unexpected late control record')",
          "check(np.isfinite(float(row['latency_ms'])),'Invalid delay')")
    en=out/'engine.py' 
    patch(en,'    linker=Link(12,False)','''    linker=Link(12,False)
    from continuity import Continuity
    combo=Link(12,False)
    shift=Continuity(window=25,pan=True,soft=False)
    previous_epoch=None''')
    patch(en,'            it=iter(joined)','''            shift_start=pc()
            if epoch!=previous_epoch:
                shift.reset()
                previous_epoch=epoch
            inputs=[]
            for p in tracks:
                x,y,x2,y2=p['box']
                inputs.append([p['id'],[x,y,x2-x,y2-y]])
            assigned=shift.step(inputs,[int(p['cls']) for p in tracks])
            temp=[dict(p,id=j) for p,(j,_) in zip(tracks,assigned)]
            cand=combo.step(i,epoch,temp)
            check(len(cand)==len(joined),'Position count changed')
            ci=iter(cand)
            for p in tracks:
                p['combo_id']=next(ci)['id'] if p['xy'] is not None else None
            combo_ms=(pc()-shift_start)*1000
            it=iter(joined)''')
    patch(en,'link_ms=link_ms,joins=', 'link_ms=link_ms,combo_ms=combo_ms,joins=')
    return set(old['inputs'])|{c for c,*_ in cfg['exclude_dev']}
def valid(a):return all(a.get(k) for k in ('has_labeled_pitch','has_labeled_person','has_labeled_camera'))
def select(z,avoid):
    jobs=[];exclude={}
    for key in sorted(z.namelist()):
        if not key.endswith('/Labels-GameState.json') or '__MACOSX/' in key:continue
        c=Path(key).parent.name
        if not c.startswith('SNGS-'):continue
        if c in avoid:exclude[c]='previous GSR clips';continue
        buf=z.read(key)
        data=json.loads(buf)
        ims=data['images'];g=str(data['info']['game_id'])
        if len(ims)!=750 or float(data['info']['frame_rate'])!=25:exclude[c]='unexpected duration or fps';continue
        if not any(map(valid,ims)):exclude[c]='no eligible frames';continue
        if not all(str(Path(key).parent/'img1'/f'{i:06d}.jpg') in z.NameToInfo for i in range(1,751)):exclude[c]='incomplete images';continue
        jobs.append([c,g,key,hashlib.sha256(buf).hexdigest()])
    check(jobs and len({r[0] for r in jobs})==len(jobs),'Missing or duplicate validation clips')
    return jobs,exclude
def pct(x,n):return round(100*x/n,3) if n else 'NA'
def evaluate(c,g,label,timing):
    import engine,core,validation as v
    from continuity import Continuity
    from link import Link
    rec=[json.loads(s) for s in (out/(c+'.jsonl')).read_text().splitlines()]
    data=read(label)
    ims=sorted(data['images'],key=lambda a:int(Path(a['file_name']).stem))
    check(len(rec)==len(timing)==len(ims)==750,'Incomplete '+c)
    mask=[valid(a) for a in ims]
    gt=core.references(label,[Path(f'{i:06d}.jpg') for i in range(1,751)])
    keys={(str(a['image_id']),a.get('track_id')) for a in data['annotations'] if a.get('supercategory')=='object'
        and (a.get('attributes') or {}).get('role') in ('player','goalkeeper')}
    pg=[[p for p in f if (str(ims[i]['image_id']),p['id']) in keys] for i,f in enumerate(gt)]
    # Replay both ID streams for verification. Keep all references and drop late outputs only for scoring.
    replay,_=v.replay(rec,timing,Link,Continuity)
    streams={'motion12':[],'combo':[]}
    for i,(r,s) in enumerate(zip(rec,timing)):
        ms=float(s['latency_ms'])
        check(np.isfinite(ms) and abs(1000*(float(s['output_s'])-i/25)-ms)<.02,'Delay mismatch')
        check(r['anchor_frame0'] is None or r['anchor_frame0']<=i,'Future map')
        for k,field,verify in [('motion12','pitch_id','motion12'),('combo','combo_id','shift25_motion12')]:
            pred=[dict(p,id=p[field]) for p in r['tracks'] if p['xy'] is not None]
            check([p['id'] for p in pred]==[p['id'] for p in replay[verify][i]],c+' '+k+' replay mismatch '+str(i))
            streams[k].append(pred if ms<=2000 else [])
    pick=lambda L:[f for f,ok in zip(L,mask) if ok]
    a,_=engine.stats(c,timing,['live_center']*750)
    res=dict(clip=c,game=g,eligible=sum(mask),hz=a['input_Hz'],s10=a['sec_10pos'],s10slot=a['sec_10full'],
             late=a['late_records'],skips=a['skips'],p95=a['record_p95_ms'],max_ms=a['max_ms'])
    fixed=None
    for k,pr in streams.items():
        players=[[p for p in f if int(p['cls']) in (1,2)] for f in pr]
        if fixed is None:fixed=v.fixed_matches(core,pg,players,mask)
        ct=v.links(fixed,players)
        qa=core.quality(pick(gt),pick(pr))
        qp=core.quality(pick(pg),pick(players))
        for name,q in [('PG',qp),('all',qa)]:
            for metric in ('F1_2m','IDF1_2m','ref','pred','matched'):
                res[k+'_'+name+'_'+metric]=q[metric]
        res[k+'_changes']=ct['switch']
        res['links']=ct['links']
        for lag in (25,125,250):
            res[k+'_same'+str(lag)]=ct['same'+str(lag)]
            res['pairs'+str(lag)]=ct['pairs'+str(lag)]
            res['visible'+str(lag)]=ct['visible'+str(lag)]
    for scope in ('PG','all'):
        for metric in ('F1_2m','ref','pred','matched'):
            f='_'+scope+'_'+metric
            check(res['motion12'+f]==res['combo'+f],'Geometry changed '+c)
    return res
def summary(results,times):
    n=len(results)
    def tot(k):return sum(r[k] for r in results)
    def diff(rr):
        d=[r['combo_PG_IDF1_2m']-r['motion12_PG_IDF1_2m'] for r in rr if 'NA' not in (r['combo_PG_IDF1_2m'],r['motion12_PG_IDF1_2m'])]
        return dict(scored=len(d),delta=round(float(np.mean(d)),3) if d else 'NA',wins=sum(x>0 for x in d),ties=d.count(0),losses=sum(x<0 for x in d))
    def average(k):
        vals=[float(r[k]) for r in results if r[k]!='NA']
        return round(float(np.mean(vals)),3) if vals else 'NA'
    def q(k,x):return round(float(np.percentile([float(s[k]) for s in times],x)),3)
    comparison=[]
    for method in ('motion12','combo'):
        avg=lambda fld:average(method+'_'+fld)
        comparison.append(dict(method=method,PG_F1=avg('PG_F1_2m'),PG_IDF1=avg('PG_IDF1_2m'),
            PG_changes=tot(method+'_changes'),**{'same_'+str(t//25)+'s':pct(tot(method+'_same'+str(t)),tot('pairs'+str(t))) for t in (25,125,250)},
            all_F1=avg('all_F1_2m'),all_IDF1=avg('all_IDF1_2m')))
    save(out/'combined.csv',comparison)
    lines=['=== P1A LIVE CONTINUITY SUMMARY ===',
          f'{n} further validation clips | games {dict(Counter(r["game"] for r in results))} | {len(times)} frames | eligible {tot("eligible")} | both ID streams verified',
          f'Paired timing | minimum input Hz {min(r["hz"] for r in results)} | p95/max ms {q("latency_ms",95)}/{q("latency_ms",100)} | late {tot("late")} | skips {tot("skips")}',
          f'10+ position seconds {tot("s10")}/{30*n} | team and slot seconds {tot("s10slot")}/{30*n} | combo branch p95 ms {q("combo_ms",95)}',
          'Local F1 and IDF1 at 2m by 2s, equal clip means. PG = players and keepers. All includes referees.',
          (out/'combined.csv').read_text().strip(),'Paired PG IDF1 change in points '+str(diff(results))]
    for g in sorted(set(r['game'] for r in results)):
        lines.append('Game '+g+' '+str(diff([r for r in results if r['game']==g])))
    lines+=['PG endpoint pairs matched/eligible at 1, 5, 10s: '+' | '.join(str(tot('pairs'+str(t)))+'/'+str(tot('visible'+str(t))) for t in (25,125,250)),
            'Same ID conditional on both image matches. PG changes between consecutive matches, not CLEAR switches.',
            'Shared timing includes both ID methods. Slot counts measure availability only. No new test scores.',
            'Saved '+str(out)]
    text='\n'.join(lines)+'\n';(out/'summary.txt').write_text(text);print(text,flush=True)
def main():
    avoid=prepare()
    check(len(read(prior/'plan.json')['inputs'])==11,'Unexpected previous validation set')
    import core,cv2,tracker,engine
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    results=[];times=[]
    with zipfile.ZipFile(archive) as z:
        print('Checking remaining validation clips before inference.',flush=True)
        jobs,excluded=select(z,avoid)
        cfg=dict(archive=str(archive),jobs=jobs,excluded=excluded,excluded_ids=sorted(avoid),source=sha(base/'settings.json'),
                 code={p.name:sha(p) for p in out.glob('*.py')},gpu=tracker.torch.cuda.get_device_name(),torch=str(tracker.torch.__version__),
                 cv=cv2.__version__,primary='Equal clip mean change in PG IDF1 at 2m by 2s vs motion12. Fixed shift25 then motion12. No test data.',
                 scheduling='One shared paced 25 FPS stream per clip. Original adapter. Both IDs included in latency. Setup and scoring excluded.')
        f=out/'plan.json'
        if f.is_file():check(cfg==read(f),'Source, selection or hardware changed on resume')
        else:f.write_text(json.dumps(cfg,indent=2))
        print('Locked',len(jobs),'clips',dict(Counter(j[1] for j in jobs)),'| GPU',cfg['gpu'],flush=True)
        print('Expected video pacing time alone',len(jobs)*.5,'minutes, plus loading and scoring.',flush=True)
        check(shutil.disk_usage(out).free>4*1024**3,'Low disk space')
        worker=None
        try:
            for idx,(c,g,key,digest) in enumerate(jobs,1):
                print(f'[{idx}/{len(jobs)}] {c} game {g}',flush=True)
                label=out/'labels'/'valid'/c/'Labels-GameState.json'
                label.parent.mkdir(parents=True,exist_ok=True)
                label.write_bytes(z.read(key))
                check(sha(label)==digest,'Changed validation labels')
                t=out/(c+'.csv');j=out/(c+'.jsonl')
                if t.exists() and len(rows(t))!=750:t.replace(t.with_suffix('.incomplete'))
                if t.is_file() and j.is_file():
                    print('Using completed stream',c,flush=True)
                    timing=rows(t)
                else:
                    if worker is None:
                        worker=subprocess.Popen([str(core.pilot/'.venv/bin/python'),'-u',str(out/'anchor.py')],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
                        check(core.receive(worker)=='ready','Calibration setup failed')
                    with tempfile.TemporaryDirectory(dir=out) as folder:
                        files=[Path(folder)/f'{i:06d}.jpg' for i in range(1,751)]
                        for p in files:p.write_bytes(z.read(str(Path(key).parent/'img1'/p.name)))
                        cv2.setRNGSeed(0)
                        timing=engine.stream(c,750,0,lambda i:cv2.imread(str(files[i])),None,worker,(1080,1920,3),
                                             Path(folder)/'frame.npy',interval=10,opt=True,threshold=120)
                    gc.collect();tracker.torch.cuda.empty_cache()
                result=evaluate(c,g,label,timing)
                results.append(result);times.extend(timing)
                save(out/'clips.csv',results)
                print(c,'verified | late',result['late'],'| 10+ position seconds',result['s10'],'/ 30',flush=True)
            if worker is not None:
                worker.stdin.write('null\n');worker.stdin.flush()
                check(worker.wait(timeout=60)==0,'Worker exit error')
        finally:
            if worker is not None and worker.poll() is None:
                worker.terminate()
                try:worker.wait(timeout=8)
                except subprocess.TimeoutExpired:worker.kill();worker.wait()
    summary(results,times)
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
echo "P1a live continuity | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 30 $d/run.log"
echo "After interruption, resume the same folder with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
