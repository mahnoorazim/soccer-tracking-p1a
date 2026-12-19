#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
test -x results/tracklab_gsr_8kfyvshr/sn/.venv/bin/python || { echo "Project environment missing"; exit 1; }
dest=$(mktemp -d results/id_followup_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1-a results. Measured validation deadlines versus retrospective, identity-only re-scoring."""
from pathlib import Path
from collections import Counter
import sys,hashlib,csv,json,importlib.util,zipfile,os,gc
from importlib.metadata import version
import numpy as np
import trackeval
out=Path(__file__).resolve().parent
live=Path('results/live_continuity_rdd83wmw').resolve()
gs=Path('results/frozen_gsr_V8T97i35').resolve()
mot=Path('results/frozen_mot_8dezkhqe').resolve()
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def check(b,s):
    if not b:raise RuntimeError(s)
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def save(p,rr):
    t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    t.replace(p)
def dump(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False));t.replace(p)
def compare(a,b,key):
    check(abs(float(a)-float(b))<.00011,'Control mismatch '+key+' '+str((a,b)))
def mean(rr,key):return round(float(np.mean([r[key] for r in rr])),3)
def records(folder,c):
    rec=[json.loads(s) for s in (folder/(c+'.jsonl')).read_text().splitlines()]
    times=rows(folder/(c+'.csv'))
    check(len(rec)==len(times)==750,'Record count '+c)
    for i,(r,s) in enumerate(zip(rec,times)):
        check(i==r['frame0']==int(s['frame0']) and int(s['wall_time_unix_ns'])==r['wall_time_unix_ns'],'Clock mismatch '+c)
        check(abs(1000*(float(s['output_s'])-i/25)-float(s['latency_ms']))<.02,'Time mismatch '+c)
        check(r['anchor_frame0'] is None or r['anchor_frame0']<=i,'Future anchor '+c)
    return rec,times

def scored_streams(folder,c):
    rec,times=records(folder,c)
    ss,_=validation.replay(rec,times,Link,Continuity)
    if folder==live:
        for f,r in zip(ss['shift25_motion12'],rec):
            check([x['id'] for x in f]==[p['combo_id'] for p in r['tracks'] if p['xy'] is not None],'Live replay differs '+c)
    return {'motion12':ss['motion12'],'combo':ss['shift25_motion12']},np.array([float(s['latency_ms']) for s in times])

def export_predictions(ims,stream,keep):
    pred=[]
    for im,f,ok in zip(ims,stream,keep):
        if not ok:continue
        for p in f:
            role,cat={1:('goalkeeper',2),2:('player',1),3:('referee',3)}[int(p['cls'])]
            xy={axis+'_bottom_'+side:v for axis,v in zip('xy',p['xy']) for side in ('left','middle','right')}
            pred.append(dict(image_id=im['image_id'],track_id=p['id'],supercategory='object',category_id=cat,
                bbox_pitch=xy,attributes=dict(role=role,team=p['team'] if cat!=3 else None,jersey=None)))
    return dict(predictions=pred)

def pitch(split):
    measured=split=='valid'
    src=live if measured else gs
    old=rows(src/('clips.csv' if measured else 'test_clips.csv'))
    key='clip' if measured else 'run'
    names=[r[key] for r in old]
    need=44 if measured else 49
    check(len(set(names))==len(names)==need,'Expected '+str(need)+' clips')
    linkpath=out/'labels'/split;linkpath.parent.mkdir(exist_ok=True)
    if not linkpath.exists():linkpath.symlink_to(src/'labels'/split,target_is_directory=True)
    check(linkpath.resolve()==(src/'labels'/split).resolve(),'Incorrect labels')
    per=[]
    for n,row in enumerate(old,1):
        c=row[key];print(split,n,'/',need,c,flush=True)
        f=src/(c+'.jsonl');cache=out/'cache'/(c+'.json')
        label=linkpath/c/'Labels-GameState.json'
        fingerprint=[sha(p) for p in (f,src/(c+'.csv'),label)]
        if cache.is_file():
            cached=read(cache);check(cached['hash']==fingerprint,'Source changed '+c)
            per+=cached['values'];continue
        streams,lag=scored_streams(src,c)
        if measured:check(np.max(lag)<=250,'Unexpected live latency, check the 250 ms plateau')
        raw=read(label)
        ims=sorted(raw['images'],key=lambda a:int(Path(a['file_name']).stem))
        valid=[all(a.get(k) for k in ('has_labeled_person','has_labeled_camera','has_labeled_pitch')) for a in ims]
        check(sum(valid)==int(row['eligible']),'Eligibility '+c)
        gt=core.references(label,[Path(f'{i:06d}.jpg') for i in range(1,751)])
        pgkeys={(str(a['image_id']),a.get('track_id')) for a in raw['annotations'] if a.get('supercategory')=='object'
                and (a.get('attributes') or {}).get('role') in ('player','goalkeeper')}
        pg=[[p for p in ff if (str(ims[i]['image_id']),p['id']) in pgkeys] for i,ff in enumerate(gt)]
        pick=lambda seq:[a for a,b in zip(seq,valid) if b]
        values=[]
        for tag,stream in streams.items():
            players=[[p for p in ff if int(p['cls']) in (1,2)] for ff in stream]
            for budget in ([100,250] if measured else ['offline']):
                keep=lag<=budget if measured else np.ones(750,bool)
                filtered=lambda frames:pick([ff if ok else [] for ff,ok in zip(frames,keep)])
                a=core.quality(pick(gt),filtered(stream));b=core.quality(pick(pg),filtered(players))
                if measured and budget==250:
                    for k,q in [('PG',b),('all',a)]:
                        for name in ('F1_2m','IDF1_2m'):compare(q[name],row[tag+'_'+k+'_'+name],c+' '+name)
                if not measured and tag=='motion12':
                    for name in ('F1_2m','IDF1_2m'):compare(a[name],row['all_'+name],c+' '+name)
                entry=dict(clip=c,game=str(raw['info']['game_id']),method=tag,ms=budget,
                           PG_F1=b['F1_2m'],PG_IDF1=b['IDF1_2m'],all_F1=a['F1_2m'],all_IDF1=a['IDF1_2m'],
                           late=int((~keep).sum()))
                if budget!=100:
                    fixed=validation.fixed_matches(core,pg,players,valid)
                    ct=validation.links(fixed,players)
                    entry.update(changes=ct['switch'],matched10=ct['pairs250'],same10=ct['same250'])
                else:entry.update(changes='',matched10='',same10='')
                values.append(entry)
                exp=export_predictions(ims,stream,keep)
                if not measured and tag=='motion12':
                    check(exp==read(gs/'pred'/'SoccerNetGS-test'/'ours'/(c+'.json')),'Frozen export mismatch '+c)
                else:dump(out/(split+'_'+tag+'_'+str(budget))/('SoccerNetGS-'+split)/'ours'/(c+'.json'),exp)
        for budget in {r['ms'] for r in values}:
            for metric in ('PG_F1','all_F1','matched10'):
                check(len({r[metric] for r in values if r['ms']==budget})==1,'Box or position exposure differs '+c)
        dump(cache,dict(hash=fingerprint,values=values))
        per+=values
    save(out/(split+'_local.csv'),per)
    return per,names

def gs_score(split,names,tag,ms,full):
    suffix='full' if full else 'pitch_only'
    name=split+'_'+tag+'_'+str(ms)
    path=out/(name+'_'+suffix+'.json')
    if not path.exists():
        print('GS-HOTA',name,suffix,flush=True)
        root=gs/'pred' if (split=='test' and tag=='motion12') else out/name
        ev.out=out
        r=ev.rescore(name+'_'+suffix,names,[full]*3,split,root)
        dump(path,r);gc.collect()
    val=read(path)
    check(set(val['clips'])==set(names),'Score inventory mismatch')
    if split=='test' and tag=='motion12':
        orig=read(gs/('test_'+suffix+'.json'))
        compare(val['value'],orig['value'],'saved GS-HOTA '+suffix)
    return val['value']

def gsr():
    combined=[];details=[]
    for split in ['valid','test']:
        per,names=pitch(split)
        for ms in ([100,250] if split=='valid' else ['offline']):
            for tag in ('motion12','combo'):
                r=[f for f in per if f['ms']==ms and f['method']==tag]
                full=gs_score(split,names,tag,ms,True)
                pos=gs_score(split,names,tag,ms,False) if split=='test' else ''
                same=round(100*sum(f['same10'] for f in r)/max(1,sum(f['matched10'] for f in r)),3) if ms!=100 else ''
                combined.append(dict(split=split,ms=ms,method=tag,PG_F1=mean(r,'PG_F1'),PG_IDF1=mean(r,'PG_IDF1'),
                    all_F1=mean(r,'all_F1'),all_IDF1=mean(r,'all_IDF1'),full_GS_HOTA=full,pitch_only=pos,
                    PG_same10_pct=same,late_records=sum(f['late'] for f in r) if split=='valid' else ''))
                save(out/'pitch_summary.csv',combined)
        use=[f for f in per if f['ms']!=100]
        before={r['clip']:r['PG_IDF1'] for r in use if r['method']=='motion12'}
        after=[r for r in use if r['method']=='combo']
        for g in ['all']+sorted({r['game'] for r in after}):
            diff=[r['PG_IDF1']-before[r['clip']] for r in after if g=='all' or r['game']==g]
            details.append(dict(split=split,game=g,clips=len(diff),PG_delta=round(float(np.mean(diff)),3),
                wins=sum(v>0 for v in diff),ties=diff.count(0),losses=sum(v<0 for v in diff)))
        save(out/'deltas.csv',details)

def tracking():
    cfg=read(mot/'settings.json')
    check(len(cfg['clips'])==49,'Unexpected MOT clips')
    ctl={r['clip']:r for r in rows(mot/'per_clip.csv') if r['mode']=='position_link' and r['ms']=='all'}
    opt={'THRESHOLD':.5,'PRINT_CONFIG':False}
    ms=[trackeval.metrics.HOTA(),trackeval.metrics.Identity(dict(opt)),trackeval.metrics.CLEAR(dict(opt))]
    results={'motion12':{},'combo':{}};per=[]
    with zipfile.ZipFile(cfg['archive']) as z:
        items=m.inventory(z)
        check([i['clip'] for i in items]==cfg['clips'],'MOT list changed')
        for n,item in enumerate(items,1):
            c=item['clip'];print('Image tracking',n,'/',len(items),c,flush=True)
            gt=m.pack(m.labels(z,item))
            streams,_=scored_streams(mot,c)
            for tag,stream in streams.items():
                pred=[]
                for group in stream:
                    frame=[]
                    for p in group:
                        x,y,b,d=p['box'];frame.append((p['id'],(x,y,b-x,d-y)))
                    pred.append(frame)
                result=m.evaluate(gt,pred,ms);results[tag][c]=result;sc=m.scores(result)
                if tag=='motion12':
                    for k in ('HOTA','IDF1','switches','TP','FP','FN'):compare(sc[k],ctl[c][k],c+' '+k)
                per.append(dict(clip=c,game=item['game'],mode=tag,**sc))
            save(out/'mot_per_clip.csv',per)
    combined=[]
    for tag,r in results.items():
        for group,ids in [('all',cfg['clips']),('excluding_prior_D',[c for c in cfg['clips'] if c not in cfg['prior']])]:
            if ids:
                val=m.scores([metric.combine_sequences({c:r[c][i] for c in ids}) for i,metric in enumerate(ms)])
                combined.append(dict(group=group,clips=len(ids),method=tag,**{key:val[key] for key in ['HOTA','IDF1','DetA','AssA','switches','precision','recall']}))
    save(out/'mot_summary.csv',combined)

def main():
    global ev,m,core,validation,Link,Continuity
    check(version('sn-trackeval')=='0.4.0','Wrong scorer')
    for path,cfg,files in [(live,'plan.json',['validation.py','continuity.py','core.py','link.py']),
            (gs,'settings.json',['run.py','core.py','link.py']),(mot,'settings.json',['run.py','link.py'])]:
        config=read(path/cfg)
        for name in files:check(sha(path/name)==config['code'][name],'Changed source '+str(path/name))
    check(sha(live/'link.py')==sha(mot/'link.py')==sha(gs/'link.py'),'Motion12 mismatch')
    check(sha(live/'core.py')==sha(gs/'core.py'),'Scorer mismatch')
    plan=dict(script=sha(Path(__file__)),live=sha(live/'plan.json'),gsr=sha(gs/'settings.json'),mot=sha(mot/'settings.json'),
        note='Shift25 + Motion12 fixed by prior validation. 44 paced validation clips. Retrospective offline ID-only comparison on previously viewed GSR and MOT test footage. No combined test timing.')
    if (out/'plan.json').is_file():check(read(out/'plan.json')==plan,'Changed run configuration')
    dump(out/'plan.json',plan)
    ev=module('gsr_eval',gs/'run.py');m=module('image_eval',mot/'run.py')
    core=module('metrics_local',live/'core.py');validation=module('validation_pair',live/'validation.py')
    Link=module('link_local',live/'link.py').Link
    Continuity=module('tracker_local',live/'continuity.py').Continuity
    gsr()
    if not (out/'mot_summary.csv').is_file():tracking()
    lines=['=== P1A ID FOLLOW-UP SUMMARY ===',
        'Validation: paired live timing, 44 clips. No record exceeded 250 ms, so 500/1000/2000 ms give the same scores as 250 ms.',
        'Test: retrospective ID changes only on 49 previously analysed clips. No new timing. MOT and GSR video overlaps.',
        'Local F1 and IDF1 at 2 m, equal clip means. PG excludes referees. 10s same ID conditioned on both image matches.',
        'Full GS-HOTA includes attributes with null jerseys. Pitch-only diagnostic on test.',
        (out/'pitch_summary.csv').read_text().strip(),(out/'deltas.csv').read_text().strip(),
        'Image tracking, positioned people including referees, combined TrackEval. Original IDs and scores checked.',
        (out/'mot_summary.csv').read_text().strip(),'Saved '+str(out)]
    text='\n'.join(lines)+'\n';(out/'summary.txt').write_text(text);print(text,flush=True)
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
nohup results/tracklab_gsr_8kfyvshr/sn/.venv/bin/python -u "$d/run.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "P1a ID follow-up | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 36 $d/run.log"
echo "After interruption, resume the same folder with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
