#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
py=.venv/bin/python
test -x "$py" || { echo "Missing project environment"; exit 1; }
test -s results/player_continuity_eqZDeGd2/continuity.py || { echo "Missing previous continuity study"; exit 1; }
d=$(mktemp -d "$PWD/results/pitch_continuity_XXXXXXXX")
cat > "$d/study.py" <<'PY'
"""Read saved validation records. Relabel only. No test input or adjustment of operating points."""
import sys, hashlib, json, csv, time, importlib.util
from pathlib import Path
from collections import Counter
import numpy as np
out=Path(__file__).resolve().parent
base=Path('results/frozen_gsr_V8T97i35').resolve()
extra=Path('results/p1a_exit_qFeAm3aK/base').resolve()
prev=Path('results/player_continuity_eqZDeGd2').resolve()
methods=('raw','motion12','shift25','shift25_motion12')
def check(x,msg):
    if not x:raise RuntimeError(msg)
def load(p):return json.loads(p.read_text())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def module(p):
    spec=importlib.util.spec_from_file_location('validation_'+p.stem,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def percent(n,d):return round(100*n/d,3) if d else 'NA'

def replay(records,clock,Link,Continuity):
    current=Link(12,False);stack=Link(12,False)
    shift=Continuity(window=25,pan=True,soft=False)
    streams={k:[] for k in methods}
    ms=[]
    last_epoch=None
    for i,(r,row) in enumerate(zip(records,clock)):
        e=r['epoch'];tr=r['tracks']
        check(i==r['frame0']==int(row['frame0']) and r['wall_time_unix_ns']==int(row['wall_time_unix_ns']),'Record/time mismatch')
        check(float(row['latency_ms'])<=2000,'Unexpected late control record')
        positioned=[p for p in tr if p['xy'] is not None]
        prior=current.step(i,e,tr)
        check([p['id'] for p in prior]==[p['pitch_id'] for p in positioned] and len(prior)==int(row['positions']),'Motion12 mismatch at '+str(i))
        start=time.perf_counter_ns()
        if e!=last_epoch:
            shift.reset()
            last_epoch=e
        frame=[]
        for p in tr:
            x,y,rgt,b=p['box']
            frame.append([p['id'],[x,y,rgt-x,b-y]])
        stamped=shift.step(frame,[int(p['cls']) for p in tr])
        new=[dict(p,id=tid) for p,(tid,_) in zip(tr,stamped)]
        ms.append((time.perf_counter_ns()-start)*1e-6)
        both=stack.step(i,e,new)
        outputs={'raw':[dict(p,id=(e,p['id'])) for p in positioned],
                 'motion12':prior,
                 'shift25':[dict(p,id=(e,p['id'])) for p in new if p['xy'] is not None],
                 'shift25_motion12':both}
        for k,group in outputs.items():
            check(len(group)==len(positioned)==len(set(p['id'] for p in group)),'Duplicate or missing ID')
            check(all((p['box'],p['xy'],p['cls'])==(q['box'],q['xy'],q['cls']) for p,q in zip(positioned,group)),'Geometry changed')
            streams[k].append(group)
    return streams,ms

def fixed_matches(core,gt,pr,valid):
    # Player/keeper image matching is independent of predicted IDs and time.
    matched=[];visible=[]
    for i,(g,p) in enumerate(zip(gt,pr)):
        visible.append({x['id'] for x in g} if valid[i] else set())
        hit={}
        if g and p and valid[i]:
            v=core.ious(g,p)
            for a,b in zip(*core.match(v,v>=.5)):hit[g[a]['id']]=int(b)
        matched.append(hit)
    return visible,matched

def links(fixed,pr):
    visible,match=fixed
    ct=Counter();last={}
    for t,group in enumerate(match):
        for g,j in group.items():
            value=pr[t][j]['id']
            if g in last:
                ct['links']+=1;ct['switch']+=int(value!=last[g])
            last[g]=value
        for lag in [25,125,250]:
            if t<lag:continue
            ct[f'visible{lag}']+=len(visible[t]&visible[t-lag])
            for g in group.keys()&match[t-lag].keys():
                ct[f'pairs{lag}']+=1
                ct[f'same{lag}']+=int(pr[t][group[g]]['id']==pr[t-lag][match[t-lag][g]]['id'])
    return ct

def one(d,c,control,core,Link,Continuity):
    rec=[json.loads(line) for line in (d/(c+'.jsonl')).read_text().splitlines()]
    timing=rows(d/(c+'.csv'))
    check(len(rec)==len(timing)==750,'Incomplete clip '+c)
    streams,ms=replay(rec,timing,Link,Continuity)
    # Use the labels only after the causal pass has finished.
    label=d/'labels'/'valid'/c/'Labels-GameState.json'
    raw=load(label)
    ims=sorted(raw['images'],key=lambda x:int(Path(x['file_name']).stem))
    valid=[all(a.get(k) for k in ('has_labeled_person','has_labeled_camera','has_labeled_pitch')) for a in ims]
    check(sum(valid)==int(control['eligible']),'Eligibility mismatch '+c)
    gt=core.references(label,[Path(f'{i:06d}.jpg') for i in range(1,751)])
    pg_keys={(str(a['image_id']),a.get('track_id')) for a in raw['annotations']
             if a.get('supercategory')=='object' and (a.get('attributes') or {}).get('role') in ('player','goalkeeper')}
    pg=[[p for p in frame if (str(ims[i]['image_id']),p['id']) in pg_keys] for i,frame in enumerate(gt)]
    take=lambda data:[a for a,ok in zip(data,valid) if ok]
    results=[];fixed=None;ids={}
    for k,stream in streams.items():
        players=[[p for p in frame if int(p['cls']) in (1,2)] for frame in stream]
        if fixed is None:fixed=fixed_matches(core,pg,players,valid)
        ct=links(fixed,players)
        a=core.quality(take(gt),take(stream))
        p=core.quality(take(pg),take(players))
        check('NA' not in (p['IDF1_2m'],a['IDF1_2m']),'Unavailable identity score '+c)
        if k in ('raw','motion12'):
            oldkey='raw_IDF1' if k=='raw' else 'by2s_IDF1_2m'
            check(abs(float(control[oldkey])-a['IDF1_2m'])<.005 and abs(float(control['by2s_F1_2m'])-a['F1_2m'])<.005,'Control mismatch '+c+' '+k)
        results.append(dict(clip=c,game=str(raw['info']['game_id']),method=k,PG_F1=p['F1_2m'],PG_IDF1=p['IDF1_2m'],
                           all_F1=a['F1_2m'],all_IDF1=a['IDF1_2m'],PG_ref=p['ref'],PG_pred=p['pred'],
                           PG_changes=ct['switch'],PG_links=ct['links'],
                           **{f'{key}{lag}':ct[f'{key}{lag}'] for lag in (25,125,250) for key in ('same','pairs','visible')}))
        ids[k]=[[p['id'] for p in frame] for frame in stream]
    for key in ('PG_F1','all_F1','PG_ref','PG_pred','PG_links','pairs25','pairs125','pairs250'):
        check(len({r[key] for r in results})==1,'Changing geometry or exposure '+key)
    (out/(c+'_ids.json')).write_text(json.dumps(ids))
    return results,ms

def main():
    require_source=load(prev/'plan.json')['sources']['continuity.py']
    check(sha(prev/'continuity.py')==require_source,'Previous shift code changed')
    paths=[(base,'valid_clips.csv',5),(extra,'clips.csv',6)]
    meta={'script':sha(Path(__file__)),'shift':require_source,'inputs':{},'protocol':'Only prior validation clips, existing box adapter. No new live timing. Fixed geometry. Primary outcome equal-clip PG IDF1 at 2m.'}
    for d,_,_ in paths:
        cfg=load(d/'settings.json')
        for name in ['core.py','link.py']:
            check(sha(d/name)==cfg['code'][name]==sha(base/name),'Different pipeline '+name)
            meta[name]=cfg['code'][name]
    core=module(base/'core.py')
    Link=module(base/'link.py').Link
    Continuity=module(prev/'continuity.py').Continuity
    results=[];times=[];names=[]
    for d,fn,count in paths:
        table=rows(d/fn)
        check(len(table)==count and sorted(r['run'] for r in table)==sorted(load(d/'settings.json')['clips']['valid']),'Unexpected validation set')
        for r in table:
            c=r['run']
            check(c not in names,'Duplicate clip '+c)
            names.append(c)
            print(f'[{len(names)}/11] {c} | replaying saved validation tracks',flush=True)
            meta['inputs'][c]={str(p):sha(p) for p in (d/(c+'.jsonl'),d/(c+'.csv'),d/'labels'/'valid'/c/'Labels-GameState.json')}
            batch,ms=one(d,c,r,core,Link,Continuity)
            results+=batch;times+=ms
            save(out/'per_clip.csv',results)
    (out/'plan.json').write_text(json.dumps(meta,indent=2))
    pg={(r['clip'],r['method']):r['PG_IDF1'] for r in results}
    games=sorted({r['game'] for r in results})
    summary=[]
    for k in methods:
        sel=[r for r in results if r['method']==k]
        mean=lambda key:round(float(np.mean([r[key] for r in sel])),3)
        count=lambda key:sum(r[key] for r in sel)
        delta=[pg[c,k]-pg[c,'motion12'] for c in names]
        summary.append(dict(mode=k,PG_F1=mean('PG_F1'),PG_IDF1=mean('PG_IDF1'),delta_vs_motion12=round(float(np.mean(delta)),3),
            wins=sum(x>0 for x in delta),losses=sum(x<0 for x in delta),PG_changes=count('PG_changes'),
            **{f'same_{lag//25}s':percent(count('same'+str(lag)),count('pairs'+str(lag))) for lag in (25,125,250)},
            all_F1=mean('all_F1'),all_IDF1=mean('all_IDF1')))
    save(out/'combined.csv',summary)
    lines=['=== P1A PITCH CONTINUITY SUMMARY ===',f'{len(names)} prior validation clips | {len(games)} games | raw and motion12 scores reproduced | {len(times)} frames',
           'F1 and IDF1 at 2 m, equal clip means. PG = players and goalkeepers. Original adapter for every method.',
           (out/'combined.csv').read_text().strip(),'PG IDF1 | game | '+' | '.join(methods)]
    for c in names:
        lines.append(c+' | '+next(r['game'] for r in results if r['clip']==c)+' | '+' | '.join(str(pg[c,k]) for k in methods))
    for g in games:
        sub=[r['clip'] for r in results if r['game']==g and r['method']=='motion12']
        lines.append('Game '+g+' mean PG IDF1 | '+' | '.join(str(round(float(np.mean([pg[c,k] for c in sub])),2)) for k in methods))
    lines+=['PG changes use consecutive matches by image IoU >= .50, independent of ID. Different from CLEAR.',
            'Same ID conditional on matched endpoints at 1/5/10 s. Pairs matched/eligible: '+' | '.join(str(count('pairs'+str(t)))+'/'+str(count('visible'+str(t))) for t in (25,125,250)),
            'Shift step CPU p95 ms '+str(round(float(np.percentile(times,95)),3))+' | no fresh live timing or test runs.',
            'Saved '+str(out)]
    text='\n'.join(lines)+'\n';(out/'summary.txt').write_text(text);print(text,flush=True)
if __name__=='__main__':main()
PY
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
touch "$d/run.log"
nohup "$py" -u "$d/study.py" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "P1a pitch continuity | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 32 $d/run.log"
tail --pid="$pid" -n 5 -f "$d/run.log"
wait "$pid"
)
