#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
py=results/tracklab_gsr_8kfyvshr/sn/.venv/bin/python
test -x "$py" || { echo 'Missing original TrackEval environment'; exit 1; }
d=$(mktemp -d results/id_switch_audit_XXXXXXXX)
cat > "$d/audit.py" <<'PY'
"""Read-only post hoc CLEAR switch audit. Display and save counts, never fit or run a detector."""
from pathlib import Path
from collections import Counter,defaultdict
from importlib import metadata,util
import zipfile,sys,re,json,hashlib,csv
import numpy as np
from scipy.optimize import linear_sum_assignment
from trackeval.datasets._base_dataset import _BaseDataset
from trackeval.metrics import CLEAR
dest=Path(__file__).resolve().parent
src=Path('results/frozen_mot_8dezkhqe').resolve()
modes=('boxes','position_raw','position_link')
def check(ok,why):
    if not ok:raise RuntimeError(why)
def load(p):
    spec=util.spec_from_file_location('original_mot',p)
    m=util.module_from_spec(spec);spec.loader.exec_module(m);return m
def rate(n,d):return round(n*100/d,3) if d else 'NA'
def gaptype(step):
    if step==1:return 'adjacent'
    if step<=12:return 'step_2_12'
    if step<=25:return 'step_13_25'
    return 'step_26plus'
def why(r,key):
    if r.get('state','live')!='live':return 'gate'
    if int(r.get('skip',0)):return 'skip'
    if not int(r.get('raw_boxes',r['boxes'])):return 'no_tracks'
    if not int(r['boxes']):return 'filtered'
    if key!='boxes' and not int(r['positions']):return 'no_position'
    return 'has_output'
def group(k):
    for role in ('player','goalkeeper','referee'):
        if k.strip().lower().startswith(role):return role
    raise ValueError('Unknown role')
def records(m,c,gt,stream,lag,roles,clock,mode,summary,edges):
    # Reconstruct the exact sn-trackeval 0.4.0 CLEAR tie-breaking rule.
    # An empty timestep skips the assignment, leaving previous matches untouched.
    kp,total,gids,gb=m.pack(gt)
    use=[s if lag[t]<=2000 else [] for t,s in enumerate(stream)]
    nids,predn,pids,pb=m.pack(use)
    sim=[_BaseDataset._calculate_box_ious(a,b,box_format='xywh') for a,b in zip(gb,pb)]
    flags=dict(num_timesteps=len(gt),num_gt_ids=kp,num_gt_dets=total,num_tracker_ids=nids,num_tracker_dets=predn,
               gt_ids=gids,tracker_ids=pids,similarity_scores=sim)
    clear=CLEAR({'PRINT_CONFIG':False,'THRESHOLD':.5}).eval_sequence(flags)
    prev=np.full(kp,-1,dtype=int)
    eps=np.finfo(float).eps
    last={};last_owner={};seen=set();current={};switchset=set()
    epoch=np.array([int(r['epoch']) for r in clock])
    reasons=[why(r,mode) for r in clock]
    marked=[set(k for k,b in frame) for frame in gt]
    tp=sw=0;skips=Counter()
    for t,(gg,pp,ss) in enumerate(zip(gids,pids,sim)):
        if not len(gg) or not len(pp):
            seen.update(pp.tolist());continue
        score=1000*(pp[None,:]==prev[gg[:,None]])+ss
        score[ss<.5-eps]=0.
        u,v=linear_sum_assignment(-score)
        keep=score[u,v]>eps
        u,v=u[keep],v[keep]
        prev.fill(-1);prev[gg[u]]=pp[v];tp+=len(u)
        # Nearest concurrent reference overlap is a crowding proxy only.
        overlaps=_BaseDataset._calculate_box_ious(gb[t],gb[t],box_format='xywh')
        np.fill_diagonal(overlaps,0.)
        near=overlaps.max(axis=1)
        now={}
        for a,b in zip(u,v):
            g,box=gt[t][a]
            ident=int(pp[b]);rid=use[t][b][0]
            role=roles[g]
            height=float(box[3]);occ=float(near[a])
            now[g]=(t,ident,rid,height,occ,float(ss[a,b]))
            if g not in last:continue
            j,old,oldid,oh,oc,oi=last[g]
            dt=t-j
            change=ident!=old
            reset=epoch[t]!=epoch[j]
            if reset:context='epoch_change'
            elif dt==1:context='adjacent'
            elif any(g not in marked[f] for f in range(j+1,t)):context='reference_gap'
            elif any(reasons[f]!='has_output' for f in range(j+1,t)):context='output_gap'
            else:context='unmatched_with_outputs'
            status='new' if ident not in seen else ('from_other' if ident in last_owner and last_owner[ident]!=g else 'seen')
            crowd='overlap_ge_0.20' if max(occ,oc)>=.20 else 'overlap_lt_0.20'
            size='lt_40px' if height<40 else ('40_79px' if height<80 else '80plus_px')
            key=(g,j,t)
            current[key]=change
            for axis,value in [('total','all'),('role',role),('step',gaptype(dt)),('context',context),('height',size),('neighbor',crowd),('clip',c)]:
                z=summary[mode,axis,value];z[0]+=1;z[1]+=int(change)
            if role in ('player','goalkeeper'):
                z=summary[mode,'players_and_keepers',context];z[0]+=1;z[1]+=int(change)
            if not change:continue
            sw+=1;switchset.add(key)
            summary[mode,'previous_id','still_emitted' if old in pp else 'missing_on_return'][1]+=1
            summary[mode,'incoming',status][1]+=1
            if context=='output_gap':
                reasons_between=Counter(reasons[j+1:t]);reasons_between.pop('has_output',None)
                skips[reasons_between.most_common(1)[0][0]]+=1
            edges.append(dict(clip=c,mode=mode,reference=g,role=role,previous_frame0=j,frame0=t,step_frames=dt,
                previous_id=str(oldid),new_id=str(rid),context=context,incoming=status,
                height_px=round(height,2),max_neighbor_iou=round(max(occ,oc),3),
                box_iou_before=round(oi,3),box_iou_after=round(float(ss[a,b]),3)))
        seen.update(pp.tolist())
        last.update(now)
        for g,item in now.items():last_owner[item[1]]=g
    expected=(sw,tp,predn-tp,total-tp)
    check(expected==tuple(int(clear[k]) for k in ('IDSW','CLR_TP','CLR_FP','CLR_FN')),f'CLEAR mismatch {c} {mode}')
    check(len(switchset)==sw,'Duplicate event key')
    return expected,current,skips

def audit(m,folder,expect=None):
    cfg=m.read(folder/'settings.json')
    check(metadata.version('sn-trackeval')=='0.4.0','Use the original TrackEval environment')
    if cfg.get('code',{}).get('run.py'):
        check(m.sha(folder/'run.py')==cfg['code']['run.py'],'Frozen source changed')
    reference={(r['clip'],r['mode']):tuple(int(r[k]) for k in ('switches','TP','FP','FN')) for r in m.table(folder/'per_clip.csv') if r['ms']=='2000'}
    agg=defaultdict(lambda:[0,0]);events=[];stats=[];paired=Counter();outages=Counter()
    tested=0
    with zipfile.ZipFile(cfg['archive']) as archive:
        clips=m.inventory(archive)
        check([v['clip'] for v in clips]==cfg['clips'],'Different split')
        for ci,d in enumerate(clips,1):
            c=d['clip']
            gt=m.labels(archive,d)
            desc=archive.read(d['prefix']+'gameinfo.ini').decode('utf-8-sig')
            roles={int(k):v for k,v in re.findall(r'(?im)^\s*trackletID_(\d+)[ \t]*=[ \t]*([^;\r\n]+)',desc)}
            roles={k:group(roles[k]) for k in {g for f in gt for g,b in f}}
            streams,lag=m.boxes(c,d['n'])
            timing=m.table(folder/(c+'.csv'))
            with (folder/(c+'.jsonl')).open() as f:
                for row,line in zip(timing,f):row['epoch']=json.loads(line)['epoch']
            check(all('epoch' in r for r in timing),'Missing epoch information')
            data={}
            for mode in modes:
                val,trans,causes=records(m,c,gt,streams[mode],lag,roles,timing,mode,agg,events)
                check(val==reference[c,mode],f'Saved table disagreement {c} {mode}: {val} vs {reference[c,mode]}')
                tested+=1
                stats.append(dict(clip=c,game=d['game'],mode=mode,switches=val[0],TP=val[1],FP=val[2],FN=val[3]))
                if mode=='boxes':outages.update(causes)
                else:data[mode]=trans
            # Compare only the same reference player and exactly the same two matched frames.
            a,b=data['position_raw'],data['position_link']
            for k in a.keys()|b.keys():
                if k not in a:paired['link_only_switch' if b[k] else 'link_only_stable']+=1
                elif k not in b:paired['raw_only_switch' if a[k] else 'raw_only_stable']+=1
                else:paired[{(True,True):'both_switch',(False,False):'both_stable',(True,False):'removed',(False,True):'introduced'}[a[k],b[k]]]+=1
            if ci%5==0 or ci==len(clips):print('Checked',ci,'/',len(clips),'clips',flush=True)
    totals=[agg[k,'total','all'][1] for k in modes]
    if expect is not None:check(totals==list(expect),'Unexpected totals '+str(totals))
    check(totals[1]==paired['removed']+paired['both_switch']+paired['raw_only_switch'],'Raw accounting')
    check(totals[2]==paired['introduced']+paired['both_switch']+paired['link_only_switch'],'Linked accounting')
    groups=[dict(mode=k,category=a,group=g,links=n if a not in ('incoming','previous_id') else '',switches=s,
                 switches_per100=rate(s,n),share_pct=rate(s,agg[k,'total','all'][1])) for (k,a,g),(n,s) in sorted(agg.items())]
    m.save(dest/'per_clip.csv',stats);m.save(dest/'breakdown.csv',groups)
    if events:m.save(dest/'events.csv',events)
    lines=['=== P1A ID SWITCH AUDIT ===',f'{len(clips)} clips | {tested} clip/mode checks passed vs CLEAR and saved TP, FP, FN, ID switches',
           'All boxes / positioned raw / positioned linked | '+str(totals),
           'All boxes | step is distance between matched frames, 25 frames per second',
           'category,group,transitions,switches,switches_per_100,share_of_switches_pct']
    for axis in ('total','role','step','context','players_and_keepers','neighbor','height'):
        for r in groups:
            if r['mode']=='boxes' and r['category']==axis:lines.append(','.join(str(r[k]) for k in ['category','group','links','switches','switches_per100','share_pct']))
    lines+=['Incoming ID among all box switches '+str({k:agg['boxes','incoming',k][1] for k in ('new','from_other','seen')}),
            'Old ID on switch frame '+str({k:agg['boxes','previous_id',k][1] for k in ('still_emitted','missing_on_return')}),
            'Output-gap switches by most frequent missing-output reason '+str(dict(outages)),
            'Positioned raw vs linked | same reference and endpoints | removed %d, introduced %d, both switched %d, both stable %d'%(paired['removed'],paired['introduced'],paired['both_switch'],paired['both_stable']),
            'Different matched endpoints | raw-only switches %d, linked-only switches %d'%(paired['raw_only_switch'],paired['link_only_switch']),
            'Contexts are exclusive in order: epoch change, adjacent, reference absent during gap, output missing during gap, unmatched with other outputs. Overlap is a proxy, not proof of occlusion.',
            'Incoming new = ID first emitted in this stream. From_other = last matched to a different reference. Switch counts are not unique players.',
            'Saved '+str(dest)]
    (dest/'paired.json').write_text(json.dumps(paired,indent=2))
    (dest/'summary.txt').write_text('\n'.join(lines)+'\n')
    print(*lines,sep='\n',flush=True)

if __name__=='__main__':
    m=load(src/'run.py')
    audit(m,src,(7478,7213,6368))
PY
unset PYTHONPATH PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
touch "$d/run.log"
nohup "$py" -u "$d/audit.py" > "$d/run.log" 2>&1 < /dev/null &
pid=$!
echo "Saved-track audit | PID $pid | Ctrl+C stops log viewing only"
echo "Check later with tail -n 45 $HOME/soccer_tracking/$d/run.log"
tail -n 5 --pid="$pid" -f "$d/run.log"
wait "$pid"
)
