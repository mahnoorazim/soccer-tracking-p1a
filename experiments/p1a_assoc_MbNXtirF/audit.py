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

