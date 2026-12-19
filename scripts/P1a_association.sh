#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
test -x .venv/bin/python || { echo "Project environment missing"; exit 1; }
test -x results/tracklab_gsr_8kfyvshr/sn/.venv/bin/python || { echo "Scoring environment missing"; exit 1; }
dest=$(mktemp -d results/p1a_assoc_XXXXXXXX)
cat > "$dest/main.py" <<'PY'
from pathlib import Path
from collections import Counter,defaultdict
import sys,os,hashlib,zipfile,json,time,csv,tempfile,subprocess,shutil,importlib.util,re
from association import check,Trace,observe,output
import numpy as np
out=Path(__file__).resolve().parent
src=Path('results/frozen_mot_8dezkhqe').resolve()
clips=['SNMOT-'+c for c in ['071','112','076','105','067']]
modes=['original','direct','bridge','low','iou_low']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def dump(p,doc):
    t=p.with_suffix('.partial');t.write_text(json.dumps(doc,allow_nan=False,indent=1));t.replace(p)
def save(p,rows):
    if rows:
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def train():
    return next((p for p in [Path('resources/p1a_dec13/data/SN-Tracking-2023/train.zip'),Path('data/tracking/train.zip')] if p.is_file()),None)
def sequences(m,z):
    # Limit inventory to the development clips only.
    class View:
        def namelist(self):
            return [k for k in z.namelist() if any('/'+c+'/' in '/'+k for c in clips)]
        def read(self,k):return z.read(k)
    dd={v['clip']:v for v in m.inventory(View())}
    check(set(dd)==set(clips) and all(v['n']==750 for v in dd.values()),'Expected the same five training clips')
    return [dd[c] for c in clips]

def generate():
    import cv2
    cfg=read(src/'settings.json')
    for name in ['tracker.py','run.py']:
        check(sha(src/name)==cfg['code'][name],'Frozen source changed '+name)
    check(train() is not None,'Missing SN-Tracking training archive')
    shutil.copyfile(src/'tracker.py',out/'tracker.py')
    import tracker
    from yolox.tracker.byte_tracker import STrack
    m=module('base_mot',src/'run.py')
    trace=Trace();trace.install(STrack)
    cv2.setNumThreads(2)
    plan=dict(clips=clips,archive=str(train()),source=sha(src/'settings.json'),weights=sha(tracker.weights),code={p.name:sha(p) for p in out.glob('*.py')},
         device=tracker.torch.cuda.get_device_name(),detector='Darkmyter 640 NMS .70, cache >.10 then high subset >.25, no replay or pitch pipeline. Offline comparison only.',
         variants=dict(original='high inputs, original independent argmax box adapter',direct='same tracker instance, actual high assignments',bridge='low inputs, actual assignments, emit high only',low='same low tracker as bridge, emit both',iou_low='low plus no score fusion on association, emit both'))
    if (out/'plan.json').exists():check(plan==read(out/'plan.json'),'Different configuration on resume')
    dump(out/'plan.json',plan)
    model=tracker.YOLO(str(tracker.weights))
    classes={str(v).lower().strip():int(k) for k,v in model.names.items()}
    people={classes[k] for k in ['player','goalkeeper','referee']}
    def detect(im,threshold):
        return model.predict(im,imgsz=640,device=0,conf=threshold,iou=.7,verbose=False)[0].boxes.data.cpu().numpy()
    def run(d,frame_list):
        c=d['clip'];shape=tuple(d['shape'])
        for _ in range(3):detect(np.zeros(shape,np.uint8),.10)
        cache=out/(c+'_det.json')
        if not cache.exists():
            frames=[];checks=0;different=[]
            for i,f in enumerate(frame_list):
                im=cv2.imread(str(f));check(im is not None and im.shape==shape,'Frame error '+c)
                boxes=detect(im,.10)
                # Confirm high cutoff parity against an independent detector call on a fixed sample.
                if i%75==0:
                    hi=detect(im,.25);sub=boxes[boxes[:,4]>.25]
                    if hi.shape!=sub.shape or not np.allclose(hi,sub,rtol=1e-5,atol=1e-4):different.append(i)
                    checks+=1
                frames.append(boxes.tolist())
                if (i+1)%250==0:print(c,'detections',i+1,'/750',flush=True)
            dump(cache,dict(frames=frames,checks=checks,different=different))
        record=read(cache);frames=record['frames']
        check(len(frames)==750 and record['checks']==10,'Detection cache mismatch')
        series={k:[] for k in modes};diag={}
        for variant in ['high','low','iou_low']:
            # Reset the static ID counter between independent tracker passes.
            tracker.BaseTrack._count=0
            args=tracker.SimpleNamespace(**vars(tracker.args))
            args.mot20=(variant=='iou_low')
            state=tracker.BYTETracker(args,frame_rate=25)
            stats=Counter()
            for a in frames:
                boxes=np.array(a,np.float32).reshape(-1,6)
                if variant=='high':boxes=boxes[boxes[:,4]>.25]
                legacy,direct=observe(state,boxes,trace,shape,tracker.bbox_ious,stats)
                if variant=='high':
                    series['original'].append(output(boxes,legacy,people))
                    series['direct'].append(output(boxes,direct,people))
                else:
                    series[variant].append(output(boxes,direct,people))
                    if variant=='low':series['bridge'].append(output(boxes,direct,people,True))
            diag[variant]=dict(stats)
        check(all(len(v)==750 for v in series.values()),'Stream length mismatch')
        dump(out/(c+'_variants.json'),dict(streams=series,diagnostics=diag,checks=record['checks'],different=record['different']))
        print(c,'association done',dict(diag['high']),flush=True)
    with zipfile.ZipFile(train()) as z:
        for d in sequences(m,z):
            c=d['clip']
            if (out/(c+'_variants.json')).is_file():continue
            with tempfile.TemporaryDirectory(dir=out) as folder:
                frames=[]
                if not (out/(c+'_det.json')).is_file():
                    for k in d['images']:
                        p=Path(folder)/Path(k).name;p.write_bytes(z.read(k));frames.append(p)
                run(d,frames)
    print('Saved development variants. Scoring now.',flush=True)

def score():
    from importlib.metadata import version
    import trackeval
    import audit
    check(version('sn-trackeval')=='0.4.0','Wrong scoring environment')
    m=module('base_mot',src/'run.py')
    opts={'THRESHOLD':.5,'PRINT_CONFIG':False}
    metrics=[trackeval.metrics.HOTA(),trackeval.metrics.Identity(dict(opts)),trackeval.metrics.CLEAR(dict(opts))]
    checks=0;diff=0;allres=defaultdict(dict);diag=Counter();per=[];agg=defaultdict(lambda:[0,0]);events=[]
    with zipfile.ZipFile(train()) as z:
        for d in sequences(m,z):
            c=d['clip'];gt=m.labels(z,d)
            desc=z.read(d['prefix']+'gameinfo.ini').decode('utf-8-sig')
            roles={int(k):v for k,v in re.findall(r'(?im)^\s*trackletID_(\d+)[ \t]*=[ \t]*([^;\r\n]+)',desc)}
            roles={k:audit.group(roles[k]) for k in {i for f in gt for i,b in f}}
            rec=read(out/(c+'_variants.json'));diag.update(rec['diagnostics']['high'])
            checks+=rec['checks'];diff+=len(rec['different'])
            prior=None
            for mode in modes:
                stream=rec['streams'][mode]
                res=m.evaluate(m.pack(gt),stream,metrics);allres[mode][c]=res
                metrics_row=m.scores(res)
                clock=[dict(epoch=0,boxes=len(boxes),positions=len(boxes)) for boxes in stream]
                counts,current,_=audit.records(m,c,gt,stream,np.zeros(len(gt)),roles,clock,mode,agg,events)
                check(counts[0]==metrics_row['switches'],'Switch count differs')
                if mode=='original':prior=current
                else:
                    common=prior.keys()&current.keys()
                    diag[mode,'shared']+=len(common)
                    diag[mode,'removed']+=sum(prior[k] and not current[k] for k in common)
                    diag[mode,'introduced']+=sum(current[k] and not prior[k] for k in common)
                per.append(dict(clip=c,mode=mode,**metrics_row))
            print('Scored',c,flush=True)
    save(out/'per_clip.csv',per);save(out/'events.csv',events)
    lines=['=== P1A ASSOCIATION SUMMARY ===',f'{len(clips)} SNMOT training clips | {len(clips)*750} frames | no new test scores',
         f'High subset vs independent .25 detector call, sampled frames agreeing in order: {checks-diff}/{checks}',
         'Original adapter | active tracks, different nearest-box choices, overwrites, shared boxes with different IDs: '+str([diag[k] for k in ('active','different_choice','overwrites','shared_box_id_difference')])]
    rows=[]
    for mode in modes:
        res=allres[mode]
        scores=m.scores([metric.combine_sequences({c:res[c][i] for c in clips}) for i,metric in enumerate(metrics)])
        def mean(k):return round(float(np.mean([r[k] for r in per if r['mode']==mode])),3)
        def sw(axis,group):return agg[mode,axis,group][1]
        def rate(axis,group):
            links,n=agg[mode,axis,group];return audit.rate(n,links)
        players=sum(sw('role',k) for k in ('player','goalkeeper'))
        rows.append(dict(mode=mode,HOTA=scores['HOTA'],IDF1=scores['IDF1'],precision=scores['precision'],recall=scores['recall'],
            switches=scores['switches'],player_GK=players,referee=sw('role','referee'),adjacent=sw('step','adjacent'),step2_12=sw('step','step_2_12'),
            switch_rate=rate('total','all'),overlap_rate=rate('neighbor','overlap_ge_0.20'),mean_HOTA=mean('HOTA'),mean_IDF1=mean('IDF1')))
    save(out/'combined.csv',rows)
    lines.extend(['Image metrics combined except equal-clip means. Switches include referees. Overlap rate per 100 overlapping transitions.',
         (out/'combined.csv').read_text().strip(),'Per-clip IDF1 | '+' | '.join(modes)])
    for c in clips:
        lines.append(c+' | '+' | '.join(str(round(m.scores(allres[k][c])['IDF1'],3)) for k in modes))
    lines.append('Same reference and endpoints vs original | shared links, switches removed, introduced')
    for k in modes[1:]:
        lines.append(k+' | '+str([diag[k,q] for q in ['shared','removed','introduced']]))
    lines.extend(['Original/direct share the same high tracker. Bridge/low share the lower-cutoff tracker.',
        'Bridge only emits high observations. Low emits both. iou_low also turns off score fusion.',
        'Box-only development study. No live latency or pitch claim. Saved '+str(out)])
    text='\n'.join(lines)+'\n';(out/'summary.txt').write_text(text);print(text,flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['score']:score()
    else:generate()
PY
cat > "$dest/association.py" <<'PY'
"""Association variants. Track observations are linked at ByteTrack's actual update, before Kalman smoothing."""
import numpy as np
from collections import Counter
from types import SimpleNamespace

def check(x,why):
    if not x:raise RuntimeError(why)

class Trace:
    def __init__(self):
        self.bound={}
        self.arr=np.zeros((0,5))
        self.used=set()
    def start(self,arr):
        self.arr=arr
        self.bound={}
        self.used=set()
    def identify(self,obs):
        # New STrack observations are unfiltered xyxy detections. Coordinates were truncated
        # by the original adapter. Confidence breaks ties on equal integer coordinates.
        box=np.asarray(obs.tlbr,float)
        near=np.flatnonzero((np.max(np.abs(self.arr[:,:4]-box),axis=1)<.01)&(np.abs(self.arr[:,4]-float(obs.score))<1e-5))
        candidates=[int(j) for j in near if j not in self.used]
        check(len(candidates)==1,'Expected a unique original observation. Found '+str(len(candidates))+' for '+str(box))
        self.used.add(candidates[0])
        return candidates[0]
    def install(self,cls):
        # Hook only this process and retain all original tracker state and decisions.
        def hook(name):
            fn=getattr(cls,name)
            def call(obj,*args,**kw):
                obs=obj if name=='activate' else (args[0] if args else kw['new_track'])
                j=self.identify(obs)
                result=fn(obj,*args,**kw)
                self.bound[id(obj)]=j
                return result
            return call
        for name in ['activate','update','re_activate']:
            setattr(cls,name,hook(name))

def observe(state,boxes,trace,shape,iou,counts):
    if not len(boxes):return {},{}
    arr=boxes[:,:5].astype(float)
    arr[:,:4]=np.trunc(arr[:,:4])
    trace.start(arr)
    active=state.update(arr,shape,shape)
    if not active:return {},{}
    overlap=iou(np.asarray([obj.tlbr for obj in active]),arr[:,:4],0)
    legacy={};direct={}
    for row,obj in enumerate(active):
        tid=int(obj.track_id)
        check(id(obj) in trace.bound,'Active track without observed assignment')
        idx=trace.bound[id(obj)]
        check(idx not in direct,'Two active tracks used one observation')
        direct[idx]=tid
        j=int(overlap[row].argmax())
        counts['active']+=1
        if j!=idx:counts['different_choice']+=1
        if overlap[row,j]>0:
            if j in legacy:counts['overwrites']+=1
            legacy[j]=tid
        else:counts['no_overlap']+=1
    counts['shared_box_id_difference']+=sum(legacy[j]!=direct[j] for j in legacy.keys()&direct.keys())
    return legacy,direct

def output(boxes,ids,people,high_only=False):
    rows=[]
    for j,tid in ids.items():
        x,y,r,b,score,cls=boxes[j,:6]
        if int(cls) not in people or (high_only and score<=.25):continue
        rows.append([int(tid),[float(x),float(y),float(r)-float(x),float(b)-float(y)]])
    check(len({a[0] for a in rows})==len(rows),'Repeated output ID')
    return rows
PY
cat > "$dest/audit.py" <<'PY'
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

PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -eu
d=$(cd "$(dirname "$0")" && pwd)
cd "$HOME/soccer_tracking"
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 YOLO_AUTOINSTALL=false PYTHONDONTWRITEBYTECODE=1
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running. Check with tail -n 30 $d/run.log"; exit 1; }
touch "$d/run.log"
nohup bash -c 'set -e
.venv/bin/python -u "$1/main.py"
results/tracklab_gsr_8kfyvshr/sn/.venv/bin/python -u "$1/main.py" score
' _ "$d" >> "$d/run.log" 2>&1 </dev/null &
pid=$!
echo "P1a association study | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 30 $d/run.log"
echo "After an interrupted run, resume with bash $d/resume.sh"
tail --pid="$pid" -n 4 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
