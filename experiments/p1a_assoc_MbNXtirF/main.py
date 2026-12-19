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
