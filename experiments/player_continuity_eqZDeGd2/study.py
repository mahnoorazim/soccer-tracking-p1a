"""Five training clips. Detect once upstream, change only the output identities here."""
from pathlib import Path
import json, sys, time, zipfile, csv, re, hashlib, importlib.util, importlib.metadata
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
import trackeval
from trackeval.datasets._base_dataset import _BaseDataset
from continuity import Continuity

out=Path(__file__).resolve().parent
source=Path('results/p1a_assoc_MbNXtirF').resolve()
frozen=Path('results/frozen_mot_8dezkhqe').resolve()
clips=['SNMOT-'+n for n in ('071','112','076','105','067')]
variants={'local12':dict(window=12,pan=False),'shift12':dict(window=12),'shift25':dict(window=25),
          'soft12':dict(window=12,soft=True),'soft25':dict(window=25,soft=True)}
modes=['original','direct',*variants]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(test,msg):
    if not test:raise RuntimeError(msg)
def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def recover(frame,boxes):
    # Original cache: [x1,y1,x2,y2,score,class] in float32. This checkpoint
    # was observed on the VM as 0 ball, 1 keeper, 2 outfield, 3 referee.
    index={}
    for x,y,r,b,s,k in np.array(boxes,dtype=np.float32).reshape(-1,6).tolist():
        if s>.25 and k in (1,2,3):index.setdefault((x,y,r-x,b-y),set()).add(int(k))
    result=[]
    for tid,bb in frame:
        classes=index.get(tuple(bb),set())
        require(len(classes)==1,'Cannot recover a unique predicted class '+str(bb))
        result.append(next(iter(classes)))
    return result

def exclude_ref(stream,classes):
    return [[pair for pair,k in zip(row,cls) if k in (1,2)] for row,cls in zip(stream,classes)]
def endpoints(gt,pred):
    # Fixed framewise matching independent of both prior IDs and predicted IDs.
    refs=[];matched=[]
    for a,b in zip(gt,pred):
        refs.append(set(k for k,_ in a))
        hit={}
        if a and b:
            v=_BaseDataset._calculate_box_ious(np.asarray([bb for _,bb in a],float),
                                             np.asarray([bb for _,bb in b],float),box_format='xywh')
            ii,jj=linear_sum_assignment(-np.where(v>=.5,v+min(v.shape)+1,0.))
            hit={a[i][0]:int(j) for i,j in zip(ii,jj) if v[i,j]>=.5}
        matched.append(hit)
    return refs,matched
def lagstats(match,pred):
    refs,hit=match
    counts=Counter()
    for lag in (25,125,250):
        for t in range(lag,len(hit)):
            u=t-lag
            counts[lag,'visible']+=len(refs[u]&refs[t])
            for g in hit[u].keys()&hit[t].keys():
                counts[lag,'matched']+=1
                counts[lag,'same']+=int(pred[u][hit[u][g]][0]==pred[t][hit[t][g]][0])
    return counts

def main():
    require(importlib.metadata.version('sn-trackeval')=='0.4.0','Use the previous scoring environment')
    plan=read(source/'plan.json')
    require(plan['clips']==clips and plan['source']==sha(frozen/'settings.json'),'Unexpected source runs')
    require(sha(frozen/'run.py')==read(frozen/'settings.json')['code']['run.py'],'Unexpected evaluation code')
    require(sha(source/'main.py')==plan['code']['main.py'],'Previous association code changed')
    archive=Path(plan['archive'])
    require(archive.is_file(),'Training archive unavailable')
    sys.path.insert(0,str(source))
    base=load('previous_association',source/'main.py')
    m=load('previous_tracking',frozen/'run.py')
    old={(r['clip'],r['mode']):r for r in csv.DictReader((source/'per_clip.csv').open())}
    opts={'THRESHOLD':.5,'PRINT_CONFIG':False}
    mets=[trackeval.metrics.HOTA(),trackeval.metrics.Identity(dict(opts)),trackeval.metrics.CLEAR(dict(opts))]
    allres={};per=[];lags={k:Counter() for k in modes};times={k:[] for k in modes}
    meta=dict(input_dir=str(source),methods=variants,clips=clips,scorer=sha(frozen/'run.py'),
              sources={p.name:sha(p) for p in out.glob('*.py')},inputs={},
              classes={'1':'goalkeeper','2':'player','3':'referee'},split='train')
    with zipfile.ZipFile(archive) as z:
        for d in base.sequences(m,z):
            c=d['clip'];print('Processing',c,flush=True)
            p=source/(c+'_variants.json');q=source/(c+'_det.json')
            meta['inputs'][c]=[sha(p),sha(q)]
            data=read(p)['streams'];det=read(q)['frames']
            streams={k:data[k] for k in ('original','direct')}
            cls={}
            for k in streams:
                require(len(det)==len(streams[k])==750,'Incomplete cache')
                cls[k]=[recover(a,b) for a,b in zip(streams[k],det)]
            # No ground truth during online ID assignment.
            for method,kw in variants.items():
                alg=Continuity(**kw)
                generated=[]
                for frame,cats in zip(streams['direct'],cls['direct']):
                    start=time.perf_counter_ns()
                    row=alg.step(frame,cats)
                    times[method].append((time.perf_counter_ns()-start)/1e6)
                    require([b for a,b in row]==[b for a,b in frame],'Changed observations')
                    generated.append(row)
                streams[method]=generated
                cls[method]=cls['direct']
            ids={k:[[i for i,b in f] for f in streams[k]] for k in variants}
            (out/(c+'_ids.json')).write_text(json.dumps(ids))
            gt=m.labels(z,d)
            info=z.read(d['prefix']+'gameinfo.ini').decode('utf-8-sig')
            role={int(k):v.strip().lower() for k,v in re.findall(r'(?im)^\s*trackletID_(\d+)[ \t]*=[ \t]*([^;\r\n]+)',info)}
            pg=[[(g,b) for g,b in a if role[g].startswith(('player','goalkeeper'))] for a in gt]
            packed={'all':m.pack(gt),'PG':m.pack(pg)}
            for k in modes:
                sub=exclude_ref(streams[k],cls[k])
                if k in ('original','direct'):fixed=endpoints(pg,sub)
                lags[k].update(lagstats(fixed,sub))
                for scope,pred in [('PG',sub),('all',streams[k])]:
                    val=m.evaluate(packed[scope],pred,mets)
                    allres[scope,k,c]=val
                    sc=m.scores(val)
                    if scope=='all' and k in ('original','direct'):
                        for key in ('HOTA','IDF1','switches','TP','FN','FP'):
                            require(abs(float(old[c,k][key])-sc[key])<.00011,'Control mismatch '+c+' '+k+' '+key)
                    per.append(dict(clip=c,scope=scope,method=k,**sc))
            print(c,'both prior controls reproduced',flush=True)
    write(out/'per_clip.csv',per)
    (out/'plan.json').write_text(json.dumps(meta,indent=2))
    def combined(scope,k):
        return m.scores([metric.combine_sequences({c:allres[scope,k,c][i] for c in clips}) for i,metric in enumerate(mets)])
    def pct(a,b):return round(100*a/b,2) if b else 'NA'
    byclip={k:[row['IDF1'] for row in per if row['scope']=='PG' and row['method']==k] for k in modes}
    summary=[];lagout=[]
    for k in modes:
        a=combined('all',k);p=combined('PG',k)
        extra={}
        for step in (25,125,250):
            n,h,s=(lags[k][step,j] for j in ['visible','matched','same'])
            if k in variants:
                require(h==lags['direct'][step,'matched'],'Endpoint selection changed')
            extra['same_'+str(step//25)+'s']=pct(s,h)
            lagout.append(dict(method=k,seconds=step//25,reference_pairs=n,matched_both=h,same=s,conditional_pct=pct(s,h),all_pairs_pct=pct(s,n)))
        summary.append(dict(mode=k,PG_IDF1=p['IDF1'],PG_HOTA=p['HOTA'],PG_AssA=p['AssA'],PG_switches=p['switches'],
                   PG_recall=p['recall'],PG_precision=p['precision'],**extra,all_IDF1=a['IDF1'],all_HOTA=a['HOTA'],all_switches=a['switches'],
                   PG_mean_IDF1=round(float(np.mean(byclip[k])),3),
                   extra_cpu_p95_ms=round(float(np.percentile(times[k],95)),3) if times[k] else 'NA'))
    write(out/'combined.csv',summary);write(out/'lag.csv',lagout)
    lines=['=== P1A PLAYER CONTINUITY SUMMARY ===',f'{len(clips)} training clips | {2*len(clips)} control checks passed | frozen tests unchanged',
           'PG excludes referees independently on prediction and reference sides. All includes referees.',
           'Direct and five alternatives share identical boxes. PG and all scores combined except mean.',
           (out/'combined.csv').read_text().strip(),'PG IDF1 | '+' | '.join(modes)]
    for j,c in enumerate(clips):lines.append(c+' | '+' | '.join(str(byclip[k][j]) for k in modes))
    lines.append('Matched PG endpoint pairs / visible pairs at 1, 5, 10 s')
    for k in ['original','direct']:
        lines.append(k+' | '+' | '.join(str(lags[k][dt,'matched'])+'/'+str(lags[k][dt,'visible']) for dt in (25,125,250)))
    lines+=['Same ID % conditional on matched endpoints at IoU >= .50. Intervening losses possible.',
            'CPU step only, no live or pitch claim. Saved '+str(out)]
    text='\n'.join(lines)+'\n';(out/'summary.txt').write_text(text);print(text,flush=True)
if __name__=='__main__':main()
