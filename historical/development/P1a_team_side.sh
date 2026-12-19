#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
test -x .venv/bin/python || { echo "Project environment missing"; exit 1; }
dest=$(mktemp -d results/team_side_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Team development on prior 5+6 validation clips, with frozen image correspondences."""
from pathlib import Path
import csv,hashlib,json,importlib.util,sys,zipfile,time
from collections import Counter,defaultdict
import cv2,numpy as np
from features import kit,SideCheck
out=Path(__file__).resolve().parent
base=Path('results/frozen_gsr_V8T97i35').resolve()
extra=Path('results/p1a_exit_qFeAm3aK/base').resolve()
archive=Path('resources/p1a_dec13/data/SN-GSR-2024/valid.zip')
methods=['history','side','kit','kit_side']
def check(b,msg):
    if not b:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,allow_nan=False));t.replace(p)
def save(p,rr):
    t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    t.replace(p)
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def pct(x,y):return round(100*x/y,2) if y else 'NA'

def simulate(z,parent,c,rec,teams):
    last=None;output=[];timing=defaultdict(list);flips=defaultdict(list)
    for i,r in enumerate(rec):
        if last!=r['epoch']:
            model=teams.Teams()
            rules={m:SideCheck() for m in ('side','kit_side')}
            last=r['epoch']
        ps=r['tracks']
        original=[p['team'] for p in ps]
        if ps:
            # Match the original loader's full resolution and BGR convention.
            buf=z.read(str(parent/'img1'/f'{i+1:06d}.jpg'))
            img=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
            check(img is not None and img.shape==(1080,1920,3),'Frame decode '+c)
        else:img=None
        t=time.perf_counter_ns()
        alt=[p['team_history'] for p in model.step(i,img,ps)]
        timing['kit'].append((time.perf_counter_ns()-t)*1e-6)
        v={'history':original,'kit':alt}
        for m,src in [('side','history'),('kit_side','kit')]:
            t=time.perf_counter_ns()
            v[m]=rules[m].step(i,ps,v[src])
            timing[m].append((time.perf_counter_ns()-t)*1e-6)
            if rules[m].at==i:flips[m].append(i)
            check(len(v[m])==len(ps) and all((a is None)==(b is None) for a,b in zip(v[m],v[src])),'Coverage changed in side-only pass')
        output.append(v)
        if (i+1)%250==0:print(c,i+1,'/750',flush=True)
    return output,timing,flips

def score(core,label,rec,clock,pred):
    data=read(label)
    ims=sorted(data['images'],key=lambda a:int(Path(a['file_name']).stem))
    check(len(ims)==len(pred)==len(rec)==len(clock)==750,'Frame count')
    gt=defaultdict(list)
    for a in data['annotations']:
        v=a.get('attributes') or {};b=a.get('bbox_image')
        if not b or a.get('supercategory')!='object' or v.get('role')=='ball':continue
        x,y=b['x'],b['y']
        gt[str(a['image_id'])].append(dict(box=[x,y,x+b['w'],y+b['h']],role=v.get('role'),team=v.get('team'),id=a.get('track_id')))
    def valid(g):return g['role'] in ('player','goalkeeper') and g['team'] in ('left','right')
    counts={k:Counter() for k in methods}
    last={k:{} for k in methods}
    for i,(im,r,s,v) in enumerate(zip(ims,rec,clock,pred)):
        check(r['frame0']==int(s['frame0'])==i and r['wall_time_unix_ns']==int(s['wall_time_unix_ns']),'Clock mismatch')
        if not all(im.get(k) for k in ('has_labeled_pitch','has_labeled_person','has_labeled_camera')):continue
        gs=gt[str(im['image_id'])]
        idx=[j for j,p in enumerate(r['tracks']) if p['xy'] is not None]
        check(len(idx)==int(s['positions']) and float(s['latency_ms'])<=2000,'Unexpected source timing')
        ps=[r['tracks'][j] for j in idx]
        pairs=[]
        if ps and gs:
            sim=core.ious(gs,ps)
            pairs=[(gs[a],idx[b]) for a,b in zip(*core.match(sim,sim>=.5)) if valid(gs[a])]
        for k,n in counts.items():
            n['refs']+=sum(valid(g) for g in gs);n['matched']+=len(pairs)
            n['assigned_predictions']+=sum(v[k][j] is not None for j in idx)
            for g,j in pairs:
                if v[k][j] is None:continue
                truth=g['team'];side=v[k][j];ok=int(truth==side)
                n['assigned']+=1;n['correct']+=ok
                if g['role']=='goalkeeper':
                    n['keeper']+=1;n['keeper_ok']+=ok
                if g['role']!='player' or int(r['tracks'][j]['cls'])!=2:continue
                n[truth[0]+side[0]]+=1
                if g['id'] is not None:
                    old=last[k].get(g['id'])
                    if old and i-old[0]==1 and old[1]==r['epoch']:
                        n['links']+=1;n['changes']+=int(side!=old[2])
                    last[k][g['id']]=(i,r['epoch'],side)
    return counts

def metrics(n):
    ll,lr,rl,rr=[n[k] for k in ('ll','lr','rl','rr')]
    total=ll+lr+rl+rr
    # For diagnosis only, measure the best of the two whole-clip mappings.
    return dict(assigned_acc=pct(n['correct'],n['assigned']),correct_all=pct(n['correct'],n['refs']),
                coverage=pct(n['assigned'],n['refs']),precision=pct(n['correct'],n['assigned_predictions']),
                outfield=pct(ll+rr,total),oracle_outfield=pct(max(ll+rr,lr+rl),total),
                keeper_acc=pct(n['keeper_ok'],n['keeper']),changes100=pct(n['changes'],n['links']))
def main():
    cv2.setNumThreads(1)
    core=module('original_core',base/'core.py')
    teams=module('alternative_teams',base/'team.py')
    teams.shirt=kit
    jobs=[]
    with zipfile.ZipFile(archive) as z:
        keys={Path(k).parent.name:k for k in z.namelist() if k.endswith('/Labels-GameState.json') and '__MACOSX/' not in k}
        for folder,name,num in [(base,'valid_clips.csv',5),(extra,'clips.csv',6)]:
            cfg=read(folder/'settings.json')
            for fn in ['core.py','team.py']:
                check(sha(folder/fn)==cfg['code'][fn]==sha(base/fn),'Source changed '+fn)
            controls=table(folder/name)
            check(len(controls)==num and sorted(x['run'] for x in controls)==sorted(cfg['clips']['valid']),'Unexpected prior clips')
            for old in controls:
                c=old['run'];label=folder/'labels'/'valid'/c/'Labels-GameState.json'
                check(sha(label)==hashlib.sha256(z.read(keys[c])).hexdigest(),'Archive label mismatch '+c)
                jobs.append((folder,c,Path(keys[c]).parent,label,old))
        check(len({j[1] for j in jobs})==11,'Duplicate clips')
        plan=dict(methods=methods,code={p.name:sha(p) for p in out.glob('*.py')},team=sha(base/'team.py'),cv=cv2.__version__,
            inputs={c:[sha(f/(c+'.jsonl')),sha(f/(c+'.csv')),sha(label)] for f,c,_,label,_ in jobs},
            protocol='11 prior validation clips only. Frozen raw tracks and boxes, pre-link team step. Primary equal-clip correct/all PG references. Neither orientation nor colour method uses labels. No tactical or live claim.')
        if (out/'plan.json').exists():check(read(out/'plan.json')==plan,'Different inputs on resume')
        dump(out/'plan.json',plan)
        results=[];pool={k:Counter() for k in methods};times=defaultdict(list)
        for j,(folder,c,parent,label,old) in enumerate(jobs,1):
            print(f'[{j}/11] {c}',flush=True)
            rec=[json.loads(line) for line in (folder/(c+'.jsonl')).read_text().splitlines()]
            path=out/(c+'_teams.json')
            if not path.is_file():
                pred,timing,flips=simulate(z,parent,c,rec,teams)
                dump(path,dict(pred=pred,timing=timing,flips=flips))
            stored=read(path)
            for k,vals in stored['timing'].items():times[k].extend(vals)
            ct=score(core,label,rec,table(folder/(c+'.csv')),stored['pred'])
            for k,field in [('refs','team_ref'),('assigned','assigned'),('correct','correct')]:
                check(ct['history'][k]==int(old[field]),c+' saved team score mismatch '+k)
            for k in methods:
                n=ct[k];pool[k].update(n)
                results.append(dict(clip=c,game=str(old['game_id']),method=k,**metrics(n),
                    flip_frames=str(stored['flips'].get(k,[])),**{q:n[q] for q in ['refs','matched','assigned','correct','ll','lr','rl','rr','changes','links']}))
            save(out/'per_clip.csv',results)
    by={(r['clip'],r['method']):r for r in results}
    summary=[]
    for k in methods:
        selected=[r for r in results if r['method']==k]
        diffs=[r['correct']-by[r['clip'],'history']['correct'] for r in selected]
        info=metrics(pool[k]);del info['oracle_outfield']
        summary.append(dict(method=k,mean_correct_all=round(float(np.mean([100*r['correct']/r['refs'] for r in selected])),3),
             wins=sum(x>0 for x in diffs),losses=sum(x<0 for x in diffs),**info))
    save(out/'combined.csv',summary)
    data=[r for r in results if r['method']=='history']
    lines=['=== P1A TEAM SIDE SUMMARY ===','11 development clips | all saved control counts reproduced | higher correct_all is better',
          'First score equal clip mean. Other percentages pooled. Precision includes unmatched team predictions.',
          (out/'combined.csv').read_text().strip(),'clip,game,history_all,side_all,kit_all,kit_side_all,history_outfield,oracle_outfield,kit_outfield,kit_oracle,side_flips,kit_side_flips']
    for r in data:
        c=r['clip']
        lines.append(','.join(map(str,[c,r['game'],*[by[c,k]['correct_all'] for k in methods],
            r['outfield'],r['oracle_outfield'],by[c,'kit']['outfield'],by[c,'kit']['oracle_outfield'],by[c,'side']['flip_frames'],by[c,'kit_side']['flip_frames']])))
    lines+=['Game | mean correct/all: history, side, kit, kit_side']
    for game in sorted({r['game'] for r in results}):
        lines.append(game+' | '+str([round(float(np.mean([r['correct_all'] for r in results if r['game']==game and r['method']==k])),2) for k in methods]))
    lines+=['Step CPU p95 ms, excluding decode: '+str({k:round(float(np.percentile(v,95)),3) for k,v in times.items()}),
            'Outfield = true and predicted outfield, assigned and image matched at IoU >= .50. Oracle chooses the better whole-clip swap using labels, diagnostic only.',
            'changes100 counts team changes per 100 adjacent assigned outfield links. No test data, revised slots or new live timing.',
            'Saved '+str(out)]
    text='\n'.join(lines)+'\n';(out/'summary.txt').write_text(text);print(text,flush=True)
if __name__=='__main__':main()
PY
cat > "$dest/features.py" <<'PY'
"""Current pixels and past/current predicted positions only. No labels, match IDs or lookahead."""
import numpy as np

def kit(im,box):
    x,y,r,b=box
    w,h=r-x,b-y
    if h<10 or w<4:return None
    def band(top,bot):
        a=im[max(0,int(y+top*h)):min(im.shape[0],int(y+bot*h)+1),
             max(0,int(x+.24*w)):min(im.shape[1],int(x+.76*w)+1)]
        if a.size<9:return None
        rgb=a.reshape(-1,3).astype(np.float32)
        B,G,R=rgb.T
        mask=~((G>R+8)&(G>B+6))
        if mask.sum()>=max(4,len(rgb)//4):rgb=rgb[mask]
        lum=rgb.mean(axis=1,keepdims=True)
        chroma=(rgb-lum)/(lum+35.)
        z=np.concatenate([.24*lum,85*chroma],axis=1)
        qs=((len(rgb)-1)*np.array([.15,.5,.85])).astype(int)
        return np.sort(z,axis=0)[qs].reshape(-1)
    shirt=band(.17,.46)
    if shirt is None:return None
    shorts=band(.48,.64)
    if shorts is None:shorts=shirt
    return np.concatenate([shirt,.65*shorts])

class SideCheck:
    """Allow one correction per epoch using sustained separation of outfield groups."""
    def __init__(self):
        self.switch=False
        self.advantage=0.
        self.count=0
        self.at=None
    def step(self,t,tracks,teams):
        if not self.switch:
            x={'left':[],'right':[]}
            for p,s in zip(tracks,teams):
                pt=p['xy']
                if s in x and int(p['cls'])==2 and pt is not None and abs(pt[0])<=54 and abs(pt[1])<=35:
                    x[s].append(pt[0])
            a,b=x['left'],x['right']
            if min(len(a),len(b))>=3 and len(a)+len(b)>=9:
                # A negative difference indicates reversed spatial ordering.
                d=float(np.median(b)-np.median(a))
                w=min(1.,min(len(a),len(b))/5.)
                self.advantage+=w*max(-1.,min(1.,d/8.))
                self.count+=1
                if self.count>=25 and self.advantage/self.count<=-.36:
                    self.switch=True
                    self.at=t
        if not self.switch:return list(teams)
        return [({'left':'right','right':'left'}.get(s) if int(p['cls'])==2 else s) for p,s in zip(tracks,teams)]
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
echo "P1a team side | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 35 $d/run.log"
echo "After interruption, resume the same folder with bash $d/resume.sh"
tail --pid="$pid" -n 3 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
