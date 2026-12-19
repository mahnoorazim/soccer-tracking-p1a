"""Fixed role follow-up. Count emitting seconds, never treat slots as reference roles."""
import csv,hashlib,json,shutil
from pathlib import Path
from collections import Counter
import numpy as np
out=Path(__file__).resolve().parent
prev=Path('results/live_continuity_rdd83wmw')
frozen=Path('results/frozen_gsr_V8T97i35')
pilot=Path('results/p1a_orientation_ctCWcHES')
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**21),b''):h.update(b)
    return h.hexdigest()
def put(p,s):
    q=p.with_suffix('.tmp');q.write_text(s);q.replace(p)
def plan(p,info):
    if p.exists():check(read(p)==info,'Changed plan or source: '+p.name)
    else:put(p,json.dumps(info,indent=2))
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
def table(p,rows):
    with p.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def pct(x,n):return round(100*int(x)/int(n),3) if n else 'NA'
def study(folder,name,n,live=False):
    from roles import Slots
    from paired import PairPlace
    rows=load(folder/(name+'.csv'))
    check(len(rows)==n,'Incomplete times '+name)
    stats=Counter();matrix=[];last={};epoch=None
    old=Slots();pair=PairPlace()
    with (folder/(name+'.jsonl')).open() as f:
        for i,line in enumerate(f):
            check(i<n,'Extra record')
            s=rows[i];r=json.loads(line)
            check(i==r['frame0']==int(s['frame0']) and int(s['wall_time_unix_ns'])==r['wall_time_unix_ns'],'Clock mismatch '+name)
            end=float(s['output_s']);lag=float(s['latency_ms'])
            check(lag>=0 and abs(1000*(end-i/25)-lag)<.02,'Timing mismatch')
            check(r['anchor_frame0'] is None or r['anchor_frame0']<=i,'Future map')
            if r['epoch']!=epoch or r['reset']:
                epoch=r['epoch'];old=Slots();pair=PairPlace();last={}
            source=r['tracks']
            obs=[dict(id=p['id'],team_history=p['team'],xy=p['xy'],cls=p['cls']) for p in source]
            check(len({p['id'] for p in obs})==len(obs)==int(s['boxes']),'Track count mismatch')
            a=old.step(i,obs);b=pair.step(i,obs)
            check([p['stable'] for p in a]==[p['role_slot'] for p in source],'Baseline mismatch '+name+' '+str(i))
            if live:check([p['stable'] for p in b]==[p['pair_slot'] for p in source],'Pair output mismatch')
            pg=sum(p['cls'] in (1,2) and p['xy'] is not None for p in obs)
            nums=[]
            for k,v in zip(['base','pair'],[a,b]):
                z=[(p['team_history'],p['stable']) for p in v if p['stable'] is not None]
                check(len(z)==len(set(z)) and len(z)<=pg,'Duplicated or invalid slot')
                nums.append(len(z))
                stats[k+'_out']+=sum(p['cls']==2 and p['stable'] is not None for p in v)
            check(nums[0]==int(s['complete']),'Slot count mismatch')
            now={}
            for p,q in zip(a,b):
                if p['cls']!=2 or p['stable'] is None or q['stable'] is None:continue
                key=p['id'],p['team_history']
                now[key]=p['stable'],q['stable']
                if key in last:
                    stats['links']+=1
                    stats['a']+=last[key][0]!=p['stable'];stats['b']+=last[key][1]!=q['stable']
            last=now
            matrix.append([end,lag,pg,*nums,len(source),int(s['positions']),int(s['logo']),int(s['state']=='suspected_replay')])
    check(len(matrix)==n,'Incomplete records '+name)
    m=np.asarray(matrix)
    check((np.diff(m[:,0])>=0).all(),'Clock order')
    return m,stats
def bins(m,deadline):
    secs=len(m)//25
    valid=(m[:,1]<=deadline)&(m[:,0]<secs)
    def good(x):
        idx=m[valid&x,0].astype(int)
        return np.bincount(idx,minlength=secs)>=10
    ans={'any_position':int(good(m[:,6]>0).sum()),'seconds':secs,'late':int(sum(m[:,1]>deadline))}
    for k in [1,10]:
        pg,a,b=[good(m[:,j]>=k) for j in (2,3,4)]
        for name,v in [('pg',pg),('base',a),('pair',b),('gain',b&~a),('loss',a&~b)]:
            ans[name+str(k)]=int(v.sum())
    return ans
def validate():
    cfg=read(prev/'plan.json');pilot_cfg=read(pilot/'settings.json')
    jobs=[(c,str(g)) for c,g,*_ in cfg['jobs']]
    check(len(jobs)==len(set(c for c,g in jobs))==44 and Counter(g for c,g in jobs)=={'2':13,'3':16,'5':15},'Validation cohort changed')
    check(not set(c for c,g in jobs).intersection(pilot_cfg['clips']),'Clip overlap')
    check(sha(out/'paired.py')==pilot_cfg['code']['paired.py']==sha(pilot/'paired.py'),'Pair rule changed')
    check(sha(out/'roles.py')==pilot_cfg['code']['roles.py']==cfg['code']['roles.py'],'Different base rule')
    plan(out/'validation.json',dict(paired=sha(out/'paired.py'),role=sha(out/'roles.py'),study=sha(out/'analyse.py'),
        origin=sha(prev/'plan.json'),gpu=cfg['gpu'],files={p.name:sha(p) for c,g in jobs for p in [prev/(c+'.csv'),prev/(c+'.jsonl')]},
        primary='Change in seconds with at least 10 emissions of at least 10 PG slots by 2s, saved times. Descriptive only. Also report losses, single-slot seconds and common-link changes.'))
    res=[];curve=[]
    for j,(c,g) in enumerate(jobs,1):
        if j==1 or j%5==0 or j==44:print('Role check',j,'/ 44',c,flush=True)
        m,cnt=study(prev,c,750)
        for ms in [40,60,80,100,150,250,2000]:
            r=dict(clip=c,game=g,ms=ms,**bins(m,ms))
            curve.append(r)
        res.append(dict(**r,**{k:cnt[k] for k in ['links','a','b','base_out','pair_out']}))
    table(out/'roles_clips.csv',res);table(out/'roles_deadlines.csv',curve)
    def total(k):return sum(x[k] for x in res)
    check((total('any_position'),total('base1'),total('late'))==(1299,1298,0),'Original availability does not match live continuity')
    lines=['=== P1A ROLE REPLICATION ===','44 other validation clips, same 3 games | 33000 baseline frames checked | saved 25 Hz times, 2s | '+str(cfg['gpu']),
        'game,seconds,base1,pair1,pg10,base10,pair10,gained10,lost10,clip_wins,ties,losses']
    for game in ['2','3','5','all']:
        sub=[r for r in res if game=='all' or r['game']==game]
        delta=[r['pair10']-r['base10'] for r in sub]
        vals=[sum(x[k] for x in sub) for k in ('seconds','base1','pair1','pg10','base10','pair10','gain10','loss10')]
        lines.append(','.join(map(str,[game,*vals,sum(x>0 for x in delta),delta.count(0),sum(x<0 for x in delta)])))
    lines+=['Common links '+str(total('links'))+' | changes per 100 base/pair '+str([pct(total(k),total('links')) for k in ['a','b']]),
            'Outfield assignment counts base/pair '+str([total('base_out'),total('pair_out')]),
            '1 and 10 indicate slots per emission, need >=10 emissions per second. PG10 counts positioned players/keepers. Offline availability only.']
    txt='\n'.join(lines)+'\n';put(out/'replication.txt',txt);print(txt,flush=True)
