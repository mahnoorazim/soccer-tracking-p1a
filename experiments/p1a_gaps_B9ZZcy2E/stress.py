"""Independent truth-first engineering controls. No video, train/test labels or inference timing."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from crossing import Crossing,Confirmed
from continuity import Continuity
from link import Link
N=90
def truth(seed):
    """Generate trajectories before any measurement noise or tracker IDs exist."""
    rng=np.random.default_rng(seed)
    t=(np.arange(N)-45)/25.
    dx=rng.uniform(2,5,2)
    sep=rng.uniform(.2,2.3)
    scene=np.zeros((N,10,2))
    scene[:,0,0]=dx[0]*t;scene[:,1,0]=-dx[1]*t
    scene[:,0,1]=sep/2;scene[:,1,1]=-sep/2
    for i in range(2,10):
        scene[:,i,:]=[(i%4)*8-14,(-1)**i*(8+i)]+t[:,None]*rng.uniform(-1.5,1.5,2)
    scene.setflags(write=False)
    return scene
def sensor(scene,seed,noise,inject):
    """Return the noisy stream and a score key never passed to the ID algorithms."""
    rng=np.random.default_rng(150000+seed)
    n,m=scene.shape[:2]
    ids=rng.permutation(np.arange(101,101+m))
    pitch=scene+rng.normal(0,noise,scene.shape)+rng.normal(0,.06,(n,1,2))
    screen=scene*[22,18]+[950,515]+rng.normal(0,1.2,scene.shape)
    screen[:,:,0]+=np.arange(n)[:,None]*1.8
    swap_at=int(rng.integers(43,48))
    stream=[];key=[]
    for t in range(n):
        if (t==swap_at and inject) or (t==swap_at+1 and inject==2):ids[[0,1]]=ids[[1,0]]
        order=rng.permutation(m); tracks=[]
        for k in order:
            x,y=screen[t,k]
            tracks.append(dict(id=int(ids[k]),xy=pitch[t,k].tolist(),cls=2,box=[x-12,y-48,x+12,y]))
        stream.append(tracks);key.append(order.tolist())
    return stream,key,swap_at

class Pair:
    def __init__(self):
        self.shift=Continuity(window=25,pan=True,soft=False)
        self.link=Link(12,False);self.repair=Crossing();self.epoch=None
    def step(self,t,e,tracks):
        if e!=self.epoch:self.shift.reset();self.epoch=e
        img=[]
        for p in tracks:
            x,y,r,b=p['box'];img.append([p['id'],[x,y,r-x,b-y]])
        ids=self.shift.step(img,[p['cls'] for p in tracks])
        combo=self.link.step(t,e,[dict(p,id=k,team=p.get('team')) for p,(k,_) in zip(tracks,ids)])
        corrected=self.repair.step(t,e,combo)
        return combo,corrected

def evaluate(pred,key):
    arr=np.array(pred,int)
    # An observation's true source is known from generation, including at crossings.
    by=np.take_along_axis(arr,np.argsort(np.asarray(key),axis=1),axis=1)
    switches=int((by[1:]!=by[:-1]).sum())
    _,ix=np.unique(by,return_inverse=True)
    ix=ix.reshape(by.shape)
    counts=np.zeros((by.shape[1],int(ix.max())+1),int)
    np.add.at(counts,(np.tile(np.arange(by.shape[1]),by.shape[0]),ix.ravel()),1)
    return switches,int(counts[linear_sum_assignment(-counts)].sum()),int(by.size)

def run(out,count=64,start=9001):
    summary=[];details=[]
    for sigma in (.10,.35):
        for inject in (0,1,2):
            control=[];cand=[];safe=[];confirmed=0;actions=0;full=0;affected=0;worse=0;better=0
            for seed in range(start,start+count):
                scene=truth(seed)
                stream,key,event=sensor(scene,seed,sigma,inject)
                alg=Pair();base=[];alt=[];extra=[];guard=Confirmed()
                for i,frame in enumerate(stream):
                    a,b=alg.step(i,0,frame)
                    assert len(a)==len(b)==len(frame)
                    assert all(x['xy']==y['xy']==z['xy'] for x,y,z in zip(a,b,frame))
                    base.append([p['id'] for p in a]);alt.append([p['id'] for p in b])
                    extra.append([p['id'] for p in guard.step(i,0,a)])
                sc=evaluate(base,key);ns=evaluate(alt,key);gs=evaluate(extra,key)
                safe.append(gs);confirmed+=len(guard.events)
                assert sc[0]==2*inject
                actions+=len(alg.repair.events);affected+=bool(alg.repair.events)
                full+=int(ns[0]==0);worse+=int(ns[1]<sc[1]);better+=int(ns[1]>sc[1])
                control.append(sc);cand.append(ns)
                details.append(dict(noise_m=sigma,inject=int(inject),seed=seed,exchange_frame=event if inject else '',
                      scene_sha256=hashlib.sha256(scene.tobytes()).hexdigest(),original_switches=sc[0],
                      repaired_switches=ns[0],original_id_matches=sc[1],repaired_id_matches=ns[1],
                      confirmed_changes=gs[0],confirmed_id_matches=gs[1],confirmed_events=str(guard.events),observations=sc[2],proposals=str(alg.repair.events)))
            def totals(vals):
                s,tp,n=np.sum(vals,axis=0)
                return int(s),round(float(100*tp/n),3)
            a,b=totals(control);c,d=totals(cand);e,f=totals(safe)
            row=dict(noise_m=sigma,exchange=int(inject),scenes=count,acted_scenes=affected,events=actions,
                 base_changes=a,repair_changes=c,base_identity_pct=b,repair_identity_pct=d,better=better,worse=worse,no_changes=full,confirmed=confirmed,confirmed_changes=e,confirmed_identity_pct=f,confirmed_better=sum(x[1]>y[1] for x,y in zip(safe,control)),confirmed_worse=sum(x[1]<y[1] for x,y in zip(safe,control)))
            print(row,flush=True);summary.append(row)
    for name,rows in [('synthetic_summary',summary),('synthetic_trials',details)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    # Fixed follow-up by default. A second run with --dev reproduces the pilot scenes.
    d=Path(__file__).resolve().parent
    if '--dev' in sys.argv:
        d=d/'dev';d.mkdir(exist_ok=True);run(d,start=4310)
    else:run(d)
