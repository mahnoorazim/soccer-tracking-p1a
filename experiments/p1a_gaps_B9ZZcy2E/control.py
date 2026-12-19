"""Truth-first return and replacement controls with identical random draws across conditions."""
from stress import Pair
from frag import Gap
import numpy as np
from collections import Counter

def simulate(seed,gap,case):
    # Reference identities exist before either measurement stream. Team and raw tracker IDs are observed.
    rng=np.random.default_rng(seed)
    start=14;ret=start+gap
    t=np.arange(ret+5)
    vel=rng.uniform(1,5)
    xy=np.zeros((len(t),7,2),float)
    xy[:,0,0]=(t-start)*vel/25.
    xy[:,0,1]=0.4*np.sin(t/25)
    for k in range(1,7):
        xy[:,k]=[(-1)**k*14,(k-3)*5]+t[:,None]*rng.uniform(-.04,.04,2)
    # The old player leaves. A new one approaches out of view in the replacement conditions.
    true_id=np.zeros(len(t),int)
    if case!='return':
        true_id[ret:]=7
        if case=='offset':xy[ret:,0,1]+=1.5
    team_changed=(case=='opponent')
    screen=xy*[19,15]+[960,545]+rng.normal(0,2,xy.shape)
    screen[:,:,0]+=t[:,None]*1.7
    pitch=xy+rng.normal(0,.18,xy.shape)+rng.normal(0,.06,(len(t),1,2))
    pair=Pair();gaprule=Gap()
    history=[]
    for i in t:
        if start<=i<ret:
            # Simulate a single missing player while keeping the camera and the others in motion.
            order=rng.permutation(np.arange(1,7))
        else:order=rng.permutation(7)
        frame=[]
        for k in order:
            x,y=screen[i,k]
            frame.append(dict(id=int(k+10 if k or i<ret else 100),cls=2,team='right' if k>3 or (k==0 and i>=ret and team_changed) else 'left',box=[x-16,y-70,x+16,y],xy=pitch[i,k].tolist()))
        base,_=pair.step(int(i),0,frame)
        alt=gaprule.step(int(i),0,base)
        if i==start-1 or i==ret:
            j=list(order).index(0)
            history.append((true_id[i],base[j]['id'],alt[j]['id']))
    return tuple(int(a==b) for a,b in zip(*history))

def run(reps=32):
    rows=[]
    for gap in (4,16,30,45,55):
        counts=Counter()
        for seed in range(50181,50181+reps):
            for case in ('return','opponent','offset'):
                same,b,a=simulate(seed,gap,case)
                assert same==int(case=='return')
                counts[(case,0)]+=b;counts[(case,1)]+=a
        rows.append(dict(missing=gap,trials=reps,**{case+'_'+m:counts[case,j] for case in ('return','opponent','offset') for j,m in enumerate(['combo','gap'])}))
        print(rows[-1],flush=True)
    return rows
if __name__=='__main__':run()
