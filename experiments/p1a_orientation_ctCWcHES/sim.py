"""Known synthetic role identities are fixed before adding observation errors."""
import numpy as np
from roles import Slots
from paired import PairPlace
def generate(seed,case):
    rng=np.random.default_rng(seed)
    # Two formations with mirrored orientation, different depth, width and individual movement.
    template=np.array([[-15,-19],[-18,-6],[-18,6],[-15,19],[2,-21],[0,-6],[0,6],[2,21],[16,-6],[16,6]],float)
    roles=['LB','LCB','RCB','RB','LM','LCM','RCM','RM','LF','RF']
    n=50;idx=rng.permutation(np.arange(101,121));truth=[];paths=[]
    midfield=case in ('midfield','split')
    direction=rng.choice([-1,1]);start=0 if midfield else direction*rng.uniform(15,21)
    half=17 if case=='split' else rng.uniform(5,9)
    for team,sign in [('left',1),('right',-1)]:
        shape=template*rng.uniform([.8,.78],[1.04,1.15])+rng.normal(0,1.8,(10,2))
        shape-=shape.mean(axis=0)
        shape[:,0]-=half
        if case=='inverted_play':shape[:,0]+=2*half
        v=rng.uniform(-.065,.065,(10,2))
        tr=sign*(shape+np.arange(n)[:,None,None]*v)
        tr[:,:,0]+=start+direction*np.arange(n)[:,None]*.06
        paths.append(tr);truth.extend([(team,r) for r in roles])
    path=np.concatenate(paths,axis=1)
    # Store measured inputs separately from the hidden team and role.
    obs=path+rng.normal(0,.5,path.shape)
    for i in range(n):
        live=(abs(path[i,:,0])<52.5)&(abs(path[i,:,1])<34)
        if case=='crop':live&=(direction*(path[i,:,0]-start)>-6)
        if case=='loss':live&=rng.random(20)>.32
        order=rng.permutation(np.flatnonzero(live));fr=[]
        for j in order:
            team=truth[j][0]
            if case=='swapped' or (case=='mixups' and j in [0,4,13,18]):
                team='right' if team=='left' else 'left'
            fr.append(dict(id=int(idx[j]),xy=obs[i,j].tolist(),team_history=team,cls=2))
        yield fr,[truth[j] for j in order]
def controls(n=16,first=31400):
    results=[]
    for case in ['split','midfield','upfield','crop','loss','swapped','mixups','inverted_play']:
        hits=np.zeros(2,int);cov=np.zeros(2,int);total=0;wins=losses=0
        for seed in range(first,first+n):
            methods=Slots(),PairPlace();counts=[0,0]
            for i,(fr,key) in enumerate(generate(seed,case)):
                total+=len(fr)
                for j,m in enumerate(methods):
                    out=m.step(i,fr)
                    cov[j]+=sum(p['stable'] is not None for p in out)
                    counts[j]+=sum((p['team_history'],p['stable'])==y for p,y in zip(out,key))
            hits+=counts;wins+=int(counts[1]>counts[0]);losses+=int(counts[1]<counts[0])
        results.append(dict(scene=case,trials=n,visible=total,base_pct=round(100*int(hits[0])/total,2),
            pair_pct=round(100*int(hits[1])/total,2),wins=wins,losses=losses,base_assigned=int(cov[0]),pair_assigned=int(cov[1])))
    return results
if __name__=='__main__':
    for item in controls():print(item)
