"""Synthetic role check. Latent lineup and role identities are set before noisy measurements.
Use this only as a controlled engineering test, never as match accuracy.
"""
from adapt import Shift
from roles import Slots
import numpy as np
def scene(seed,case):
    rng=np.random.default_rng(seed)
    # Deliberately not the model's template. Anonymous defender, midfielder and forward slots.
    initial=np.array([[-15,-19],[-18,-6],[-18,6],[-15,19],[2,-21],[0,-6],[0,6],[2,21],[16,-6],[16,6]],float)
    n=30
    ids=rng.permutation(np.arange(1,11))
    shift={'home':-14,'high':13,'cropped':-14,'mixed':5,'high_crop':13,'narrow':10,'wrong_team':13}[case]
    c=np.array([shift,rng.uniform(-5,5)])
    latent=initial*[rng.uniform(.85,1.12),rng.uniform(.8,1.12)]+rng.normal(0,1.7,(10,2))+c
    if case=='mixed':latent[:,0]+=rng.normal(0,5,10)
    if case=='narrow':latent=(latent-c)*[.65,.5]+c
    v=rng.uniform(-.09,.09,(10,2))
    order=np.arange(10)
    labels=['LB','LCB','RCB','RB','LM','LCM','RCM','RM','LF','RF']
    for t in range(n):
        truths=latent+t*v
        observed=truths+rng.normal(0,.45,(10,2))
        available=np.ones(10,bool)
        if case=='cropped':available=truths[:,0]>=np.partition(truths[:,0],4)[4]
        if case=='high_crop':available=truths[:,0]<=np.partition(truths[:,0],5)[5]
        if case=='mixed':available=rng.random(10)>.16
        inds=rng.permutation(order[available])
        players=[dict(id=int(ids[k]),cls=2,xy=observed[k].tolist(),team_history='left') for k in inds]
        if case=='wrong_team':
            for p,k in zip(players,inds):
                if k in (3,4):p['team_history']='right'
        yield players,[labels[k] if p['team_history']=='left' else 'incorrect_team' for k,p in zip(inds,players)]
def simulate(n=24,start=21500):
    rows=[]
    for case in ['home','high','cropped','mixed','high_crop','narrow','wrong_team']:
        total=0;assigned=np.zeros(2,int);correct=np.zeros(2,int);events=0
        for seed in range(start,start+n):
            policies=[Slots(),Shift()]
            for i,(ps,y) in enumerate(scene(seed,case)):
                total+=len(ps)
                for j,policy in enumerate(policies):
                    z=policy.step(i,ps)
                    assigned[j]+=sum(p['stable'] is not None for p in z)
                    correct[j]+=sum(p['stable']==ref for p,ref in zip(z,y))
            events+=len(policies[1].events)
        rows.append(dict(scene=case,trials=n,visible=total,baseline_assigned=int(assigned[0]),shift_assigned=int(assigned[1]),
                base_correct_all=round(100*int(correct[0])/total,2),shift_correct_all=round(100*int(correct[1])/total,2),shifts=events))
    return rows
if __name__=='__main__':
    for row in simulate():print(row)
