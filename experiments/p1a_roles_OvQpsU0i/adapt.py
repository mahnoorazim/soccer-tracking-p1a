"""Translate an existing formation only after sustained spatial evidence. Causal."""
import numpy as np
from roles import Slots,SHAPE,GATE,assign,usable

class Shift:
    def __init__(self):
        self.base=Slots()
        self.events=[]
        self.pending={}
        self.last={}
    def step(self,i,tracks):
        for side,sign in [('left',1),('right',-1)]:
            players=[p for p in tracks if p['cls']==2 and p['team_history']==side and usable(p)]
            ok=6<=len(players)<=10 and i-self.last.get(side,-100)>25
            if ok:
                x=sign*np.array([p['xy'] for p in players],float)
                ok=np.ptp(x[:,0])>=13 and np.ptp(x[:,1])>=18
            if not ok:
                self.pending.pop(side,None);continue
            # A team can be partially out of view. Retain the current centre
            # unless the proposed translation explains at least two more players.
            c=self.base.center[side]
            def score(centre):
                d=np.linalg.norm(x[:,None]-(SHAPE+centre)[None],axis=2)
                pairs=assign(d,0)
                cost=sum(d[j,k] for j,k in pairs)+GATE*(len(x)-len(pairs))
                return pairs,cost
            cur,loss=score(c)
            if len(cur)>len(x)-2:
                self.pending.pop(side,None);continue
            prop=np.clip(x.mean(axis=0)-SHAPE.mean(axis=0),[-30,-13],[30,13])
            for _ in range(2):
                pairs,_=score(prop)
                if len(pairs)<5:break
                prop=np.clip(np.median([x[j]-SHAPE[k] for j,k in pairs],axis=0),[-30,-13],[30,13])
            pairs,loss2=score(prop)
            if len(pairs)<max(5,len(cur)+2) or loss-loss2<2*len(x) or np.linalg.norm(prop-c)>32:
                self.pending.pop(side,None);continue
            q=self.pending.setdefault(side,[])
            if q and np.linalg.norm(prop-np.median(q,axis=0))>4:q.clear()
            q.append(prop)
            if len(q)<5:continue
            proposal=np.median(q,axis=0)
            final,loss3=score(proposal)
            if len(final)>=max(5,len(cur)+2) and loss-loss3>=2*len(x):
                self.events.append((i,side,len(cur),len(final),round(float(np.linalg.norm(proposal-c)),3)))
                self.base.center[side]=proposal
                self.last[side]=i
            q.clear()
        return self.base.step(i,tracks)
