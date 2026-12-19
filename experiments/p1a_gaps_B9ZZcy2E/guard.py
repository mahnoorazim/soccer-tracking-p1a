"""A causal filter only for re-used Combo IDs with a new underlying image ID.
No rewriting of past frames. Promotes a split only on the third consecutive conflict.
"""
from collections import deque,Counter

class TeamGuard:
    def __init__(self):
        self.epoch=None
        self.events=[]
        self.n=Counter()
    def step(self,t,epoch,base,raw):
        if self.epoch!=epoch:
            self.epoch=epoch;self.last={};self.pending={};self.alias={};self.fresh=0
        if len(base)!=len(raw):raise ValueError('Image ID mismatch')
        out=[]
        for p,r in zip(base,raw):
            k=p['id'];team=p.get('team')
            if k<=0:raise ValueError('Expected positive input ID')
            known=team in ('left','right') and p['cls']==2
            prior=self.last.get(k)
            if prior is None or prior[1]!=r or prior[0]!=t-1:
                self.pending.pop(k,None)
                if prior is not None and prior[1]!=r and 2<=t-prior[0]<=25:
                    self.n['new_raw_after_gap']+=1
                    if prior[3]>=5 and known:
                        self.n['stable_and_known']+=1
                        if prior[2]!=team:
                            self.n['opposite_at_return']+=1
                            self.pending[k]=(prior[0],prior[1],team)
                run=int(known)
            elif known and prior[2]==team:
                run=prior[3]+1
            else:
                self.pending.pop(k,None)
                run=int(known)
            if k in self.pending and run==3:
                start,old,opp=self.pending.pop(k)
                if opp!=team:raise ValueError('Team changed')
                self.fresh-=1
                self.alias[k]=self.fresh
                self.events.append((t,epoch,k,old,r,t-2-start-1))
            self.last[k]=(t,r,team,run)
            out.append(dict(p,id=self.alias.get(k,k)))
        if len(set(p['id'] for p in out))!=len(base):raise ValueError('Duplicate output ID')
        return out
