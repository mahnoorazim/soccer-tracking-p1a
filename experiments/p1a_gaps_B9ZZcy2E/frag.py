"""A provisional causal re-linking rule. It never creates or moves observations."""
from collections import Counter,deque
import math
import numpy as np

class Gap:
    def __init__(self):
        self.epoch=None
        self.n=Counter()
        self.actions=[]
        self.conflicts=[]
    def step(self,i,epoch,rows):
        if self.epoch!=epoch:
            self.epoch=epoch
            self.history={}
            self.seen=set()
            self.alias={}
            self.used=set()
        live={x['id'] for x in rows}
        if len(live)!=len(rows):raise ValueError('duplicate input')
        # The original ID always has priority if it returns, even after a long gap.
        for a,b in list(self.alias.items()):
            if b in live:
                self.conflicts.append((i,epoch,a,b,a in live))
                del self.alias[a]
        self.history={a:h for a,h in self.history.items() if i-h[-1][0]<=50}
        new=[p for p in rows if p['cls']==2 and p['id'] not in self.seen]
        self.n['starts']+=len(new)
        edges=[]
        if new:
            for old,h in self.history.items():
                if old in live or old in self.used or len(h)<6:continue
                step=i-h[-1][0]
                if not 2<=step<=50:continue
                xy=np.array([v[1] for v in h])
                if not np.isfinite(xy).all():continue
                p0=xy[:3].mean(axis=0);p1=xy[-3:].mean(axis=0)
                v=(p1-p0)/(len(h)-3)
                if np.linalg.norm(v)*25>8.5:continue
                target=p1+v*(step+1)
                last_team=h[-1][2]
                for p in new:
                    pos=np.asarray(p['xy'],float)
                    if not np.isfinite(pos).all():continue
                    d=float(np.linalg.norm(pos-target))
                    # Include alternatives beyond the gate for the uniqueness check.
                    if d>1.8+1.5*step/25:continue
                    self.n['near_pairs']+=1
                    team=p.get('team')
                    if last_team is None or team is None or team!=last_team:
                        self.n['team_reject']+=1;continue
                    edges.append((d,old,p['id'],step))
        for d,old,raw,step in edges:
            if d>.8+1.5*step/25:continue
            if any((b==old or a==raw) and (b,a)!=(old,raw) and cost<d+1.0 for cost,b,a,_ in edges):
                self.n['ambiguous']+=1;continue
            if old in self.used or raw in self.used:raise ValueError('non-unique join')
            self.used.update((old,raw))
            self.alias[raw]=old
            self.actions.append((i,epoch,old,raw,step-1,round(d,4)))
        out=[]
        for p in rows:
            r=p['id']
            if p['cls']==2:
                h=self.history.setdefault(r,deque(maxlen=10))
                if h and h[-1][0]!=i-1:h.clear()
                h.append((i,p['xy'],p.get('team')))
            else:self.history.pop(r,None)
            out.append(dict(p,id=self.alias.get(r,r)))
        self.seen.update(live)
        if len({p['id'] for p in out})!=len(rows):raise ValueError('duplicate gap ID')
        return out
