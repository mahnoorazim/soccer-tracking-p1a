"""Causal team placement. No future frames, team relabelling, or gate changes."""
from collections import deque
import numpy as np
from roles import Slots,SHAPE,usable
class PairPlace:
    def __init__(self):
        self.slots=Slots()
        self.queue=deque(maxlen=5)
        self.moves=0
    def step(self,i,fr):
        # Use both visible blocks. Each side has equal weight, independent of the number visible.
        groups={k:[] for k in ('left','right')}
        for p in fr:
            if p['cls']==2 and usable(p):groups[p['team_history']].append(p['xy'])
        a,b=(np.asarray(g) for g in groups.values())
        ok=(min(len(a),len(b))>=4 and max(len(a),len(b))<=10 and len(a)+len(b)>=12)
        if ok:
            both=np.vstack((a,b))
            ok=np.ptp(both[:,0])>=18 and np.ptp(both[:,1])>=22
        if ok:
            l=a.mean(axis=0);r=b.mean(axis=0)
            mid=(l+r)/2
            # Preserve orientation. Use broad limits on the distance between team centres.
            half=float(np.clip(abs(l[0]-r[0])/2,5.,18.))
            targets=np.array([[sign*mid[0]-half-SHAPE[:,0].mean(),sign*mid[1]] for sign in [1,-1]])
            self.queue.append(np.clip(targets,[-30.,-13.],[30.,13.]))
        else:self.queue.clear()
        if len(self.queue)==self.queue.maxlen:
            q=np.array(self.queue);goal=np.median(q,axis=0)
            # Suppress unstable proposals. A centre is an estimate, not a tracked player's location.
            if np.linalg.norm(q-goal,axis=2).max()<=4:
                for k,t in zip(groups,goal):
                    c=self.slots.center[k];delta=t-c;length=np.linalg.norm(delta)
                    if length>3.:
                        self.slots.center[k]=c+delta*min(.25,1.4/length)
                        self.moves+=1
        return self.slots.step(i,fr)
def opposite(fr):
    # Diagnostic only, do not infer a team from template fit. Goalkeepers use an independent rule.
    return [dict(p,team_history={'left':'right','right':'left'}.get(p['team_history'])) if p['cls']==2 else dict(p) for p in fr]
