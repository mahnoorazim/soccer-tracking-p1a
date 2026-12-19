from collections import Counter
stages=['six_shared_frames', 'sufficient_history_frames', 'possible_pairs', 'reciprocal', 'both_large_errors', 'both_small_alternatives', 'improvement_margin', 'close_before', 'unique']
"""Conservative, causal correction for a reciprocal ID exchange after linking."""
from collections import deque
import numpy as np

class Crossing:
    """Input IDs are already unique within a frame. Only the ID field is updated.
    A correction is persistent and bijective within the shot. No interpolation.
    """
    def __init__(self):
        self.epoch=None
        self.events=[];self.counts=Counter()
        self.perm={}
        self.prev={}
        self.hist={}
        self.cool={}
    def step(self,t,epoch,people):
        if self.epoch!=epoch:
            self.epoch=epoch
            self.perm.clear();self.prev.clear();self.hist.clear();self.cool.clear()
        ids=[p['id'] for p in people]
        if len(ids)!=len(set(ids)):raise ValueError("Duplicate incoming ID")
        pos={self.perm.get(p['id'],p['id']):np.asarray(p['xy'],dtype=float) for p in people}
        if not all(p.shape==(2,) and np.isfinite(p).all() for p in pos.values()):raise ValueError("Bad position")
        pid={self.perm.get(p['id'],p['id']):p['id'] for p in people}
        typ={self.perm.get(p['id'],p['id']):p['cls'] for p in people}
        self.hist={k:v for k,v in self.hist.items() if k in pos and v[-1][0]==t-1}
        # Remove the common translation of the current pitch estimates. Avoid cuts and sparse views.
        kept=[k for k in pos if k in self.hist]
        if len(kept)>=6:
            self.counts['six_shared_frames']+=1
            drift=np.median([pos[k]-self.hist[k][-1][1] for k in kept],axis=0)
            good=[k for k in kept if typ[k]==2 and len(self.hist[k])==5 and
                  all(kls==2 for _,_,kls in self.hist[k]) and self.cool.get(k,-100)<t]
            if len(good)>=2 and np.linalg.norm(drift)<.70:
                self.counts['sufficient_history_frames']+=1
                self.counts['possible_pairs']+=len(good)*(len(good)-1)//2
                old=np.array([[a[1] for a in self.hist[k]] for k in good])
                # Fit a five-frame local linear trajectory, predicting one step ahead.
                forecast=np.einsum('ijc,j->ic',old,[-.4,-.1,.2,.5,.8])+drift
                now=np.array([pos[k] for k in good])
                e=np.linalg.norm(forecast[:,None,:]-now[None,:,:],axis=2)
                near=e.argmin(axis=1)
                for a,b in enumerate(near):
                    if a>=b or near[b]!=a:continue
                    self.counts['reciprocal']+=1
                    if min(e[a,a],e[b,b])<.85 :continue
                    self.counts['both_large_errors']+=1
                    if max(e[a,b],e[b,a])>.50:continue
                    self.counts['both_small_alternatives']+=1
                    if min(e[a,a]-e[a,b],e[b,b]-e[b,a])<.65:continue
                    self.counts['improvement_margin']+=1
                    if np.linalg.norm(old[a,-1]-old[b,-1])>3:continue
                    self.counts['close_before']+=1
                    if min(np.partition(e[a],1)[1]-e[a,b],np.partition(e[b],1)[1]-e[b,a])<.4:continue
                    self.counts['unique']+=1
                    ka,kb=good[a],good[b]
                    self.perm[pid[ka]]=kb;self.perm[pid[kb]]=ka
                    self.cool[ka]=self.cool[kb]=t+5
                    self.events.append([int(t),int(epoch),int(pid[ka]),int(pid[kb])])
        out=[dict(p,id=self.perm.get(p['id'],p['id'])) for p in people]
        if len(set(p['id'] for p in out))!=len(out):raise ValueError("Duplicate output ID")
        for p in out:
            self.hist.setdefault(p['id'],deque(maxlen=5)).append((t,np.asarray(p['xy'],float),p['cls']))
        return out
