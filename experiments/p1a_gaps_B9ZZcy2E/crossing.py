"""Conservative, causal correction for a reciprocal ID exchange after linking."""
from collections import deque
import numpy as np

class Crossing:
    """Input IDs are already unique within a frame. Only the ID field is updated.
    A correction is persistent and bijective within the shot. No interpolation.
    """
    def __init__(self):
        self.epoch=None
        self.events=[]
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
            drift=np.median([pos[k]-self.hist[k][-1][1] for k in kept],axis=0)
            good=[k for k in kept if typ[k]==2 and len(self.hist[k])==5 and
                  all(kls==2 for _,_,kls in self.hist[k]) and self.cool.get(k,-100)<t]
            if len(good)>=2 and np.linalg.norm(drift)<.70:
                old=np.array([[a[1] for a in self.hist[k]] for k in good])
                # Fit a five-frame local linear trajectory, predicting one step ahead.
                forecast=np.einsum('ijc,j->ic',old,[-.4,-.1,.2,.5,.8])+drift
                now=np.array([pos[k] for k in good])
                e=np.linalg.norm(forecast[:,None,:]-now[None,:,:],axis=2)
                near=e.argmin(axis=1)
                for a,b in enumerate(near):
                    if a>=b or near[b]!=a:continue
                    if min(e[a,a],e[b,b])<.85 or max(e[a,b],e[b,a])>.50:continue
                    if min(e[a,a]-e[a,b],e[b,b]-e[b,a])<.65:continue
                    if np.linalg.norm(old[a,-1]-old[b,-1])>3:continue
                    if min(np.partition(e[a],1)[1]-e[a,b],np.partition(e[b],1)[1]-e[b,a])<.4:continue
                    ka,kb=good[a],good[b]
                    self.perm[pid[ka]]=kb;self.perm[pid[kb]]=ka
                    self.cool[ka]=self.cool[kb]=t+5
                    self.events.append([int(t),int(epoch),int(pid[ka]),int(pid[kb])])
        out=[dict(p,id=self.perm.get(p['id'],p['id'])) for p in people]
        if len(set(p['id'] for p in out))!=len(out):raise ValueError("Duplicate output ID")
        for p in out:
            self.hist.setdefault(p['id'],deque(maxlen=5)).append((t,np.asarray(p['xy'],float),p['cls']))
        return out

class Confirmed:
    """Wait for a second observation. Never reassign the first output retroactively."""
    def __init__(self):
        self.detector=Crossing()
        self.pending=[]
        self.perm={}
        self.events=[]
        self.epoch=None
    def step(self,t,epoch,people):
        if epoch!=self.epoch:
            self.epoch=epoch;self.pending.clear();self.perm.clear()
        # The proposal detector maintains its own one-to-one ID names.
        before=len(self.detector.events)
        self.detector.step(t,epoch,people)
        xy={p['id']:np.asarray(p['xy'],float) for p in people if p['cls']==2}
        for i,a,b,x,y in self.pending:
            if t!=i+1 or a not in xy or b not in xy:continue
            # If both raw IDs stay close to their new positions, confirm persistence.
            own=max(np.linalg.norm(xy[a]-x),np.linalg.norm(xy[b]-y))
            other=min(np.linalg.norm(xy[a]-y),np.linalg.norm(xy[b]-x))
            if own<=.65 and other-own>=.35:
                self.perm[a],self.perm[b]=self.perm.get(b,b),self.perm.get(a,a)
                self.events.append([int(t),int(epoch),int(a),int(b)])
        self.pending=[(t,a,b,xy[a],xy[b]) for _,_,a,b in self.detector.events[before:]]
        out=[dict(p,id=self.perm.get(p['id'],p['id'])) for p in people]
        if len({p['id'] for p in out})!=len(out):raise ValueError("Duplicate output ID")
        return out
