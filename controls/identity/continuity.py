"""Online, image-only ID assignment. The only inputs are the current frame's predicted boxes, classes and ByteTrack IDs."""
import numpy as np
from scipy.optimize import linear_sum_assignment

class Continuity:
    def __init__(self,window=12,pan=True,soft=False):
        self.window=window
        self.pan=pan
        self.soft=soft
        self.reset()
    def reset(self):
        self.last={}
        self.previous={}
        self.offset=np.zeros(2)
        self.index=-1
        self.serial=0
    def step(self,frame,classes):
        self.index+=1
        i=self.index
        self.last={k:v for k,v in self.last.items() if i-v[0]<=max(30,self.window)}
        if not frame:
            self.previous={}
            return []
        raw=np.array([r for r,b in frame],int)
        b=np.asarray([b for r,b in frame],float)
        h=b[:,3].clip(1)
        # Lower torso is less sensitive to strides than the bottom of the box.
        p=b[:,:2]+b[:,2:]*[.5,.62]
        ref=np.array(classes)==3
        if len(set(raw))!=len(raw) or len(ref)!=len(raw):raise ValueError('Invalid input')
        if self.pan:
            # Shared image translation, potentially including common player movement.
            shifts=[pt-self.previous[r] for r,pt in zip(raw,p) if r in self.previous]
            if len(shifts)>=4:self.offset+=np.median(shifts,axis=0)
        self.previous=dict(zip(raw,p))
        x=p-self.offset
        keys=list(self.last)
        pairs={}
        if keys:
            t,r0,pos,vel,height,was_ref=map(np.asarray,zip(*(self.last[k] for k in keys)))
            dt=(i-t)[:,None]
            pred=pos+vel*np.minimum(dt,12)
            scale=np.sqrt(height[:,None]*h[None,:])
            err=np.linalg.norm(pred[:,None,:]-x[None,:,:],axis=2)/scale
            size=np.abs(np.log(height[:,None]/h[None,:]))
            diff=(was_ref[:,None]!=ref[None,:])
            same=(r0[:,None]==raw[None,:])
            # Confidence in constant velocity decreases as the gap grows.
            bound=.22+.042*np.minimum(dt,12)+.019*np.maximum(dt-12,0)
            score=err+.20*size+.22*diff+.012*(dt-1)
            valid=(dt<=self.window)&(err<bound)&(size<.57)&(score<bound+.035)
            if not self.soft:
                # Preserve all continuing IDs first. Only join a fragment if both
                # endpoints agree and neither has a similarly good alternative.
                a,b0=np.nonzero(same)
                pairs={int(j):keys[k] for k,j in zip(a,b0)}
                valid[a,:]=False
                valid[:,b0]=False
                cost=np.where(valid,score,1e5)
                left=np.argmin(cost,axis=1)
                right=np.argmin(cost,axis=0)
                for k,j in enumerate(left):
                    if not valid[k,j] or right[j]!=k:continue
                    v=score[k,j]+.08
                    if np.sum(cost[k,:]<v)==1 and np.sum(cost[:,j]<v)==1:pairs[int(j)]=keys[k]
            else:
                # A consistent raw ID earns a preference, but a large motion error can
                # override it. Unmatched observations and tracks are both allowed.
                benefit=.40+.016*np.minimum(dt-1,12)-score+.14*same
                ok=valid|(same&(err<bound+.43))
                benefit=np.where(ok,np.maximum(benefit,0),0)
                a,b0=linear_sum_assignment(-benefit)
                pairs={int(j):keys[k] for k,j in zip(a,b0) if benefit[k,j]>0}
        # An old state can carry useful motion even if it just lost its raw ID.
        # Mark its raw identity unavailable so the same ID cannot be reserved twice.
        previous=self.last.copy()
        present=set(raw)
        for k,(t,r,*rest) in previous.items():
            if r in present:self.last[k]=(t,-1,*rest)
        ans=[]
        for j,(r,box) in enumerate(frame):
            k=pairs.get(j)
            if k is None:
                self.serial+=1
                k=self.serial
                v=np.zeros(2)
            else:
                t,_,old,v0,hh,_=previous[k]
                instantaneous=(x[j]-old)/(i-t)
                v=.70*v0+.30*instantaneous
                v=v/max(1.,np.linalg.norm(v)/(.16*h[j]))
            self.last[k]=(i,r,x[j],v,h[j],ref[j])
            ans.append([k,box])
        if len(set(k for k,_ in ans))!=len(ans):raise RuntimeError('Duplicate track')
        return ans
