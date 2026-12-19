"""Causal 4-4-2 slot proxy. Instantiate once per continuous shot.
Input: tracks with id, cls, xy in centred metres, team_history. No reference input.
The left team attacks positive x. Rotate the right team by 180 degrees.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

NAMES=("LB","LCB","RCB","RB","LM","LCM","RCM","RM","LF","RF")
SHAPE=np.array([[-16,-22],[-16,-7],[-16,7],[-16,22],
                [0,-22],[0,-7],[0,7],[0,22],[14,-7],[14,7]],float)
AGE=12
GATE=18.
PENALTY=4.
def usable(p):
    xy=p.get("xy")
    return (p.get("team_history") in ("left","right") and xy is not None
            and np.isfinite(xy).all() and abs(xy[0])<=53.5 and abs(xy[1])<=35.)

def assign(d,prior):
    # Maximise valid matches before minimising distance plus change costs.
    ok=d<=GATE
    c=np.where(ok, d+prior, 10000.)
    i,j=linear_sum_assignment(c)
    return [(int(a),int(b)) for a,b in zip(i,j) if ok[a,b]]

class Slots:
    def __init__(self):
        self.center={s:np.array([-14.,0.]) for s in ('left','right')}
        self.prev={}

    def step(self,i,tracks):
        out=[dict(p,spatial=None,stable=None,spatial_m=None,stable_m=None) for p in tracks]
        for side,sign in [('left',1),('right',-1)]:
            valid=[j for j,p in enumerate(tracks) if p.get("team_history")==side and usable(p)]
            keepers=[j for j in valid if tracks[j]["cls"]==1]
            if keepers:
                j=min(keepers,key=lambda k:sign*tracks[k]["xy"][0])
                out[j].update(spatial='GK',stable='GK')
            idx=[j for j in valid if tracks[j]["cls"]==2]
            if not idx:continue
            xy=sign*np.asarray([tracks[j]["xy"] for j in idx],float)
            c=self.center[side]
            def distances():
                return np.linalg.norm(xy[:,None,:]-(SHAPE+c)[None,:,:],axis=2)
            # Shift the template using only current spatial residuals.
            # Freeze it if fewer than five outfield slots constrain the shift.
            provisional=assign(distances(),0)
            if len(provisional)>=5:
                residual=np.median([xy[a]-SHAPE[b]-c for a,b in provisional],axis=0)
                c=np.clip(c+np.clip(.22*residual,-.6,.6),[-30.,-13.],[30.,13.])
                self.center[side]=c
            d=distances()
            extra=np.zeros_like(d)
            for a,j in enumerate(idx):
                last=self.prev.get(tracks[j]["id"])
                if last and last[1]==side and 0<i-last[0]<=AGE:
                    extra[a,:]=PENALTY*(AGE+1-(i-last[0]))/AGE
                    extra[a,last[2]]=0.
            for key,cost in [('spatial',0),('stable',extra)]:
                pairs=assign(d,cost)
                for a,b in pairs:
                    j=idx[a]
                    out[j][key]=NAMES[b]
                    out[j][key+'_m']=float(d[a,b])
                    if key=='stable':self.prev[tracks[j]["id"]]=(i,side,b)
        if i%50==0:self.prev={k:x for k,x in self.prev.items() if i-x[0]<=AGE}
        return out
