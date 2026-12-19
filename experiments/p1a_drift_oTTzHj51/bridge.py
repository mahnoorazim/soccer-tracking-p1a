"""Online map extension for the same uninterrupted live view. No label access."""
import numpy as np
import motion
from similarity import fallback

def centres(boxes):
    return np.asarray([[(x+r)*.5,b,1.] for tid,x,y,r,b,conf,cls in boxes if cls in (1,2)],float).reshape(-1,3)
def project(H,pts):
    q=pts@H.T
    if not np.isfinite(q).all() or (np.abs(q[:,2])<1e-8).any():return None
    if len(q) and q[:,2].min()*q[:,2].max()<=0:return None
    return q[:,:2]/q[:,2:]
def distances(a,b,pts):
    if len(pts)==0:return None
    pa=project(a,pts);pb=project(b,pts)
    if pa is None or pb is None:return None
    return np.linalg.norm(pa-pb,axis=1)
def inside(x):
    return x is not None and abs(x[0])<=54.5 and abs(x[1])<=36.

class Bridge:
    def __init__(self):
        self.clear()
    def clear(self):
        self.H=self.gray=self.key=self.keyH=None
        self.source=self.index=self.k=-1
        self.active=False
        self.cause='start'
    def advance(self,i,ok,barrier,H,source,gray,T,S,inv,boxes,applied):
        m=dict(reason='base',origin='base',flow=int(T is not None),sim=0,extension_age=-1,
               key_check='none',key_diff_m='',return_m='',return_q90_m='',return_n=0)
        if barrier or not ok:self.clear()
        if not ok:
            m.update(reason='gate',origin='gate')
            return None,m
        if H is not None and not 0<=source<=i:raise ValueError('Bad source frame')
        # Remember the latest CURRENT map on a normal frame. The original anchor time is never reset by flow.
        base=H is not None
        can=self.H is not None and self.index==i-1 and 0<=self.source<i and i-self.source<=250
        if self.H is not None and self.index==i-1 and not self.active and not base:
            self.cause='broken_flow' if T is None else ('age_limit' if i-self.source>50 else 'composition')
        if not base:m['origin']=self.cause
        result=None
        if can and (not base or self.active):
            age=i-self.source
            m['extension_age']=age
            pts=centres(boxes)
            U=T
            if U is None and self.gray is not None:
                U=fallback(self.gray,gray,S,inv)
                m['sim']=int(U is not None)
            nxt=motion.compose(self.H,U)
            why='no_transform'
            # Every ten frames compare two paths through this live shot. Never bridge
            # a missing transform by retaining unchanged coordinates.
            if nxt is not None and i-self.k>=10 and len(pts)>=4:
                K=motion.motion(self.key,gray,S,inv)
                direct=motion.compose(self.keyH,K)
                m['key_check']='unavailable'
                if direct is not None:
                    err=distances(direct,nxt,pts)
                    if err is not None:m['key_diff_m']=round(float(np.median(err)),4)
                    if err is None or np.median(err)>1.0 or np.percentile(err,90)>2.0:
                        nxt=None;why='path_disagreement';m['key_check']='fail'
                    else:
                        self.key=gray;self.keyH=direct;self.k=i
                        nxt=direct;m['key_check']='pass'
            if nxt is not None and i-self.k>12:
                nxt=None;why='unchecked_motion'
            if nxt is None:
                self.H=None;m['reason']=why
            else:
                self.gray=gray;self.index=i;self.H=nxt
                if base and self.active and applied and len(pts)>=4:
                    # Inspection at re-acquisition only. This cannot change earlier outputs.
                    diff=distances(nxt,H,pts)
                    if diff is not None:
                        m.update(return_n=len(diff),return_m=round(float(np.median(diff)),4),
                            return_q90_m=round(float(np.percentile(diff,90)),4))
                if not base:
                    self.active=True
                    xy=project(nxt,pts)
                    if len(pts)<4:m['reason']='few_people'
                    elif xy is None or np.mean([inside(x) for x in xy])<.80:m['reason']='field_check'
                    else:result=nxt;m['reason']='extended'
        elif not base:
            m['reason']='age_cap' if self.source>=0 and i-self.source>250 else 'no_chain'
            self.H=None
        if base:
            self.source=source;self.index=self.k=i;self.H=self.keyH=H
            self.gray=self.key=gray;self.active=False
            m['reason']='base'
        return result,m

class Outputs:
    """Keep independent role and identity histories for each arm. Reuse the shared kit estimates."""
    def __init__(self):
        from roles import Slots
        from link import Link
        self.slots=Slots();self.link=Link(12,False)
    def update(self,i,epoch,reset,people,boxes,F):
        import core
        if reset:
            from roles import Slots
            self.slots=Slots()
        alt=[dict(p,team_history=p['team']) for p in people]
        if F is not None and alt:
            est=core.positions(boxes,F)
            if len(alt)!=len(est):raise ValueError('unaligned output')
            for a,b in zip(alt,est):
                if a['id']!=b['id'] or a['xy'] is not None:raise ValueError('target must be unpositioned')
                p=b['xy']
                if inside(p):
                    a['xy']=p
                    if a['cls']==1 and abs(p[0])>=16:a['team_history']='right' if p[0]>0 else 'left'
        updated=self.slots.step(i,alt)
        for a in updated:a['team']=a['team_history']
        joined=self.link.step(i,epoch,updated)
        return [dict(raw_id=p['id'],pitch_id=q['id'],xy=q['xy'],team=q['team'],role_slot=q['stable'],cls=q['cls'])
                for p,q in zip((x for x in updated if x['xy'] is not None),joined)]
