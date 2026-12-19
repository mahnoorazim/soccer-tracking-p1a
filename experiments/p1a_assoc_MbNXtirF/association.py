"""Association variants. Track observations are linked at ByteTrack's actual update, before Kalman smoothing."""
import numpy as np
from collections import Counter
from types import SimpleNamespace

def check(x,why):
    if not x:raise RuntimeError(why)

class Trace:
    def __init__(self):
        self.bound={}
        self.arr=np.zeros((0,5))
        self.used=set()
    def start(self,arr):
        self.arr=arr
        self.bound={}
        self.used=set()
    def identify(self,obs):
        # New STrack observations are unfiltered xyxy detections. Coordinates were truncated
        # by the original adapter. Confidence breaks ties on equal integer coordinates.
        box=np.asarray(obs.tlbr,float)
        near=np.flatnonzero((np.max(np.abs(self.arr[:,:4]-box),axis=1)<.01)&(np.abs(self.arr[:,4]-float(obs.score))<1e-5))
        candidates=[int(j) for j in near if j not in self.used]
        check(len(candidates)==1,'Expected a unique original observation. Found '+str(len(candidates))+' for '+str(box))
        self.used.add(candidates[0])
        return candidates[0]
    def install(self,cls):
        # Hook only this process and retain all original tracker state and decisions.
        def hook(name):
            fn=getattr(cls,name)
            def call(obj,*args,**kw):
                obs=obj if name=='activate' else (args[0] if args else kw['new_track'])
                j=self.identify(obs)
                result=fn(obj,*args,**kw)
                self.bound[id(obj)]=j
                return result
            return call
        for name in ['activate','update','re_activate']:
            setattr(cls,name,hook(name))

def observe(state,boxes,trace,shape,iou,counts):
    if not len(boxes):return {},{}
    arr=boxes[:,:5].astype(float)
    arr[:,:4]=np.trunc(arr[:,:4])
    trace.start(arr)
    active=state.update(arr,shape,shape)
    if not active:return {},{}
    overlap=iou(np.asarray([obj.tlbr for obj in active]),arr[:,:4],0)
    legacy={};direct={}
    for row,obj in enumerate(active):
        tid=int(obj.track_id)
        check(id(obj) in trace.bound,'Active track without observed assignment')
        idx=trace.bound[id(obj)]
        check(idx not in direct,'Two active tracks used one observation')
        direct[idx]=tid
        j=int(overlap[row].argmax())
        counts['active']+=1
        if j!=idx:counts['different_choice']+=1
        if overlap[row,j]>0:
            if j in legacy:counts['overwrites']+=1
            legacy[j]=tid
        else:counts['no_overlap']+=1
    counts['shared_box_id_difference']+=sum(legacy[j]!=direct[j] for j in legacy.keys()&direct.keys())
    return legacy,direct

def output(boxes,ids,people,high_only=False):
    rows=[]
    for j,tid in ids.items():
        x,y,r,b,score,cls=boxes[j,:6]
        if int(cls) not in people or (high_only and score<=.25):continue
        rows.append([int(tid),[float(x),float(y),float(r)-float(x),float(b)-float(y)]])
    check(len({a[0] for a in rows})==len(rows),'Repeated output ID')
    return rows
