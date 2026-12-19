"""Online ID continuity on positioned people. Never changes locations or previous outputs."""
from math import hypot

class Link:
    def __init__(self,window,use_team):
        self.window=window
        self.use_team=use_team
        self.epoch=None
        self.serial=0
        self.owner={}
        self.last={}
        self.events=[]

    def step(self,i,epoch,tracks):
        if self.epoch!=epoch:
            self.owner.clear()
            self.last.clear()
            self.epoch=epoch
        # Reserve even unpositioned raw tracks on this frame, avoiding ID collisions.
        present={p["id"] for p in tracks}
        if len(present)!=len(tracks):raise ValueError("Duplicate ID")
        pts=[p for p in tracks if p["xy"] is not None]
        self.last={a:v for a,v in self.last.items() if i-v[0]<=self.window}
        left={};right={}
        for p in pts:
            raw=p["id"]
            if raw in self.owner:continue
            x,y=p["xy"]
            if abs(x)>55 or abs(y)>37:continue
            for a,(j,old,u,v,vx,vy,cls,team) in self.last.items():
                if old in present or p["cls"]!=cls:continue
                if self.use_team and cls in (1,2) and (team is None or p["team"]!=team):continue
                dt=(i-j)/25.
                err=hypot(x-u-vx*min(dt,.4),y-v-vy*min(dt,.4))
                if err>1.25+3*dt or hypot(x-u,y-v)>1.25+9*dt:continue
                if self.features is not None:
                    if old not in self.features or raw not in self.features:continue
                    score=float(self.features[old] @ self.features[raw])
                    if score<self.cut:continue
                left.setdefault(raw,[]).append((err,a))
                right.setdefault(a,[]).append((err,raw))
        def best(pairs):
            s=sorted(pairs)
            return s[0][1] if len(s)==1 or s[1][0]-s[0][0]>=.5 else None
        for raw,opts in left.items():
            a=best(opts)
            if a is None or best(right[a])!=raw:continue
            j,old=self.last[a][:2]
            self.events.append((j,old,i,raw))
            del self.owner[old]
            self.owner[raw]=a
        out=[]
        for p in pts:
            raw=p["id"]
            if raw not in self.owner:
                self.serial+=1
                self.owner[raw]=self.serial
            a=self.owner[raw]
            x,y=p["xy"]
            vx=vy=0.
            if a in self.last:
                j,old,u,v,dx,dy,_,_=self.last[a]
                dt=(i-j)/25.
                vx=.8*dx+.2*(x-u)/dt
                vy=.8*dy+.2*(y-v)/dt
                scale=max(1.,hypot(vx,vy)/8.)
                vx/=scale
                vy/=scale
            self.last[a]=(i,raw,x,y,vx,vy,p["cls"],p["team"])
            out.append(dict(p,id=a))
        if len(set(p["id"] for p in out))!=len(out):raise ValueError("Reused ID twice")
        return out
