"""Current frame and past observations only. Create fresh state for each shot."""
import cv2
import numpy as np

def shirt(im,box):
    x,y,r,b=box
    w,h=r-x,b-y
    if h<10 or w<4:return None
    u=max(0,int(x+.22*w))
    v=max(0,int(y+.18*h))
    a=im[v:min(im.shape[0],int(y+.48*h)+1),u:min(im.shape[1],int(x+.78*w)+1)]
    if a.size<18:return None
    pix=a.reshape(-1,3)
    b,g,r=pix.astype(np.int16).T
    keep=~((g>r+9)&(g>b+6))
    if keep.sum()>=max(5,len(pix)//4):pix=pix[keep]
    lab=cv2.cvtColor(np.ascontiguousarray(pix[:,None,:]),cv2.COLOR_BGR2LAB)[:,0,:]
    return np.median(lab,axis=0)*[.70,1.,1.]

def side(k):
    return None if k is None else ('left' if k==0 else 'right')

class Teams:
    def __init__(self):
        self.centers=None
        self.memory={}
        self.init=None

    def seed(self,i,items):
        if len(items)<6:return
        X=np.float32([v for _,v in items])
        cv2.setRNGSeed(73)
        _,labels,_=cv2.kmeans(X,2,None,(3,30,.01),6,cv2.KMEANS_PP_CENTERS)
        labels=labels.ravel()
        if min(np.bincount(labels,minlength=2))<2:return
        centers=np.array([np.median(X[labels==j],axis=0) for j in (0,1)])
        if np.linalg.norm(centers[0]-centers[1])<12:return
        # This clip starts in a kickoff view. Orient once, never use GT to swap sides.
        x=np.array([.5*(p['box'][0]+p['box'][2]) for p,_ in items])
        order=np.argsort([np.median(x[labels==j]) for j in (0,1)])
        self.centers=centers[order].astype(float)
        self.init=i

    def step(self,i,im,tracks):
        items=[]
        result=[]
        for p in tracks:
            color=None
            if p['cls']==2:
                color=shirt(im,p['box'])
                if color is not None:items.append((p,color))
            result.append((p,color))
        if self.centers is None:self.seed(i,items)
        updates=[[],[]]
        answer=[]
        for p,v in result:
            raw=hist=None
            key=p['id']
            margin=None
            if p['cls']==1:
                # Goalkeeper heuristic only when far enough from halfway.
                if p['xy'] is not None and abs(p['xy'][0])>=16:
                    raw=hist=int(p['xy'][0]>0)
            elif p['cls']==2 and self.centers is not None:
                last,val=self.memory.get(key,(-1000,0.))
                if i-last>12:val=0.
                else:val*=.80**(i-last)
                if v is not None:
                    a,b=np.linalg.norm(self.centers-v,axis=1)
                    margin=float((a-b)/max(1.,a+b))
                    raw=int(margin>0)
                    val+=margin
                    self.memory[key]=(i,val)
                    if abs(margin)>.30 and p['confidence']>=.45:updates[raw].append(v)
                if abs(val)>.05:hist=int(val>0)
            answer.append(dict(p,team_color=side(raw),team_history=side(hist),margin=margin))
        for k,group in enumerate(updates):
            if len(group)>=2:
                self.centers[k]=.97*self.centers[k]+.03*np.median(group,axis=0)
        if i%50==0:self.memory={k:s for k,s in self.memory.items() if i-s[0]<=12}
        return answer
