import cv2,numpy as np,bisect,json
from core import require as check
def measurements(image,tracks):
    thumb=cv2.resize(image,(192,108),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(thumb,cv2.COLOR_BGR2HSV)
    green=float(np.mean(cv2.inRange(hsv,(30,35,30),(90,255,255))>0))
    heights=[(b[4]-b[2])/image.shape[0] for b in tracks]
    med=float(np.median(heights)) if heights else 0.
    keep=len(tracks)>=6 and green>=.30 and med<=.25
    return green,med,keep

FPS=25
FIT=240*FPS
NFIT=180*FPS
START=780*FPS
N=360*FPS

def labels(path,start,n):
    a=sorted((x for x in json.loads(path.read_text(encoding="utf-8-sig"))["annotations"]
              if x["gameTime"].strip().split(" - ")[0]=="1"),key=lambda x:int(x["position"]))
    ends=[int(x["position"]) for x in a]
    check(ends[0]<start*40 and ends[-1]>=(start+n)*40,"Incomplete camera labels")
    def group(x):
        if x["replay"]=="replay":return "replay"
        if x["replay"]!="real-time":return "other"
        return {"Main camera center":"live_center","Close-up side staff":"staff",
            "Close-up player or field referee":"live_closeup","Main camera left":"live_side",
            "Main camera right":"live_side"}.get(x["label"],"other")
    return [group(a[bisect.bisect_right(ends,40*i)]) for i in range(start,start+n)],ends

def open_at(path,first):
    cap=cv2.VideoCapture(str(path))
    check(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-FPS)<.01,"Expected 25 FPS input")
    check(cap.set(cv2.CAP_PROP_POS_FRAMES,first) and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-first)<.5,"Seek failed")
    return cap
def decode(cap,index):
    ok,im=cap.read()
    check(ok,"Could not decode "+str(index))
    pts=cap.get(cv2.CAP_PROP_POS_MSEC)
    if np.isfinite(pts) and pts>0:
        check(abs(pts-40*index)<=120,"Unexpected frame time at "+str(index))
    return im
def edge(im):
    small=cv2.resize(im,(96,54),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).astype(np.float32)
    v=(gray-cv2.GaussianBlur(gray,(7,7),1.4))[3:-3,7:-7].ravel()
    return v/max(float(np.linalg.norm(v)),1.)
class Gate:
    def __init__(self,model):
        self.model=model
        self.in_replay=False
        self.last_logo=-1000
        self.previous=None
        self.run=0
        self.gap=0
        self.reset=False
        self.last_cut=-100
    def step(self,im,i):
        thumb=cv2.resize(im,(192,108),interpolation=cv2.INTER_AREA)
        hsv=cv2.cvtColor(thumb,cv2.COLOR_BGR2HSV)
        turf=cv2.inRange(hsv,(30,35,30),(90,255,255))
        fraction=cv2.countNonZero(turf)/turf.size
        # Detect abrupt view changes with change in pixels and in color distribution.
        hist=cv2.calcHist([hsv],[0,1],None,[18,8],[0,180,0,256])/float(turf.size)
        cut=False
        if self.previous is not None:
            old,old_hist=self.previous
            delta=float(cv2.absdiff(old,thumb).mean())
            distance=cv2.compareHist(hist,old_hist,cv2.HISTCMP_BHATTACHARYYA)
            cut=i-self.last_cut>=6 and (delta>48 or (delta>22 and distance>.24))
        self.previous=(thumb,hist)
        if cut:
            self.last_cut=i
            self.reset=True
            self.run=0
        score=0.
        hit=False
        if self.model is not None:
            template,threshold=self.model
            score=float(edge(im)@template)
            hit=score>=threshold and i-self.last_logo>=FPS
            if self.in_replay and i-self.last_logo>=60*FPS:self.in_replay=False
            if hit:
                self.in_replay=not self.in_replay
                self.last_logo=i
                self.reset=True
                self.run=0
        if self.in_replay:
            state="suspected_replay"
        elif fraction<.30 or float(np.mean(turf[50:]>0))<.33:
            state="other_view"
        elif cut:
            state="transition"
        else:
            state="candidate"
        self.run=self.run+1 if state=="candidate" else 0
        if self.run>=3:state="live"
        self.gap=0 if state=="live" else self.gap+1
        if self.gap>=8:self.reset=True
        reset=state=="live" and self.reset
        if reset:self.reset=False
        return state,cut,reset,score,fraction,hit


