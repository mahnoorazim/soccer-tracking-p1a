import numpy as np, cv2
def valid(H):
    return H is not None and np.isfinite(H).all() and abs(H[2,2])>1e-10 and np.linalg.matrix_rank(H)==3

def compose(H,T):
    if H is None or T is None:return None
    F=H@T
    return F/F[2,2] if valid(F) else None

def projective(a,b,S,Sinv):
    # Fit current -> preceding image using sparse, forward/backward checked corners.
    z=cv2.goodFeaturesToTrack(a,360,.009,9,blockSize=5)
    if z is None or len(z)<12:return None
    opts=dict(winSize=(19,19),maxLevel=3,criteria=(3,15,.03))
    t,st,_=cv2.calcOpticalFlowPyrLK(a,b,z,None,**opts)
    if t is None:return None
    back,sb,_=cv2.calcOpticalFlowPyrLK(b,a,t,None,**opts)
    if back is None:return None
    ok=(st.ravel()>0)&(sb.ravel()>0)&(np.linalg.norm((back-z).reshape(-1,2),axis=1)<1.2)
    if ok.sum()<12:return None
    x=z[ok].reshape(-1,2)
    y=t[ok].reshape(-1,2)
    F,mask=cv2.findHomography(y,x,cv2.RANSAC,1.8,maxIters=700,confidence=.99)
    if not valid(F) or mask is None or mask.sum()<10 or mask.mean()<.35:return None
    v=y[mask.ravel()>0]
    if np.ptp(v[:,0])<130 or np.ptp(v[:,1])<55:return None
    grid=np.float32([[0,0],[639,0],[639,359],[0,359]]).reshape(-1,1,2)
    warped=cv2.perspectiveTransform(grid,F)
    if not np.isfinite(warped).all() or np.max(np.linalg.norm(warped-grid,axis=2))>80:return None
    return Sinv@F@S


from rescue import fallback
def motion(a,b,S,Sinv):
    m=projective(a,b,S,Sinv)
    return fallback(a,b,S,Sinv) if m is None else m
