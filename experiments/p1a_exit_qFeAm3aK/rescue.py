import cv2,numpy as np
def fallback(a,b,S,Sinv):
    # A restricted similarity transformation when a projective update failed.
    # Never simply reuse the previous map.
    z=cv2.goodFeaturesToTrack(a,300,.008,7)
    if z is None or len(z)<20:return None
    t,m,_=cv2.calcOpticalFlowPyrLK(a,b,z,None,winSize=(17,17),maxLevel=3)
    if t is None:return None
    back,k,_=cv2.calcOpticalFlowPyrLK(b,a,t,None,winSize=(17,17),maxLevel=3)
    if back is None:return None
    use=(m.ravel()>0)&(k.ravel()>0)&(np.linalg.norm((back-z).reshape(-1,2),axis=1)<1.)
    if use.sum()<18:return None
    x=z[use].reshape(-1,2);y=t[use].reshape(-1,2)
    M,mask=cv2.estimateAffinePartial2D(y,x,method=cv2.RANSAC,ransacReprojThreshold=1.7)
    if M is None or mask is None or not np.isfinite(M).all() or mask.sum()<16 or mask.mean()<.55:return None
    ok=mask.ravel()>0
    if np.ptp(y[ok,0])<100 or np.ptp(y[ok,1])<45:return None
    if not (.97<=np.linalg.norm(M[:,0])<=1.03 and abs(M[1,0])<.025 and np.linalg.norm(M[:,2])<35):return None
    return Sinv@np.vstack([M,[0,0,1]])@S

