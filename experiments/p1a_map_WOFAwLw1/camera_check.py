"""Optional checks with known camera motion. All errors are synthetic. Run in the folder containing motion.py."""
from bridge import Bridge,centres,distances
import cv2,motion,numpy as np
def test(pan,zoom,seed):
    cv2.setNumThreads(2)
    rng=np.random.default_rng(seed)
    gray=rng.integers(25,165,(360,640),np.uint8)
    H=np.array([[.125,0,-40],[0,.125,-22.5],[0,0,1.]])
    U=np.eye(3)
    boxes=[[j,24+70*j,100+j*6,48+70*j,142+j*6,.9,2] for j in range(8)]
    b=Bridge()
    b.advance(50,True,False,H,0,gray,U,U,U,boxes,False)
    errors=[]
    for i in range(51,251):
        z=1.+zoom*np.sin((i-50)/64)
        P=np.array([[z,0.,320*(1-z)+(i-50)*pan],[0,z,180*(1-z)+9*np.sin((i-50)/20.)],[0,0,1.]])
        frame=cv2.warpPerspective(gray,P,(640,360),borderMode=cv2.BORDER_REFLECT)
        T=motion.motion(b.gray,frame,U,U)
        F,diag=b.advance(i,True,False,None,-1,frame,T,U,U,boxes,False)
        if F is not None:
            errors.append(float(np.median(distances(F,H@np.linalg.inv(P),centres(boxes)))))
    print(pan,zoom,seed,len(errors),np.round(np.percentile(errors,[50,95,100]),5) if errors else None,flush=True)
if __name__=='__main__':
    print('Synthetic texture | pan px/frame, zoom amplitude, seed, available of 200, median/p95/max of frame medians m')
    for args in [(.55,0.,52),(-.62,0.,132),(.35,.06,133),(-.40,.08,134),(.20,-.07,135)]:
        test(*args)
