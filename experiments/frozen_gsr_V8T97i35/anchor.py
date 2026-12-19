import sys, csv, time, json, hashlib
from pathlib import Path
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
root=Path.cwd()
out=Path(__file__).resolve().parent
sn=root/"results/tracklab_gsr_8kfyvshr/sn"
sys.path.insert(0,str(sn/"plugins/calibration"))
from nbjw_calib.utils.utils_calib import FramebyFrameCalib
clip="SNGS-060"
modes=("hold","flow","smooth")
intervals=(10,25)
clock=time.perf_counter

def check(ok,message):
    if not ok: raise RuntimeError(message)

def checksum(path,algo="sha256"):
    digest=hashlib.new(algo)
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):digest.update(block)
    return digest.hexdigest()

def csvwrite(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def fit(kpts,w,h):
    cam=FramebyFrameCalib(w,h,denormalize=True)
    cam.update(kpts)
    try:
        mat=cam.get_homography_from_ground_plane(use_ransac=50,inverse=True)
        if mat is not None and np.isfinite(mat).all() and np.linalg.matrix_rank(mat)==3:
            return mat
    except (cv2.error,np.linalg.LinAlgError,FloatingPointError):
        pass
    return None


def build():
    import torch,yaml
    from PIL import Image
    from torchvision import transforms as T
    from nbjw_calib.model.cls_hrnet import get_cls_net
    from nbjw_calib.utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool as getkp,
        complete_keypoints, coords_to_dict)
    check(torch.cuda.is_available(),"CUDA unavailable in TrackLab environment")
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    cfg_file=sn/"sn_gamestate/configs/modules/pitch/nbjw_calib.yaml"
    cfg=yaml.safe_load(cfg_file.read_text())
    folder=root/"resources/p1a_dec13/assets/calibration"
    md5={"SV_kp":"322d4a6c82d2966ea88b69963ba85f07"}
    for name,dig in md5.items():
        check(checksum(folder/name,"md5")==dig,"Unexpected weights for "+name)
    def load_model(make,cfgkey,name):
        net=make(cfg[cfgkey])
        net.load_state_dict(torch.load(str(folder/name),map_location="cpu"))
        return net.eval().cuda()
    kpnet=load_model(get_cls_net,"cfg","SV_kp")
    resize=T.Compose([T.Resize((540,960)),T.ToTensor()])
    @torch.no_grad()
    def compute(rgb):
        x=resize(Image.fromarray(rgb)).unsqueeze(0).cuda()
        peaks=getkp(kpnet(x)[:,:-1,:,:])
        pts=coords_to_dict(peaks,threshold=.1449)
        lines=[{}]
        kpts=complete_keypoints(pts,lines,w=960,h=540,normalize=True)[0]
        H=fit(kpts,rgb.shape[1],rgb.shape[0])
        torch.cuda.synchronize()
        return H,len(kpts)
    return compute

compute=build()
for _ in range(4):compute(np.zeros((1080,1920,3),np.uint8))
print("@@ready",flush=True)
for line in sys.stdin:
    file=json.loads(line)
    if file is None:break
    t=clock()
    im=np.load(file,allow_pickle=False)
    check(im is not None,"Cannot read "+file)
    H,_=compute(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    print("@@"+json.dumps([None if H is None else H.tolist(),(clock()-t)*1000],allow_nan=False),flush=True)
