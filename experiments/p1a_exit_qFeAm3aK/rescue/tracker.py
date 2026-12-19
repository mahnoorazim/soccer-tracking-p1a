"""Paced comparison of a fixed replay logo detector with the same view and cut gate."""
import bisect,csv,gc,hashlib,json,os,re,shutil,sys,time,zipfile
from pathlib import Path
from types import SimpleNamespace
os.environ["YOLO_AUTOINSTALL"]="false"
import cv2,numpy as np,torch,ultralytics
from ultralytics import YOLO
out=Path(__file__).resolve().parent
print("Run directory",out)
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(file,rows):
    tmp=file.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(file)
def dump(path,data):
    path.write_text(json.dumps(data,indent=2)+"\n")
check(torch.cuda.is_available(),"CUDA unavailable")
assets=Path("resources/p1a_dec13")
weights=assets/"assets/darkmyter/yolov8l-football-players.pt"
check(sha(weights)=="232b4aef4267ff84ae0880e17b9a71dd6cdbe6249efc8563d44c9d748456f439","Unexpected football weights")
# Load only the four verified tracker modules. Preserve the downloaded archive.
hashes={"basetrack":"c938afcf7c516bba4a77155c2499fcae6f926df7a2faa6f73a4be1b073f9bb2d",
"byte_tracker":"7cecdcdd7998103969a4ba1772f4c9fb5560fd5eef05ca03e0d2df28346ca50b",
"kalman_filter":"9842d0dd9957c97e312d42e5789441add55082066d87cc051ac768143a46eb39",
"matching":"2f54bf0c183f577087391901562ae2bcd3c01633a3e077bd5d4168fafbd899a6"}
lib=out/"yolox/tracker"
lib.mkdir(parents=True,exist_ok=True)
for d in (lib,lib.parent):(d/"__init__.py").touch()
with zipfile.ZipFile(assets/"sources/ByteTrack.zip") as z:
    for name,h in hashes.items():
        raw=z.read(next(k for k in z.namelist() if k.endswith("/yolox/tracker/"+name+".py")))
        check(hashlib.sha256(raw).hexdigest()==h,"ByteTrack source mismatch "+name)
        code=re.sub(r"np\.float\b","float",raw.decode())
        code=code.replace("from cython_bbox import bbox_overlaps as bbox_ious","from .overlap import bbox_ious")
        (lib/(name+".py")).write_text(code)
# Inclusive pixel coordinates for ByteTrack, continuous coordinates for notebook reassignment.
(lib/"overlap.py").write_text("""import numpy as np
def bbox_ious(a,b,pad=1.0):
    lo=np.maximum(a[:,None,:2],b[None,:,:2])
    hi=np.minimum(a[:,None,2:],b[None,:,2:])
    overlap=np.maximum(hi-lo+pad,0).prod(axis=2)
    aa=np.maximum(a[:,2:]-a[:,:2]+pad,0).prod(axis=1)
    ab=np.maximum(b[:,2:]-b[:,:2]+pad,0).prod(axis=1)
    return overlap/np.maximum(aa[:,None]+ab[None,:]-overlap,1e-12)
""")
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracker.basetrack import BaseTrack
from yolox.tracker.overlap import bbox_ious
args=SimpleNamespace(track_thresh=.25,track_buffer=30,match_thresh=.8,aspect_ratio_thresh=3.,min_box_area=1.,mot20=False)
def make_dark(shape):
    model=YOLO(str(weights))
    names={str(v).lower().strip():int(k) for k,v in model.names.items()}
    print("Model classes",names)
    check(all(k in names for k in ["player","goalkeeper","referee","ball"]),"Review checkpoint class list")
    people={names[k] for k in ("player","goalkeeper","referee")}
    def detect(im,size=640):return model.predict(im,imgsz=size,device=0,verbose=False,conf=.25,iou=.7)[0].boxes.data.cpu().numpy()
    for _ in range(5):detect(np.zeros(shape,np.uint8))
    BaseTrack._count=0
    tracker=BYTETracker(args,frame_rate=25)
    torch.cuda.synchronize()
    index=0
    detect_next=False
    detect_high=False
    def infer(image,reset=False,allow_high=True):
        nonlocal detect_next,detect_high
        nonlocal index,tracker
        if reset:
            tracker=BYTETracker(args,frame_rate=25)
        detect_high=bool(allow_high and detect_next and not reset)
        boxes=detect(image,960 if detect_high else 640)
        infer.high=detect_high
        found={}
        if len(boxes):
            arr=boxes[:,:5].astype(float)
            arr[:,:4]=np.trunc(arr[:,:4])
            active=tracker.update(arr,image.shape,image.shape)
            if active:
                matrix=bbox_ious(np.asarray([obj.tlbr for obj in active]),arr[:,:4],0)
                for i,j in enumerate(matrix.argmax(axis=1)):
                    if matrix[i,j]>0:found[j]=int(active[i].track_id)
        tracks=[[tid,*boxes[j,:5].tolist(),int(boxes[j,5])] for j,tid in found.items() if int(boxes[j,5]) in people]
        torch.cuda.synchronize()
        index+=1
        detect_next=len(tracks)<4
        return tracks
    return infer


