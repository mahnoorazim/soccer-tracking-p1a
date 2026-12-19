#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/hybrid_pitch_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Development diagnostic using the NBJW models from the completed TrackLab pilot."""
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

def project_error(mat,pairs):
    if mat is None or not pairs:return None
    ref=np.asarray(pairs,float)
    xy1=np.column_stack((ref[:,:2],np.ones(len(ref)))) @ mat.T
    if (np.abs(xy1[:,2])<1e-10).any():return None
    err=np.linalg.norm(xy1[:,:2]/xy1[:,2:]-ref[:,2:],axis=1)
    return float(np.median(err)) if np.isfinite(err).all() else None

def valid(H):
    return H is not None and np.isfinite(H).all() and abs(H[2,2])>1e-10 and np.linalg.matrix_rank(H)==3

def compose(H,T):
    if H is None or T is None:return None
    F=H@T
    return F/F[2,2] if valid(F) else None

def motion(a,b,S,Sinv):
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

def smooth(old,new,w,h):
    if old is None:return new
    q=np.float32([[.2,.35],[.8,.35],[.8,.85],[.2,.85]])*np.float32([w,h])
    a,b=[cv2.perspectiveTransform(q[None],H)[0] for H in [old,new]]
    # Blend projected locations only when both estimates agree to within 3 metres.
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.max(np.linalg.norm(a-b,axis=1))>3:return new
    F=cv2.getPerspectiveTransform(q,np.float32(.35*a+.65*b))
    return F if valid(F) else new

def task(im,compute):
    t=clock()
    H,n=compute(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    return H,n,(clock()-t)*1000

def stream(step,files,pool,compute):
    name="every_"+str(step)
    dest=out/(name+".jsonl")
    if dest.exists():
        rows=[json.loads(x) for x in dest.read_text().splitlines()]
        check(len(rows)==len(files),"Incomplete checkpoint")
        print("Reusing",name)
        return rows
    print("Starting",name,"| 25 Hz input")
    rows=[]
    transforms=deque(maxlen=50)
    prev=None
    hold=flow=filt=None
    src=held_src=-1
    job=None
    anchor=-1
    cv2.setRNGSeed(42)
    with (out/(name+".maps")).open("w") as log:
        beginning=clock()
        for i,f in enumerate(files):
            due=beginning+i/25
            pause=due-clock()
            if pause>0:time.sleep(pause)
            begin=clock()
            im=cv2.imread(str(f))
            check(im is not None,"Bad image "+str(f))
            h,w=im.shape[:2]
            if i==0:
                size=[w,h]
                S=np.diag([640/w,360/h,1.])
                Sinv=np.linalg.inv(S)
            check(size==[w,h],"Resolution changed")
            decoded=clock()
            grey=cv2.cvtColor(cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            T=None if prev is None else motion(prev,grey,S,Sinv)
            prev=grey
            transforms.append((i,T))
            flow=compose(flow,T)
            filt=compose(filt,T)
            if flow is None or i-src>50:
                flow=filt=None
                src=-1
            if i-held_src>50:
                hold=None
                held_src=-1
            moved=clock()
            applied=0
            finished=0
            cost=None
            age=None
            if job is not None and job.done():
                H,n,cost=job.result()
                job=None
                finished=1
                age=i-anchor
                if valid(H) and age<=50:
                    hold=H
                    held_src=anchor
                    # Transport the older prediction through all intervening frames.
                    fresh=H
                    for j,U in transforms:
                        if j>anchor:fresh=compose(fresh,U)
                    if fresh is not None:
                        filt=smooth(filt,fresh,w,h)
                        flow=fresh
                        src=anchor
                        applied=1
            request=int(i%step==0 and job is None)
            if request:
                anchor=i
                job=pool.submit(task,im,compute)
            record=dict(frame=f.name,size=size,src=src,held_src=held_src,submitted=request,done=finished,
                applied=applied,anchor_ms=cost,ready_after_frames=age,motion_ok=int(T is not None),
                read_ms=1000*(decoded-begin),motion_ms=1000*(moved-decoded),queue_ms=1000*(begin-due))
            for m,H in zip(modes,(hold,flow,filt)):
                record[m]=None if H is None else H.tolist()
            log.write(json.dumps(record,allow_nan=False)+"\n")
            log.flush()
            now=clock()
            record.update(latency_ms=(now-due)*1000,output_s=now-beginning)
            rows.append(record)
            if (i+1)%250==0:print(name,i+1,"/",len(files),"| elapsed",round(now-beginning,2),"s")
    # Never backfill outputs from predictions completed after frame emission.
    if job is not None:job.result()
    tmp=dest.with_suffix(".part")
    with tmp.open("w") as f:
        for r in rows:f.write(json.dumps(r,allow_nan=False)+"\n")
    tmp.replace(dest)
    return rows

def evaluate(labels,files,records):
    data=json.loads(labels.read_text())
    images=sorted(data["images"],key=lambda im:int(Path(im["file_name"]).stem))
    check(len(files)==len(images) and int(data["info"]["frame_rate"])==25,"Frame count or FPS mismatch")
    pairs=defaultdict(list)
    for a in data["annotations"]:
        b,p=a.get("bbox_image"),a.get("bbox_pitch")
        if b and p:
            vals=[b["x"]+b["w"]/2,b["y"]+b["h"],p["x_bottom_middle"],p["y_bottom_middle"]]
            if all(v is not None for v in vals) and np.isfinite(vals).all():
                pairs[str(a["image_id"])].append(vals)
    lines=["=== HYBRID PITCH SUMMARY ===","SNGS-060 | 750 inputs per run | no tracker | annotated feet for scoring only"]
    quality=[]
    for step,rows in records.items():
        check(len(rows)==len(images),"Mismatched frames")
        for i,(im,file,r) in enumerate(zip(images,files,rows)):
            check(r["frame"]==file.name==Path(im["file_name"]).name and r["size"]==[im["width"],im["height"]],"Frame mismatch")
            check(r["src"]<=i and r["held_src"]<=i,"Future prediction")
            pts=pairs[str(im["image_id"])]
            row=dict(step=step,frame=file.name,points=len(pts))
            for m in modes:row[m]=project_error(None if r[m] is None else np.asarray(r[m]),pts)
            quality.append(row)
    csvwrite(out/"per_frame.csv",quality)
    def pct(a,q):return round(float(np.percentile(a,q)),3) if len(a) else "NA"
    def column(rows,k):return np.array([r[k] for r in rows],dtype=float)
    common=np.ones(len(images),bool)
    for step in records:
        rec=[r for r in quality if r["step"]==step]
        for m in modes: common &= np.isfinite(column(rec,m))
    lines.append(f"Scored on all six variants: {int(common.sum())}/{len(images)}")
    stats=[]
    for step,rows in records.items():
        rec=[r for r in quality if r["step"]==step]
        lag=column(rows,"latency_ms")
        times=column(rows,"output_s")
        sec=len(rows)//25
        late=lag>2000
        work=[r["anchor_ms"] for r in rows if r["anchor_ms"] is not None]
        lines.append(f"Every {step} frames | anchors requested {sum(r['submitted'] for r in rows)}, applied {sum(r['applied'] for r in rows)} | motion {sum(r['motion_ok'] for r in rows)}/{len(rows)-1}")
        lines.append(f"Input {len(rows)/max(sec,times[-1]):.3f} Hz | record latency p95/max {pct(lag,95)}/{pct(lag,100)} ms | late records {int(late.sum())} | median motion/anchor {pct(column(rows,'motion_ms'),50)}/{pct(work,50)} ms")
        for m in modes:
            err=column(rec,m)
            good=np.isfinite(err)
            present=np.array([r[m] is not None for r in rows])
            timely=present & ~late
            bins=np.bincount(np.floor(times[timely & (times<sec)]).astype(int),minlength=sec)
            st=dict(step=step,method=m,scored=int(good.sum()),median_m=pct(err[good],50),p95_m=pct(err[good],95),
                common_median_m=pct(err[common],50),within_2m_and_2s=int(((err<=2)&timely).sum()),
                ontime_maps=int(timely.sum()),first_map_ms=pct(1000*times[present][:1],50),
                min_maps_s=int(bins.min()),seconds_ge10=int((bins>=10).sum()))
            stats.append(st)
    csvwrite(out/"summary.csv",stats)
    lines.extend([(out/"summary.csv").read_text().strip(),"All counts out of 750 frames or 30 seconds. Repeated maps can count as outputs.",
        "Timing ends at flushed map records. No player accuracy or end-to-end timing claim.","Saved "+str(out)])
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

def main():
    print("Checking existing pilot and NBJW calibration models")
    base=root/"data/gsr/pilot"/clip
    labels=base/"Labels-GameState.json"
    if not labels.exists():
        choices=list((root/"data").rglob(clip+"/Labels-GameState.json"))
        check(len(choices)==1,"Missing or ambiguous SNGS-060 pilot folder: "+str(choices))
        labels=choices[0]
        base=labels.parent
    paths=[p for p in base.rglob("*.jpg") if p.stem.isdigit()]
    files=sorted(paths,key=lambda x:int(x.stem))
    check([int(f.stem) for f in files]==list(range(1,751)),f"Expected 750 SNGS-060 images, found {len(files)} in {base}")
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
    settings=dict(clip=clip,frames=len(files),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        source=str(sn),label_sha256=checksum(labels),weights=md5,config_sha256=checksum(cfg_file),
        script=checksum(Path(__file__)),keypoint_threshold=.1449,intervals=list(intervals),smooth_weight=.65,max_age_frames=50,fit_pixel_ransac=50,
        timing="25Hz, arrival to flushed map record, simultaneous variants, anchor work in a single GPU thread. No player tracker.",
        metric="Each valid annotated box bottom midpoint against its labelled pitch coordinate. Median within each frame, then across scored frames.")
    path=out/"settings.json"
    if path.exists():check(json.loads(path.read_text())==settings,"Settings changed. Start a fresh run.")
    path.write_text(json.dumps(settings,indent=2))
    print(settings["gpu"],"| reading",base)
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
    with ThreadPoolExecutor(max_workers=1) as pool:
        print("Warming up using blank images")
        for _ in range(4):
            pool.submit(compute,np.zeros((1080,1920,3),np.uint8)).result()
        all_rows={step:stream(step,files,pool,compute) for step in intervals}
    evaluate(labels,files,all_rows)
if __name__=="__main__":main()
PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
d=$(cd "$(dirname "$0")" && pwd)
pilot="$HOME/soccer_tracking/results/tracklab_gsr_8kfyvshr"
py="$pilot/sn/.venv/bin/python"
test -x "$py" || { echo "TrackLab interpreter missing: $py"; exit 1; }
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running in $d"; exit 1; }
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH CONDA_PREFIX
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PATH="$pilot/sn/.venv/bin:$PATH"
nohup "$py" -u "$d/run.py" >> "$d/run.log" 2>&1 < /dev/null &
pid=$!
echo "Hybrid pitch pilot | PID $pid | Ctrl+C stops viewing only"
echo "Check progress with tail -n 22 $d/run.log"
echo "Resume after interruption with bash $d/resume.sh"
tail --pid="$pid" -n 2 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
