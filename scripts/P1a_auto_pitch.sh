#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/auto_pitch_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Development diagnostic using the NBJW models from the completed TrackLab pilot."""
import sys, csv, time, json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
root=Path.cwd()
out=Path(__file__).resolve().parent
sn=root/"results/tracklab_gsr_8kfyvshr/sn"
sys.path.insert(0,str(sn/"plugins/calibration"))
from nbjw_calib.utils.utils_calib import FramebyFrameCalib
clip="SNGS-060"
modes=("keypoints","keypoints_lines")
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
    rows=[]
    for i,(im,file) in enumerate(zip(images,files)):
        check(file.name==Path(im["file_name"]).name,"Image order mismatch")
        pts=pairs[str(im["image_id"])]
        row=dict(frame=file.name,points=len(pts))
        for m in modes:
            r=records[m][i]
            check(r["frame"]==file.name and [im["width"],im["height"]]==r["size"],"Dimensions or frame mismatch")
            H=None if r["H"] is None else np.asarray(r["H"])
            row[m+"_m"]=project_error(H,pts)
            row[m+"_ms"]=r["calib_ms"]
        rows.append(row)
    csvwrite(out/"errors.csv",rows)
    ok=np.array([r["points"]>0 for r in rows])
    check(ok.any(),"No annotated foot points")
    errs={m:np.array([r[m+"_m"] for r in rows],float) for m in modes}
    both=np.isfinite(errs[modes[0]])&np.isfinite(errs[modes[1]])
    def p(a,q):return round(float(np.percentile(a,q)),3) if len(a) else "NA"
    lines=["=== AUTO PITCH SUMMARY ===",f"{clip} | {len(rows)} frames | {ok.sum()} with reference points | {both.sum()} scored by both",
           "Errors in metres are frame medians using annotated box feet. No labels in map fitting.",
           "mode,maps,scored,median_m,p95_m,frames_median_le2m,common_median_m,read_p50_ms,calibration_p50_ms,calibration_p95_ms"]
    for m in modes:
        e=errs[m]
        valid=e[np.isfinite(e)]
        times=[v["calib_ms"] for v in records[m]]
        reads=[v["read_ms"] for v in records[m]]
        maps=sum(r["H"] is not None for r in records[m])
        lines.append(",".join(map(str,[m,maps,len(valid),p(valid,50),p(valid,95),int((e<=2).sum()),p(e[both],50),p(reads,50),p(times,50),p(times,95)])))
    for i in range(0,len(rows),250):
        sl=slice(i,i+250)
        mask=both[sl]
        lines.append(f"Frames {i+1}-{min(i+250,len(rows))} | paired {mask.sum()} | median m "+str({m:p(errs[m][sl][mask],50) for m in modes}))
    lines+=["Unpaced calibration only. Fresh estimates, no smoothing or reuse. Missing maps do not count as hits.","Saved "+str(out)]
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
    from nbjw_calib.model.cls_hrnet_l import get_cls_net as line_net
    from nbjw_calib.utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool as getkp,
        get_keypoints_from_heatmap_batch_maxpool_l as getln, complete_keypoints, coords_to_dict)
    check(torch.cuda.is_available(),"CUDA unavailable in TrackLab environment")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    cfg_file=sn/"sn_gamestate/configs/modules/pitch/nbjw_calib.yaml"
    cfg=yaml.safe_load(cfg_file.read_text())
    folder=root/"resources/p1a_dec13/assets/calibration"
    md5={"SV_kp":"322d4a6c82d2966ea88b69963ba85f07","SV_lines":"8bab28ca07ef2d6cefed9deae4be0989"}
    for name,dig in md5.items():
        check(checksum(folder/name,"md5")==dig,"Unexpected weights for "+name)
    settings=dict(clip=clip,frames=len(files),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        source=str(sn),label_sha256=checksum(labels),weights=md5,config_sha256=checksum(cfg_file),
        script=checksum(Path(__file__)),keypoint_threshold=.1449,line_threshold=.2983,fit_pixel_ransac=50,
        timing="Decode separate. Calibration includes RGB resize, device transfer, inference, heatmap decoding and map fit. No pacing, tracking, scoring or logging.",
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
    lnet=load_model(line_net,"cfg_l","SV_lines")
    resize=T.Compose([T.Resize((540,960)),T.ToTensor()])
    @torch.no_grad()
    def compute(rgb,use_lines):
        x=resize(Image.fromarray(rgb)).unsqueeze(0).cuda()
        peaks=getkp(kpnet(x)[:,:-1,:,:])
        pts=coords_to_dict(peaks,threshold=.1449)
        if use_lines:
            lines=coords_to_dict(getln(lnet(x)[:,:-1,:,:]),threshold=.2983)
        else:
            lines=[{}]
        kpts=complete_keypoints(pts,lines,w=960,h=540,normalize=True)[0]
        H=fit(kpts,rgb.shape[1],rgb.shape[0])
        torch.cuda.synchronize()
        return H,len(kpts)
    records={}
    for m in modes:
        dest=out/(m+".jsonl")
        if dest.exists():
            records[m]=[json.loads(l) for l in dest.read_text().splitlines()]
            check(len(records[m])==len(files),"Incomplete saved mode")
            print("Reusing",m)
            continue
        print("Starting",m,"| warming up on blank frames")
        use_lines=m==modes[1]
        for _ in range(4):compute(np.zeros((1080,1920,3),np.uint8),use_lines)
        start=clock()
        tmp=dest.with_suffix(".part")
        records[m]=[]
        with tmp.open("w") as log:
            for i,f in enumerate(files,1):
                t0=clock()
                im=cv2.imread(str(f))
                check(im is not None,"Cannot decode "+str(f))
                rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
                t1=clock()
                H,npts=compute(rgb,use_lines)
                t2=clock()
                r=dict(frame=f.name,size=[im.shape[1],im.shape[0]],points=npts,H=None if H is None else H.tolist(),
                       read_ms=(t1-t0)*1000,calib_ms=(t2-t1)*1000)
                records[m].append(r)
                log.write(json.dumps(r,allow_nan=False)+"\n")
                if i==1 or i%100==0 or i==len(files):
                    log.flush()
                    print(m,i,"/",len(files),"| elapsed",round(clock()-start,1),"s")
        tmp.replace(dest)
    evaluate(labels,files,records)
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
echo "Automatic pitch pilot | PID $pid | Ctrl+C stops viewing only"
echo "Check progress with tail -n 18 $d/run.log"
echo "Resume after interruption with bash $d/resume.sh"
tail --pid="$pid" -n 2 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
