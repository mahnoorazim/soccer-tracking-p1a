#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/pitch_diag_XXXXXXXX)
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
import zipfile,copy
src=root/"results/live_motion_L9PTKuWX"
prior=root/"results/team_roles_dev_5OKuRmLy"
names=("saved","kp50","kp10","lines50","lines10")
clock=time.perf_counter
def read(p):return json.loads(p.read_text())
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def save(p,data):
    temp=p.with_suffix(".tmp")
    temp.write_text(json.dumps(data,allow_nan=False))
    temp.replace(p)
def quant(x,k=50):
    a=[v for v in x if v is not None and np.isfinite(v)]
    return round(float(np.percentile(a,k)),3) if a else "NA"
def pct(x,y):return round(100*x/y,2) if y else "NA"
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

def fit(kpts,w,h,limit):
    cam=FramebyFrameCalib(w,h,denormalize=True)
    cam.update(kpts)
    try:
        mat=cam.get_homography_from_ground_plane(use_ransac=limit,inverse=True)
        if mat is not None and np.isfinite(mat).all() and np.linalg.matrix_rank(mat)==3:
            return mat
    except (cv2.error,np.linalg.LinAlgError,FloatingPointError):
        pass
    return None

sha=checksum
def image_reader(z,c,key,label):
    if c=="SNGS-060":
        p=Path(key)
        require(sha(p)==sha(label),"Pilot source changed")
        files=sorted([f for f in p.parent.rglob("*.jpg") if f.stem.isdigit()],key=lambda f:int(f.stem))
        require([int(p.stem) for p in files]==list(range(1,751)),"Unexpected image names")
        return lambda i:cv2.imread(str(files[i]))
    require(hashlib.sha256(z.read(key)).hexdigest()==sha(label),"Archive changed")
    folder=Path(key).parent/"img1"
    return lambda i:cv2.imdecode(np.frombuffer(z.read(str(folder/f"{i+1:06d}.jpg")),np.uint8),cv2.IMREAD_COLOR)

def build():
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
        hs=[]
        for cut in (50,10):
            h=fit(copy.deepcopy(kpts),rgb.shape[1],rgb.shape[0],cut)
            hs.append(None if h is None else h.tolist())
        torch.cuda.synchronize()
        return hs
    for use in (False,True):
        for _ in range(3):compute(np.zeros((1080,1920,3),np.uint8),use)
    return compute,dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),weights=md5,config=sha(cfg_file))

def foot(box):return [(box[0]+box[2])/2.,box[3]]
def project(h,feet):
    if h is None:return None
    a=np.column_stack((np.asarray(feet,float),np.ones(len(feet))))@np.asarray(h,float).T
    if not np.isfinite(a).all() or np.min(np.abs(a[:,2]))<1e-9:return None
    return a[:,:2]/a[:,2:]
def recover(people):
    # Only predicted pixel-to-pitch pairs. Never pass reference landmarks to this fit.
    if len(people)<6:return None
    a=np.asarray([foot(p["box"]) for p in people],float)
    b=np.asarray([p["xy"] for p in people],float)
    try:
        h=cv2.findHomography(a,b,0)[0]
        xy=project(h,a)
        if xy is None or np.max(np.linalg.norm(xy-b,axis=1))>.001:return None
        return h
    except (cv2.error,np.linalg.LinAlgError):return None

def fresh_maps(c,img,compute):
    path=out/(c+"_fresh.json")
    if path.exists():
        print("Reusing",c)
        return read(path)
    fresh={}
    for num,i in enumerate(range(5,750,10),1):
        frame=img(i)
        check(frame is not None and frame.shape==(1080,1920,3),"Bad frame "+str(i))
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        f={}
        for use,tag in [(False,"kp"),(True,"lines")]:
            start=clock()
            f[tag+"50"],f[tag+"10"]=compute(rgb,use)
            f[tag+"_ms"]=round((clock()-start)*1000,3)
        fresh[str(i)]=f
        if num%15==0:print(c,num,"/ 75 sampled frames",flush=True)
    save(path,fresh)
    return fresh

def evaluate(c,label,fresh):
    data=read(label)
    ims=sorted(data["images"],key=lambda im:int(Path(im["file_name"]).stem))
    rr=[json.loads(x) for x in (src/(c+".jsonl")).read_text().splitlines()]
    require(len(ims)==len(rr)==750,"Wrong clip length")
    by=defaultdict(list)
    for a in data["annotations"]:
        att=a.get("attributes") or {}
        b=a.get("bbox_image")
        if a.get("supercategory")!="object" or not b or att.get("role")=="ball":continue
        x,y=b["x"],b["y"]
        p=a.get("bbox_pitch") or {}
        by[str(a["image_id"])].append(dict(box=[x,y,x+b["w"],y+b["h"]],xy=[p.get("x_bottom_middle"),p.get("y_bottom_middle")],
            keep=att.get("role") in ("player","goalkeeper") and att.get("team") in ("left","right")))
    full=[];sample=[];failed=0
    for i,(im,r) in enumerate(zip(ims,rr)):
        require(int(Path(im["file_name"]).stem)==i+1 and r["frame0"]==i,"Frame order changed")
        if not all(im.get(k) for k in ("has_labeled_person","has_labeled_camera","has_labeled_pitch")):continue
        g=by[str(im["image_id"])]
        ps=[p for p in r["tracks"] if p["xy"] is not None]
        if not g or not ps:continue
        sim=core.ious(g,ps)
        pairs=[(g[a],ps[b]) for a,b in zip(*core.match(sim,sim>=.5)) if g[a]["keep"] and None not in g[a]["xy"] and np.isfinite(g[a]["xy"]).all()]
        if not pairs:continue
        h=recover(ps)
        gt=np.array([u["xy"] for u,v in pairs])
        pb=[foot(v["box"]) for u,v in pairs]
        gb=[foot(u["box"]) for u,v in pairs]
        pred=np.array([v["xy"] for u,v in pairs])
        ref=project(h,gb)
        age=i-r["anchor_frame0"] if r.get("anchor_frame0") is not None else -1
        if ref is None:failed+=1
        def dist(v):return [None]*len(gt) if v is None else np.linalg.norm(v-gt,axis=1).tolist()
        direct=dist(pred);annotated=dist(ref)
        for j in range(len(gt)):
            full.append(dict(frame0=i,age=age,pred_m=direct[j],annotated_m=annotated[j],
                box_shift_m=None if ref is None else float(np.linalg.norm(ref[j]-pred[j]))))
        if str(i) not in fresh:continue
        cols={"saved_pred":direct,"saved_ann":annotated}
        for m in names[1:]:
            a=fresh[str(i)][m]
            cols[m+"_pred"]=dist(project(a,pb))
            cols[m+"_ann"]=dist(project(a,gb))
        sample.extend(dict(frame0=i,**{k:v[j] for k,v in cols.items()}) for j in range(len(gt)))
    check(full and sample,c+" no matches")
    csvwrite(out/(c+"_all.csv"),full)
    csvwrite(out/(c+"_pairs.csv"),sample)
    old=next(a for a in csv.DictReader((prior/"diagnosis.csv").read_text().splitlines()) if a["clip"]==c)
    check(quant([x["pred_m"] for x in full])==float(old["median_m"]) and pct(sum(x["pred_m"]<=2 for x in full),len(full))==float(old["within2m_pct"]),c+" baseline mismatch")
    valid=[x for x in full if x["annotated_m"] is not None]
    common=[x for x in sample if all(v is not None for v in x.values())]
    diagnosis=dict(clip=c,matched=len(full),recovered=len(valid),failed_frames=failed,
        saved_m=quant([x["pred_m"] for x in valid]),annotated_m=quant([x["annotated_m"] for x in valid]),
        shift_m=quant([x["box_shift_m"] for x in valid]),saved_le2=pct(sum(x["pred_m"]<=2 for x in valid),len(valid)),
        ann_le2=pct(sum(x["annotated_m"]<=2 for x in valid),len(valid)))
    candidates=[]
    for m in names:
        key=m+"_pred"
        candidates.append(dict(clip=c,method=m,matches=len(sample),usable=sum(x[key] is not None for x in sample),
          common=len(common),common_pred_m=quant([x[key] for x in common]),common_ann_m=quant([x[m+"_ann"] for x in common]),
          common_p95_m=quant([x[key] for x in common],95),
          hit_all_pct=pct(sum(x[key] is not None and x[key]<=2 for x in sample),len(sample))))
    ages=[]
    for lo,hi in ((0,9),(10,19),(20,50)):
        a=[x["annotated_m"] for x in valid if lo<=x["age"]<=hi]
        ages.append(dict(clip=c,age_frames=f"{lo}-{hi}",pairs=len(a),median_m=quant(a)))
    perf=dict(clip=c,**{k:quant([v[k] for v in fresh.values()]) for k in ("kp_ms","lines_ms")})
    return diagnosis,candidates,ages,perf

def main():
    global core
    cfg=read(src/"settings.json")
    require(sha(src/"core.py")==cfg["code"]["core.py"],"Scoring source changed")
    sys.path.insert(0,str(src))
    import core
    clips=cfg["clips"]
    check(sorted(c for c,g,k in clips)==["SNGS-023","SNGS-041","SNGS-060","SNGS-079"],"Unexpected clips")
    print("Loading existing calibration networks for sampled development frames")
    compute,settings=build()
    settings.update(script=sha(Path(__file__)),live=sha(src/"settings.json"),sample="frame0=5,15,...,745",thresholds=[50,10],
      notes="Offline paired diagnostic. Current-frame maps fit without labels. Saved H recovered from predicted box feet and saved positions only, max reconstruction residual 1 mm. Fixed matched observations. Missing maps count as misses in hit_all_pct. Compute includes two fits per network variant.")
    path=out/"settings.json"
    if path.exists():check(read(path)==settings,"Settings changed")
    save(path,settings)
    print(settings["gpu"],"| 4 x 75 frames, keypoints and keypoints plus lines")
    diag=[];cand=[];age=[];cost=[]
    with zipfile.ZipFile(root/"resources/p1a_dec13/data/SN-GSR-2024/valid.zip") as z:
        for c,g,key in clips:
            label=src/(c+"_labels.json")
            img=image_reader(z,c,key,label)
            maps=fresh_maps(c,img,compute)
            d,v,a,t=evaluate(c,label,maps)
            diag.append(d);cand.extend(v);age.extend(a);cost.append(t)
            for f,records in [("diagnosis",diag),("candidates",cand),("age",age),("timing",cost)]:
                csvwrite(out/(f+".csv"),records)
    def table(f):return (out/(f+".csv")).read_text().strip()
    lines=["=== PITCH DIAGNOSIS SUMMARY ===","Saved pipeline | paired positions on reconstructed maps | metres",table("diagnosis"),
      "Sampled pairs | common columns share all maps | hit_all_pct includes missing estimates",table("candidates"),
      "SNGS-023 annotated-foot errors by anchor age (frames, pairs, median m)",
      str([(v["age_frames"],v["pairs"],v["median_m"]) for v in age if v["clip"]=="SNGS-023"]),
      "Median offline compute ms including two fits | keypoints / with lines",
      str([(v["clip"],v["kp_ms"],v["lines_ms"]) for v in cost]),
      "Matched players and keepers only. Fresh same-frame calibration is offline. No live speed claim.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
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
echo "Pitch diagnosis | PID $pid | Ctrl+C stops viewing only"
echo "Check progress with tail -n 38 $d/run.log"
echo "Resume after interruption with bash $d/resume.sh"
tail --pid="$pid" -n 2 -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
