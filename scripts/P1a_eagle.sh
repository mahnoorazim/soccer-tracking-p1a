#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/eagle_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1a. Five development clips. Paced image boxes and separate offline raw pitch coordinates."""
import csv, gc, hashlib, json, os, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
from statistics import mean
from importlib.metadata import version

root=Path.cwd()
out=Path(__file__).resolve().parent
engine=out/"engine"
assets=root/"resources/p1a_dec13"
names=["SNMOT-"+x for x in ("071","112","076","105","067")]
source_digests={
  "uv.lock": "796657dd25590163b77a219c5590b757cac3c74da60b1154380a4cdfc8dc3cb8",
  "pyproject.toml": "2568a1a5169bffe1cd6f094cac41c490f92b31f53dd400a7260ef5610be449e4",
  "README.md": "8ce00c28a0360551a6b1cd23989d81b3bf2bcfb4dce339fb900a842d03c42eea",
  "eagle/utils/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "eagle/utils/pitch.py": "9502dcd9615206c8ba12f23e195d980147b01f440e117c5300eb5fcb746bc867",
  "eagle/models/__init__.py": "9a4d485039610b4a41c46b78a8e401c5ac158ce3b40b2d78eda8b0cce49dd46d",
  "eagle/models/coordinate_model.py": "fcb81b0b1b92e74e85961b2ff753078282c980eff6f10619b87cb9891d42e627",
  "eagle/models/keypoint_hrnet.py": "30140b04c711a277c86b536cca45cc451addadba3fc418eb9148d22a4b46161c"
}
weight_digests={
    "detector_large_hd.pt":"f4e8eff1d10abcc19019f9ac0c57b84d9fea3630224e068a36779d906b972e7c",
    "keypoints_main.pth":"78de47ee87e2537732cb54710dd61cea6a935abfece5013d1c279a282515dba1"}
reid_digest="6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99"
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024**2),b""):
            h.update(chunk)
    return h.hexdigest()
def read(p):
    return json.loads(p.read_text())
def write(p,data):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,default=float)+"\n")
    tmp.replace(p)
def unpack(archive,rel,dest,expected):
    if dest.is_file() and digest(dest)==expected:
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    members=[n for n in archive.namelist() if n==rel or n.endswith("/"+rel)]
    if len(members)!=1:
        raise ValueError(f"Missing or ambiguous {rel} in {archive.filename}")
    tmp=dest.with_suffix(".part")
    with archive.open(members[0]) as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src,dst)
    if digest(tmp)!=expected:
        raise ValueError(f"Unexpected version of {rel} in {archive.filename}")
    tmp.replace(dest)

if len(sys.argv)==1:
    print("Eagle setup |",out)
    if not shutil.which("uv"):
        raise RuntimeError("uv missing from PATH")
    if not (out/"prior.json").exists():
        choices=[p for p in (root/"results").glob("darkmyter*")
                 if all((p/f).is_file() for f in ("summary.csv","settings.json"))]
        if not choices:
            raise FileNotFoundError("No completed Darkmyter run with summary.csv and settings.json")
        write(out/"prior.json",str(max(choices,key=lambda p:(p/"summary.csv").stat().st_mtime)))
    prior=Path(read(out/"prior.json"))
    print("Previous comparison",prior)
    settings=read(prior/"settings.json")
    clips=settings["clips"]
    if len(clips)!=5 or {v["clip"] for v in clips}!=set(names):
        raise ValueError("Different clip set in prior run")
    for info in clips:
        gt=root/"data/tracking/train"/info["clip"]/"gt/gt.txt"
        if digest(gt)!=info["gt_sha256"]:
            raise ValueError(f"Changed ground truth {gt}")
    for file in ("paced_tracking.py","score_tracking.py"):
        parent=prior if (prior/file).exists() else root/"src"
        shutil.copyfile(parent/file,out/file)
    engine.mkdir(exist_ok=True)
    print("Checking Eagle source and detector/keypoint weights")
    with zipfile.ZipFile(assets/"sources/Eagle.zip") as z:
        for rel,h in source_digests.items():
            unpack(z,rel,engine/rel,h)
    with zipfile.ZipFile(assets/"assets/eagle/weights.zip") as z:
        for file,h in weight_digests.items():
            unpack(z,"weights/"+file,engine/"eagle/models/weights"/file,h)
    reid=engine/"osnet_x0_25_msmt17.pt"
    if not reid.is_file() or digest(reid)!=reid_digest:
        print("Fetching and checking BoxMOT OSNet weights (3 MB)")
        tmp=reid.with_suffix(".part")
        for url in ("https://drive.usercontent.google.com/download?id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF&export=download&confirm=t",
                    "https://drive.google.com/uc?export=download&id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF"):
            status=subprocess.run(["curl","-fsSL","--retry","2","--max-time","100",url,"-o",str(tmp)])
            if status.returncode==0 and digest(tmp)==reid_digest:
                tmp.replace(reid)
                break
        else:
            raise RuntimeError("Could not fetch verified OSNet weights")
    env=os.environ.copy()
    for key in ("VIRTUAL_ENV","UV_PROJECT_ENVIRONMENT","PYTHONPATH","PYTHONHOME"):
        env.pop(key,None)
    env.update(NO_ALBUMENTATIONS_UPDATE="1",YOLO_AUTOINSTALL="false",UV_HTTP_TIMEOUT="300",
               YOLO_CONFIG_DIR=str(engine/"yolo_config"),PYTHONUNBUFFERED="1")
    print("Installing isolated Eagle environment from uv.lock. CUDA packages may take several minutes.")
    with subprocess.Popen(["uv","sync","--frozen","--python","3.13"],cwd=engine,env=env) as job:
        start=time.monotonic()
        try:
            while True:
                try:
                    rc=job.wait(timeout=45)
                    break
                except subprocess.TimeoutExpired:
                    print("Environment setup running | elapsed",round(time.monotonic()-start),"seconds")
        except BaseException:
            job.terminate()
            raise
        if rc:
            raise RuntimeError(f"uv sync failed with exit code {rc}")
    python=str(engine/".venv/bin/python")
    os.execve(python,[python,"-u",str(out/"run.py"),"run"],env)

import numpy as np
import torch, cv2
import paced_tracking as paced
sys.path.insert(0,str(engine))
from eagle.models import CoordinateModel
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable for Eagle")
prior=Path(read(out/"prior.json"))
clips=read(prior/"settings.json")["clips"]
with (prior/"summary.csv").open() as f:
    previous=list(csv.DictReader(f))
if not previous or not any(r["run"]=="darkmyter" for r in previous):
    raise ValueError("Check prior comparison summary")
inputs={c["clip"]:paced.source(c["clip"]) for c in clips}
if any(len(files)!=750 for files,shape in inputs.values()):
    raise ValueError("Expected five clips of 750 frames each")
write(out/"settings.json",dict(clips=clips,prior=str(prior),gpu=torch.cuda.get_device_name(),
    versions={k:version(k) for k in ("torch","boxmot","ultralytics","numpy","opencv-python")},
    commit="4370f89d72249065ce243e0588180d33e0314ca4",fps=25,stride=1,deadline_ms=2000,
    setup="Fresh CoordinateModel per clip and stage, five blank detector warmups, no tracker warmup",
    scoring="Paced Player + Goalkeeper outputs against all people including referees. Raw fallback IDs retained.",
    offline="Raw get_coordinates only. num_homography=1 and num_keypoint_detection=3. No team postprocessing.",
    hashes={**source_digests,**weight_digests,"osnet":reid_digest,**{file:digest(out/file)
      for file in ("paced_tracking.py","score_tracking.py","run.py")}}))
print("GPU",torch.cuda.get_device_name(),"| Eagle on 5 clips | 2 stages")
for d in ("full","deadline","offline"):
    (out/d).mkdir(exist_ok=True)
def fresh(shape):
    gc.collect()
    torch.cuda.empty_cache()
    os.chdir(engine)
    try:
        model=CoordinateModel()
    finally:
        os.chdir(root)
    blank=np.zeros(shape,dtype=np.uint8)
    for _ in range(5):
        model.detector_model.predict(blank,device=0,conf=0.15,verbose=False)
    torch.cuda.synchronize()
    return model

def image(p):
    im=cv2.imread(str(p))
    if im is None:
        raise ValueError(f"Cannot read {p}")
    return im
def people(result):
    for role in ("Player","Goalkeeper"):
        yield from result.get(role,{}).items()
def score(p):
    subprocess.run(["uv","run","--python","3.12",str(out/"score_tracking.py"),str(p),"--stride","1"],
                   check=True,stdout=subprocess.DEVNULL,cwd=root)
    return read(p.with_suffix(".stride1.metrics.json"))
@torch.no_grad()
def boxes(c,files,shape):
    path=out/(c+".jsonl")
    timings=out/(c+".times.json")
    if not timings.exists():
        model=fresh(shape)
        count=0
        def infer(p):
            nonlocal count
            tracks=[]
            for tid,obj in people(model.detect_objects(image(p))):
                x,y,r,b=map(int,obj["BBox"])
                if r>x and b>y:
                    tracks.append([int(tid),x,y,r,b,float(obj["Confidence"])])
            torch.cuda.synchronize()
            count+=1
            if count%250==0:
                print(c,"paced",count,"/",len(files))
            return tracks
        with path.open("w") as stream:
            rows=paced.replay(files,1,infer,stream)
        del model
        write(timings,rows)
        paced.save(out/(c+".timing.csv"),rows)
    else:
        rows=read(timings)
    full=out/"full"/(c+".txt")
    deadline=out/"deadline"/(c+".txt")
    with path.open() as data,full.open("w") as f,deadline.open("w") as g:
        a,b=csv.writer(f),csv.writer(g)
        for i,(line,t) in enumerate(zip(data,rows,strict=True),1):
            rec=json.loads(line)
            if i!=t["frame"] or i!=rec["frame"]:
                raise RuntimeError("Misaligned timing")
            for tid,x,y,r,bot,conf in rec["tracks_id_x1_y1_x2_y2_conf"]:
                mot=[i,tid,f"{x:.2f}",f"{y:.2f}",f"{r-x:.2f}",f"{bot-y:.2f}",f"{conf:.4f}",-1,-1,-1]
                a.writerow(mot)
                if t["latency_ms"]<=2000:
                    b.writerow(mot)
    n=len(rows)
    if n!=len(files):
        raise ValueError("Incomplete timing")
    lag=np.array([r["latency_ms"] for r in rows])
    late=int((lag>2000).sum())
    q=score(full)
    live=score(deadline) if late else q
    return dict(clip=c,HOTA=q["HOTA"],IDF1=q["IDF1"],HOTA_2s=live["HOTA"],IDF1_2s=live["IDF1"],
        rate=n/max(n/25,rows[-1]["output_s"]),p95_ms=float(np.percentile(lag,95)),DetA=q["DetA"],
        AssA=q["AssA"],precision=q["Precision (%)"],recall=q["Recall (%)"],max_ms=float(max(lag)),
        late=late,frames=n,nonempty=sum(t["people"]>0 for t in rows),switches=q["ID switches"])

print("BoxMOT may label existing ReID weights as ERROR. Look for Loaded pretrained weights afterwards.")
print("Stage 1/2 | paced image boxes, 25 FPS")
metrics=[]
for c,(files,shape) in inputs.items():
    print("Starting",c)
    checkpoint=out/"full"/(c+".done.json")
    if not checkpoint.exists():
        write(checkpoint,boxes(c,files,shape))
    row=read(checkpoint)
    metrics.append(row)
    paced.save(out/"per_clip.csv",metrics)
    print(c,"HOTA",row["HOTA"],"IDF1",row["IDF1"],"late",row["late"])
new={"run":"eagle_boxes"}
for k in metrics[0]:
    if k=="clip":
        continue
    vals=[m[k] for m in metrics]
    new[k]=sum(vals) if k in ("late","frames","nonempty","switches") else round((max if k=="max_ms" else mean)(vals),3)
paced.save(out/"summary.csv",previous+[new])
print("Paced comparison saved",new)

@torch.no_grad()
def offline(c,files,shape):
    model=fresh(shape)
    count=0
    detect=model.detect_objects
    def progress(im):
        nonlocal count
        result=detect(im)
        count+=1
        if count%250==0:
            print(c,"offline",count,"/",len(files))
        return result
    model.detect_objects=progress
    start=time.perf_counter()
    frames=[image(p) for p in files]
    print(c,"offline frames decoded, estimating pitch coordinates")
    try:
        coords=model.get_coordinates(frames,25,num_homography=1,num_keypoint_detection=3,verbose=False)
        torch.cuda.synchronize()
    finally:
        del model.detect_objects
    if set(coords)!=set(range(len(files))):
        raise ValueError(f"{c} returned {len(coords)} frame keys for {len(files)} frames")
    write(out/"offline"/(c+".raw.json"),coords)
    elapsed=time.perf_counter()-start
    counts=[]
    for fr in coords.values():
        pts=[v.get("Transformed_Coordinates") for tid,v in people(fr["Coordinates"])]
        counts.append(sum(p is not None and bool(np.isfinite(p).all()) for p in pts))
    return dict(clip=c,frames=len(files),seconds=round(elapsed,3),offline_fps=round(len(files)/elapsed,3),
                frames_with_pitch_people=sum(n>0 for n in counts),positions=sum(counts))
print("Stage 2/2 | offline coordinate extraction, including JPEG decode and JSON save")
offline_rows=[]
failed=[]
for c,(files,shape) in inputs.items():
    print("Offline",c)
    checkpoint=out/"offline"/(c+".done.json")
    try:
        if not checkpoint.exists():
            write(checkpoint,offline(c,files,shape))
        row=read(checkpoint)
        offline_rows.append(row)
        paced.save(out/"offline.csv",offline_rows)
        print(row)
    except Exception as exc:
        traceback.print_exc()
        failed.append([c,type(exc).__name__,str(exc)[:150]])
    gc.collect()
    torch.cuda.empty_cache()
write(out/"offline_failures.json",failed)
print("\n=== EAGLE SUMMARY ===")
print("Paced box scores | common people labels include referees, Eagle outputs players and goalkeepers")
print((out/"summary.csv").read_text().strip())
print("Offline raw pitch extraction | coverage only, no pitch accuracy or live latency claim")
if offline_rows:
    print((out/"offline.csv").read_text().strip())
print("Offline clips completed",len(offline_rows),"/",len(inputs),"| failed",failed)
print("Saved",out)
if failed:
    sys.exit(1)
PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
dest=$(dirname "$0")
exec 9>"$dest/active.lock"
flock -n 9 || { echo "Already running. See $dest/run.log"; exit 1; }
nohup .venv/bin/python -u "$dest/run.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Eagle started with PID $pid"
echo "Check progress later with  tail -n 25 ~/soccer_tracking/$dest/run.log"
echo "Resume after an error with  bash ~/soccer_tracking/$dest/resume.sh"
echo "Ctrl+C stops viewing this log. To stop the experiment itself, use kill $pid while it is running."
tail -n 20 --pid="$pid" -f "$dest/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
