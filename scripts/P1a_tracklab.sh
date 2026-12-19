#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/tracklab_gsr_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Offline TrackLab/GSR validation pilot. Use the saved resources, no training or upload."""
import hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path
from importlib.metadata import version
out=Path(__file__).resolve().parent
base=out.parents[1]
res=base/"resources/p1a_dec13"
sn=out/"sn"
data=out/"data/SoccerNetGS"
def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)
def save(path,obj):
    t=path.with_suffix(".tmp")
    t.write_text(json.dumps(obj,indent=2,default=str)+"\n")
    t.replace(path)
def sha(path,method="sha256"):
    h=hashlib.new(method)
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()
def extract(archive,target,rev):
    with zipfile.ZipFile(archive) as z:
        require(z.comment.decode()==rev or all(n.split("/")[0].endswith("-"+rev) for n in z.namelist()),"Unexpected commit in "+str(archive))
        for member in z.infolist():
            parts=Path(member.filename).parts[1:]
            if not parts or member.is_dir() or parts[0] in ("images","examples_predictions"):
                continue
            require(".." not in parts and not Path(member.filename).is_absolute(),"Bad member")
            p=target.joinpath(*parts)
            p.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src,p.open("wb") as dst:
                shutil.copyfileobj(src,dst)
def fetch(dest,url,expected):
    if dest.exists() and sha(dest)==expected:
        return
    t=dest.with_suffix(".part")
    subprocess.run(["curl","-fsSL","--retry","3","--max-time","450",url,"-o",str(t)],check=True)
    require(sha(t)==expected,"Checksum mismatch for "+dest.name)
    t.replace(dest)
def link(src,dest):
    require(src.is_file(),"Missing "+str(src))
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        dest.symlink_to(src)
    require(dest.resolve()==src.resolve(),"Unexpected existing model "+str(dest))
def stage_data():
    archive=res/"data/SN-GSR-2024/valid.zip"
    if not archive.is_file():
        _,size,expected=json.loads((res/"sources.json").read_text())["datasets"]["SN-GSR-2024/valid.zip"]
        archive=next((a for a in (base/"data").rglob("valid.zip") if a.stat().st_size==size and sha(a)==expected),None)
        require(archive is not None,"Could not locate SN-GSR-2024/valid.zip")
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        options=sorted((Path(p).parent.name,p) for p in names if re.search(r"(?:^|/)SNGS-\d+/Labels-GameState\.json$",p) and Path(p).parent.name!="SNGS-060")
        require(options,"Missing validation labels in "+str(archive))
        clip,key=options[0]
        labels=z.read(key)
        meta=json.loads(labels)
        info=meta["info"]
        images=meta["images"]
        folder=info.get("im_dir","img1")
        require(folder=="img1" and info["name"]==clip and int(info["frame_rate"])==25,"Unexpected image layout")
        frames=int(info["seq_length"])
        require(len(images)==frames==750,"Expected a complete 750-frame clip")
        scored=sum(all(im[k] for k in ("has_labeled_pitch","has_labeled_camera","has_labeled_person")) for im in images)
        require(scored>0,"No labeled frames for GS-HOTA")
        files={im["file_name"] for im in images}
        require(files=={f"{i:06d}.jpg" for i in range(1,frames+1)},"Unexpected frame names")
        dest=data/"valid"/clip
        (dest/folder).mkdir(exist_ok=True,parents=True)
        (dest/"Labels-GameState.json").write_bytes(labels)
        for name in sorted(files):
            item=str(Path(key).parent/folder/name)
            buf=z.read(item)
            (dest/folder/name).write_bytes(buf)
        details=dict(clip=clip,game_id=info.get("game_id"),frames=frames,eligible=scored,
            label_version=info.get("version","unknown"),split="valid",archive=str(archive),
            labels_sha256=hashlib.sha256(labels).hexdigest(),
            selection="First validation sequence by name excluding prior pilot SNGS-060")
        save(out/"clip.json",details)
        print("Validation input",details)
        return clip

def setup():
    print("TrackLab | offline GSR pilot |",out)
    if (out/"summary.json").is_file():
        print((out/"summary.json").read_text())
        return
    env=os.environ.copy()
    for k in ("VIRTUAL_ENV","PYTHONPATH","PYTHONHOME","UV_PROJECT_ENVIRONMENT","UV_PYTHON","CONDA_PREFIX"):
        env.pop(k,None)
    env.update(UV_HTTP_TIMEOUT="480",UV_LINK_MODE="copy",PYTHONUNBUFFERED="1",HYDRA_FULL_ERROR="1",
               YOLO_AUTOINSTALL="false",YOLO_CONFIG_DIR=str(out/"yolo"),TORCH_HOME=str(out/"torch"),
               WANDB_MODE="disabled",MPLBACKEND="Agg",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
               MKL_NUM_THREADS="2",TOKENIZERS_PARALLELISM="false")
    print("1/4 | Preparing one full validation clip and local checkpoints")
    clip=stage_data()
    extract(res/"sources/GSR.zip",sn,"1c958345067218297d221e45e1a6405f975f83e0")
    require(sha(sn/"uv.lock")=="9141f2b2ccc7e2a0d02b9d0ac505e9c9da7fc362e223c2eef6a64001f0e65a4f","Unexpected GSR lock file")
    manifest=json.loads((res/"sources.json").read_text())
    n=0
    for name,(_,algorithm,expected) in manifest["assets"].items():
        if not name.startswith(("reid/","ocr/","calibration/","yolo/")):
            continue
        src=res/"assets"/name
        require(sha(src,algorithm)==expected,"Model mismatch "+name)
        if name.startswith("ocr/"):
            for cache in ("hub/checkpoints","checkpoints"):
                link(src,out/"torch"/cache/src.name)
        else:
            link(src,sn/"pretrained_models"/name)
        n+=1
    require(n>=7,"Expected seven or more checkpoints")
    print("2/4 | Checking ReID revision and the prebuilt CUDA extension")
    extract(res/"sources/prtreid.zip",out/"prt","30617a75967e84d5d516959c4b84cbeea6f56493")
    rev="02570d5c893977685de7a547a58c0aa87fa4788c"
    fetch(out/"bp.zip","https://codeload.github.com/VlSomers/bpbreid/zip/"+rev,"d50b6f83e23b4dad69b8653648af5d43e53b4298c06dc55b2fc4f8cfba4fef89")
    extract(out/"bp.zip",out/"bp",rev)
    mm="mmcv-2.0.1-cp39-cp39-manylinux1_x86_64.whl"
    fetch(out/mm,"https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/"+mm,"7265c47f196d627bf78363b8114adfad60a0178f803c4075ee70bf5d32aba07e")
    print("3/4 | Isolated Python 3.9 environment, first install may take several minutes")
    def cmd(*args):
        subprocess.run(list(map(str,args)),cwd=sn,env=env,check=True)
    py=sn/".venv/bin/python"
    if not py.exists():
        cmd("uv","venv","--python","3.9",".venv")
    cmd("uv","export","--frozen","--no-dev","--no-hashes","--no-emit-project","--no-emit-package","tracklab-calibration",
        "--no-emit-package","torchreid","--no-emit-package","prtreid","--quiet","-o","requirements.txt")
    pip=["uv","pip","install","--python",py,"--no-deps"]
    cmd(*pip,"-r","requirements.txt","mmengine==0.10.7","addict==2.4.0","termcolor==2.5.0","wheel==0.45.1")
    cmd(*pip,"--no-build-isolation",out/mm,"-e",".","-e","plugins/calibration")
    try:
        cmd(*pip,"--no-build-isolation",out/"bp",out/"prt")
        cmd("uv","pip","check","--python",py)
    except subprocess.CalledProcessError:
        print("Using local ReID sources without optional compiled rank evaluator")
        env["PYTHONPATH"]=str(out/"bp")+os.pathsep+str(out/"prt")
    env["PATH"]=str(py.parent)+os.pathsep+env["PATH"]
    print("4/4 | Starting offline tracking and GS-HOTA evaluation on",clip)
    os.chdir(sn)
    args=[str(py),"-u",str(out/"run.py"),"run","-cn","soccernet","data_dir="+str(out/"data"),
          "dataset.eval_set=valid","dataset.nvid=1","dataset.vids_dict.valid=["+clip+"]",
          "use_rich=false","num_cores=2","visualization.save_videos=false","visualization.cfg.save_videos=false",
          "eval.cfg.eval.USE_PARALLEL=false","eval.cfg.eval.BREAK_ON_ERROR=true","eval.cfg.eval.PLOT_CURVES=false",
          "hydra.run.dir=outputs/pilot_"+str(time.time_ns())]
    save(out/"args.json",args)
    os.execve(str(py),args,env)

def run():
    import torch
    from mmcv.ops import nms
    from tracklab.main import main
    from tracklab.engine import OfflineTrackingEngine
    from tracklab.wrappers import SoccerNetGameState
    from sn_gamestate.reid.prtreid_api import PRTReId
    from sn_gamestate.jersey.mmocr_api import MMOCR
    from sn_gamestate.calibration.nbjw_calib import NBJW_Calib_Keypoints
    require(torch.cuda.is_available(),"No CUDA in the isolated TrackLab environment")
    nms(torch.tensor([[1.,2.,6.,7.]],device="cuda"),torch.ones(1,device="cuda"),0.5)
    torch.cuda.synchronize()
    record=json.loads((out/"clip.json").read_text())
    record.update(gpu=torch.cuda.get_device_name(0),versions={p:version(p) for p in ("torch","tracklab","sn-gamestate","sn-trackeval","mmcv","mmocr")},
                  mode="Offline, whole-clip processing and tracklet voting. No live deadline claim.")
    print(record)
    print("Initializing detector, ReID, camera, tracking and jersey models")
    original=OfflineTrackingEngine.track_dataset
    report=SoccerNetGameState.process_trackeval_results
    def timed(self,*a,**kw):
        require(len(self.video_metadatas)==1 and self.video_metadatas.iloc[0]["name"]==record["clip"],"Unexpected input")
        print("Timing full clip including state writes, excluding setup and scoring")
        torch.cuda.synchronize()
        start=time.perf_counter()
        result=original(self,*a,**kw)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        record.update(seconds=round(elapsed,3),offline_fps=round(record["frames"]/elapsed,3),output_dir=str(Path.cwd()))
        save(out/"timing.json",record)
        print("Offline tracking finished. Running the official evaluator.")
        return result
    def capture(self,results,dataset_config,eval_config):
        require(dataset_config["EVAL_SPACE"]=="pitch" and all(dataset_config[k] for k in
            ("USE_ROLES","USE_TEAMS","USE_JERSEY_NUMBERS")),"Incomplete scoring settings")
        full=report(self,results,dataset_config,eval_config)
        score=float(full["GS-HOTA"]["GS-HOTA"])
        require(0<=score<=100,"Invalid GS-HOTA value")
        record.update(GS_HOTA_percent=score,tolerance_m=dataset_config["EVAL_DIST_TOL"],
                      attributes=["role","team","jersey"],space="pitch")
        save(out/"metrics.json",full)
        return full
    OfflineTrackingEngine.track_dataset=timed
    SoccerNetGameState.process_trackeval_results=capture
    sys.argv.pop(1)
    main()
    require("GS_HOTA_percent" in record and "offline_fps" in record,"Missing GS-HOTA or runtime")
    save(out/"summary.json",record)
    print("\n=== TRACKLAB GSR SUMMARY ===")
    print("Validation",record["clip"],"| game",record["game_id"],"| label version",record["label_version"])
    print("Frames",record["frames"],"| eligible labels",record["eligible"],"| GPU",record["gpu"])
    print("GS-HOTA",record["GS_HOTA_percent"],"% | pitch, roles, teams, jerseys | tolerance (m)",record["tolerance_m"])
    print("Offline runtime",record["seconds"],"s | FPS",record["offline_fps"])
    print("Saved",out)

if __name__=="__main__":
    if len(sys.argv)==1:
        setup()
    else:
        run()
PY
cat > "$dest/watch.py" <<'PY'
import subprocess, os, sys, time, signal
from pathlib import Path
out=Path(__file__).resolve().parent
path=out/"details.log"
def summary():
    return path.read_bytes()[-10000:].decode("utf-8","replace").splitlines()
with path.open("wb") as log:
    proc=subprocess.Popen([sys.executable,"-u",str(out/"run.py")],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
def stop(*args):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
signal.signal(signal.SIGTERM,stop)
start=time.monotonic()
print("Running TrackLab | updates every 30 seconds")
while proc.poll() is None:
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        lines=[s.strip() for s in summary() if s.strip()]
        line=lines[-1] if lines else "Preparing environment"
        print("Running |",round(time.monotonic()-start),"seconds |",line[:160])
lines=summary()
if proc.returncode or not (out/"summary.json").is_file():
    print("=== TRACKLAB STOPPED ===")
    print("\n".join(lines[-22:]))
    print("Details",path)
    sys.exit(1)
print("=== TRACKLAB GSR SUMMARY ===")
print((out/"summary.json").read_text().strip())
print("Saved",out)
PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
dest=$(dirname "$0")
touch "$dest/run.log"
exec 9>"$dest/run.lock"
flock -n 9 || { echo "Already running. See $dest/run.log"; exit 1; }
nohup .venv/bin/python -u "$dest/watch.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "TrackLab started | PID $pid"
echo "Check later with  tail -n 35 ~/soccer_tracking/$dest/run.log"
echo "Retry after failure with  bash ~/soccer_tracking/$dest/resume.sh"
echo "Ctrl+C stops watching only. To stop this run while active use kill $pid"
tail --pid="$pid" -n 2 -f "$dest/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
