#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
pilot=results/tracklab_gsr_8kfyvshr
dest=results/p1a_gsr5_8kfyvshr
mkdir -p "$dest"
exec 9>"$dest/batch.lock"
if ! flock -n 9; then
  echo "Already running. Check with tail -n 25 ~/soccer_tracking/$dest/run.log"
  exit 0
fi
test -f "$pilot/summary.json" && test -x "$pilot/sn/.venv/bin/python" || { echo "Missing original TrackLab environment or summary under $pilot"; exit 1; }
if test -f "$dest/batch.py"; then cp -n "$dest/batch.py" "$dest/batch.before_fix.py"; fi
if test -f "$dest/run.log"; then cp -n "$dest/run.log" "$dest/run.before_fix.log"; fi
cat > "$dest/batch.py" <<'PY'
"""One saved pilot and up to four new GSR validation clips. All processing is offline."""
import csv, hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path
from importlib.metadata import version
from statistics import mean
from collections import Counter
batch=Path(__file__).resolve().parent
pilot=batch.parent/"tracklab_gsr_8kfyvshr"
sn=pilot/"sn"
python=sn/".venv/bin/python"
first="SNGS-021"
def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)
def read(p):
    return json.loads(p.read_text())
def save(path,obj):
    t=path.with_suffix(".tmp")
    t.write_text(json.dumps(obj,indent=2,default=str)+"\n")
    t.replace(path)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def labels(c):
    return batch/"labels/valid"/c/"Labels-GameState.json"
def preds(c):
    return batch/"pred/SoccerNetGS-valid/tracklab"/(c+".json")
def choose(candidates):
    # Maximize distinct games first, then balance counts. Name breaks ties.
    remaining={r["clip"]:r for r in candidates}
    require(len(remaining)==len(candidates),"Duplicate validation clip names in archive")
    require(first in remaining,"Could not verify pilot in validation split")
    items=[remaining.pop(first)]
    while remaining and len(items)<5:
        counts=Counter(x["game_id"] for x in items)
        row=min(remaining.values(),key=lambda r:(counts[r["game_id"]],r["clip"]))
        items.append(remaining.pop(row["clip"]))
    return items

def select(prior):
    path=Path(prior["archive"])
    plan=batch/"selection.json"
    if plan.exists():
        items=read(plan)
        require(1<=len(items)<=5 and items[0]["clip"]==first and len({r["clip"] for r in items})==len(items)
                and all(r["split"]=="valid" and r["clip"]!="SNGS-060" for r in items),"Unexpected saved selection")
        return items
    print("Checking validation clips and game IDs before inference")
    candidates=[]
    excluded={}
    with zipfile.ZipFile(path) as z:
        members=set(z.namelist())
        order=sorted((Path(p).parent.name,p) for p in members if re.search(r"(?:^|/)SNGS-[0-9]+/Labels-GameState[.]json$",p))
        files={f"{i:06d}.jpg" for i in range(1,751)}
        for c,key in order:
            if c=="SNGS-060":
                excluded[c]="earlier development pilot"
                continue
            raw=z.read(key)
            meta=json.loads(raw)
            info=meta["info"]
            ims=meta["images"]
            game=str(info.get("game_id","")).strip()
            eligible=sum(all(im.get(k) for k in ("has_labeled_pitch","has_labeled_camera","has_labeled_person")) for im in ims)
            if game in ("","None","-1"):
                excluded[c]="missing game ID"
            elif str(info.get("version"))!=str(prior["label_version"]):
                excluded[c]="different label version"
            elif len(ims)!=750 or int(info["seq_length"])!=750 or int(info["frame_rate"])!=25:
                excluded[c]="different clip duration or frame rate"
            elif info.get("im_dir","img1")!="img1" or info["name"]!=c or {im["file_name"] for im in ims}!=files:
                excluded[c]="unexpected frame names or layout"
            elif not eligible:
                excluded[c]="no jointly labeled frames"
            elif any(str(Path(key).parent/"img1"/f) not in members for f in files):
                excluded[c]="missing image files"
            else:
                candidates.append(dict(clip=c,game_id=game,frames=750,eligible=eligible,label_version=info["version"],
                    split="valid",archive=str(path),labels_sha256=sha(raw),member=key,
                    selection="Keep SNGS-021. Prioritize new games, then least represented games, breaking ties by clip name. Exclude SNGS-060."))
    counts=Counter(r["game_id"] for r in candidates)
    print("Available",len(candidates),"eligible validation clips |",len(counts),"distinct game IDs",dict(counts))
    if excluded:
        print("Excluded",dict(Counter(excluded.values())))
    save(batch/"inventory.json",dict(eligible_clips=candidates,clips_per_game=dict(counts),excluded=excluded))
    items=choose(candidates)
    require(items[0]["labels_sha256"]==prior["labels_sha256"],"Changed pilot labels")
    if len(items)<5:
        print("Only",len(items),"eligible clips. Reporting the smaller subset explicitly.")
    save(plan,items)
    return items
def prepare(row,include_frames):
    c=row["clip"]
    p=labels(c)
    p.parent.mkdir(exist_ok=True,parents=True)
    key=row["member"]
    with zipfile.ZipFile(row["archive"]) as z:
        raw=z.read(key)
        require(sha(raw)==row["labels_sha256"],"Changed labels for "+c)
        p.write_bytes(raw)
        if not include_frames:
            return
        d=batch/c/"data/SoccerNetGS/valid"/c
        (d/"img1").mkdir(exist_ok=True,parents=True)
        (d/p.name).write_bytes(raw)
        for i in range(1,751):
            f=f"{i:06d}.jpg"
            (d/"img1"/f).write_bytes(z.read(str(Path(key).parent/"img1"/f)))
    save(batch/c/"clip.json",row)
def collect(row,record,prior):
    c=row["clip"]
    for k in ("clip","game_id","frames","eligible","label_version","split","labels_sha256"):
        require(str(row[k])==str(record[k]),f"Unexpected {c} {k}")
    for k in ("versions","gpu","attributes","space","tolerance_m"):
        require(prior[k]==record[k],f"Incompatible {c} {k}")
    require(float(record["seconds"])>0 and 0<=float(record["GS_HOTA_percent"])<=100,"Bad summary for "+c)
    src=Path(record["output_dir"])/"eval/pred/SoccerNetGS-valid/tracklab"/(c+".json")
    require(src.is_file(),"Missing TrackLab predictions "+str(src))
    p=preds(c)
    p.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,p)
    return dict(clip=c,game_id=row["game_id"],frames=row["frames"],eligible=row["eligible"],
        GS_HOTA=record["GS_HOTA_percent"],seconds=record["seconds"],offline_fps=record["offline_fps"])
def rescore(tag,clips,flags):
    import trackeval
    cfg=trackeval.datasets.SoccerNetGS.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(batch/"labels"),TRACKERS_FOLDER=str(batch/"pred"),OUTPUT_FOLDER=str(batch/"scores"/tag),
        TRACKER_SUB_FOLDER="",TRACKERS_TO_EVAL=["tracklab"],SPLIT_TO_EVAL="valid",SEQ_INFO={c:750 for c in clips},
        PRINT_CONFIG=False,DO_PREPROC=False,EVAL_SPACE="pitch",EVAL_DIST_TOL=5,IGNORE_BALL=True,
        USE_ROLES=flags[0],USE_TEAMS=flags[1],USE_JERSEY_NUMBERS=flags[2])
    ds=trackeval.datasets.SoccerNetGS(cfg)
    evcfg=trackeval.Evaluator.get_default_eval_config()
    evcfg.update(USE_PARALLEL=False,BREAK_ON_ERROR=True,PRINT_CONFIG=False,TIME_PROGRESS=False,PRINT_RESULTS=False,
                 OUTPUT_SUMMARY=True,OUTPUT_DETAILED=True,PLOT_CURVES=False)
    ev=trackeval.Evaluator(evcfg)
    res,_=ev.evaluate([ds],[trackeval.metrics.HOTA({"PRINT_CONFIG":False})],show_progressbar=False)
    scores=res[ds.get_name()]["tracklab"]
    fields=scores["SUMMARIES"]["cls_comb_det_av"]["HOTA"]
    value=float(fields["HOTA"])
    require(0<=value<=100,"Invalid score for "+tag)
    return dict(value=value,DetA=float(fields["DetA"]),AssA=float(fields["AssA"]),flags=flags,
                clips={c:round(float(scores[c]["person"]["HOTA"]["HOTA"].mean()*100),5) for c in clips})
def child(args,log):
    with log.open("wb") as stream:
        proc=subprocess.Popen([str(python),"-u",str(Path(__file__).resolve()),*args],cwd=sn,stdout=stream,stderr=subprocess.STDOUT)
        start=time.monotonic()
        try:
            while True:
                try:
                    code=proc.wait(timeout=45)
                    break
                except subprocess.TimeoutExpired:
                    with log.open("rb") as f:
                        f.seek(max(0,log.stat().st_size-4096))
                        lines=f.read().decode("utf8","replace").splitlines()
                    print(args[-1] if len(args)==2 else args[0],"| running",round(time.monotonic()-start),"s |",lines[-1][:110] if lines else "loading")
        except BaseException:
            proc.terminate()
            raise
    if code:
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-8192))
            print("\n".join(f.read().decode("utf8","replace").splitlines()[-15:]))
        raise RuntimeError("Stopped. Details in "+str(log))
def main():
    prior=read(pilot/"summary.json")
    require(prior["clip"]==first and prior["split"]=="valid" and prior["frames"]==750 and prior["space"]=="pitch"
            and prior["tolerance_m"]==5 and set(prior["attributes"])=={"team","jersey","role"},"Unexpected prior settings")
    items=select(prior)
    names=[r["clip"] for r in items]
    games=dict(Counter(r["game_id"] for r in items))
    print("Validation subset",[(r["clip"],r["game_id"]) for r in items])
    save(batch/"settings.json",dict(pilot=str(pilot),subset=names,mode="Offline validation development sample",clips_per_game=games,distinct_games=len(games),
        time="TrackLab track_dataset includes state writes. Excludes setup and evaluation.",weights="Original pilot checkpoints",
        metrics="Only full scoring with roles, teams and jerseys is GS-HOTA. Other scores are diagnostic."))
    rows=[]
    for i,row in enumerate(items,1):
        c=row["clip"]
        p=pilot/"summary.json" if i==1 else batch/c/"summary.json"
        print(f"[{i}/{len(items)}] {c}", "reusing saved result" if p.is_file() else "extracting 750 frames")
        prepare(row,not p.is_file())
        if not p.is_file():
            print("Starting offline TrackLab",c)
            child(["clip",c],batch/c/"details.log")
        rows.append(collect(row,read(p),prior))
        print(c,"| GS-HOTA",rows[-1]["GS_HOTA"],"| seconds",rows[-1]["seconds"])
        with (batch/"per_clip.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if i==1:
            child(["check"],batch/"check.log")
            score=read(batch/"check.json")["value"]
            require(abs(score-rows[0]["GS_HOTA"])<0.01,"Scoring check failed. No new inference started.")
            print("Reproduced pilot GS-HOTA",score)
    print("Scoring",len(items),"clips together, with and without attribute requirements")
    child(["combine"],batch/"combine.log")
    scores=read(batch/"combined.json")
    for x in rows:
        require(abs(scores["full"]["clips"][x["clip"]]-x["GS_HOTA"])<0.01,"Single clip score mismatch for "+x["clip"])
    seconds=sum(r["seconds"] for r in rows)
    frames=sum(r["frames"] for r in rows)
    eligible=sum(r["eligible"] for r in rows)
    avg=round(mean(r["GS_HOTA"] for r in rows),3)
    rate=round(frames/seconds,3)
    save(batch/"summary.json",dict(frames=frames,eligible=eligible,seconds=seconds,offline_fps=rate,
        equal_clip_mean=avg,scores=scores,rows=rows,clips_per_game=games,distinct_games=len(games),n_clips=len(items)))
    print("=== TRACKLAB VALIDATION SUMMARY ===")
    print("Clips",len(items),"| distinct game IDs",len(games),"| clips per game",games)
    print((batch/"per_clip.csv").read_text().strip())
    print("Frames",frames,"| eligible",eligible,"| offline seconds",round(seconds,2),"| FPS",rate)
    print("Combined GS-HOTA",scores["full"]["value"],"| equal clip mean",avg)
    print("Diagnostic scoring on unchanged predictions")
    for key,v in scores.items():
        print(key,v["value"],"| DetA",v["DetA"],"| AssA",v["AssA"])
    print("Saved",batch)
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
        main()
    elif sys.argv[1]=="clip":
        c=sys.argv[2]
        out=batch/c
        args=read(pilot/"args.json")[4:]
        require(args[:2]==["-cn","soccernet"],"Unexpected original command")
        args=[arg for arg in args if not arg.startswith(("data_dir=","dataset.vids_dict.valid=","hydra.run.dir="))]
        args+=["data_dir="+str(out/"data"),"dataset.vids_dict.valid=["+c+"]","hydra.run.dir=outputs/five_"+c+"_"+str(time.time_ns())]
        save(out/"args.json",args)
        sys.argv=[str(Path(__file__).resolve()),"run",*args]
        run()
    elif sys.argv[1]=="check":
        save(batch/"check.json",rescore("pilot",[first],[True,True,True]))
    elif sys.argv[1]=="combine":
        clips=[r["clip"] for r in read(batch/"selection.json")]
        tests={"pitch_only":[False,False,False],"pitch_role":[True,False,False],"pitch_role_team":[True,True,False],"full":[True,True,True]}
        save(batch/"combined.json",{k:rescore(k,clips,v) for k,v in tests.items()})
PY
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH CONDA_PREFIX
export PATH="$PWD/$pilot/sn/.venv/bin:$PATH"
export TORCH_HOME="$PWD/$pilot/torch" YOLO_CONFIG_DIR="$PWD/$pilot/yolo"
export HYDRA_FULL_ERROR=1 YOLO_AUTOINSTALL=false WANDB_MODE=disabled MPLBACKEND=Agg
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
if ! "$pilot/sn/.venv/bin/python" -c 'import importlib.util as u, sys; sys.exit(0 if u.find_spec("torchreid") and u.find_spec("prtreid") else 1)'; then
  export PYTHONPATH="$PWD/$pilot/bp:$PWD/$pilot/prt"
fi
nohup "$pilot/sn/.venv/bin/python" -u "$dest/batch.py" > "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "TrackLab validation | PID $pid | Ctrl+C stops viewing only"
echo "Check later with tail -n 25 ~/soccer_tracking/$dest/run.log"
tail -n +1 --pid="$pid" -f "$dest/run.log"
wait "$pid"
)
