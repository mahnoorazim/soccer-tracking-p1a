#!/usr/bin/env bash
(
  set -e
  cd "$HOME/soccer_tracking"
  target="resources/p1a_dec13"
  mkdir -p "$target"
  if ! test -x .venv/bin/python; then echo 'Project .venv missing'; exit 1; fi
  script=$(mktemp "$target/fetch_XXXXXXXX.py")
  cat > "$script" <<'P1A_FETCH_END'
"""Run under Python 3.10+ in ~/soccer_tracking on Linux. No training or installs."""
import concurrent.futures, fcntl, hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path
M = {
 "repos": {
  "Hussain": [
   "hudahussaindev/COMP-4900-Evaluation-of-Player-Tracking-Systems",
   "36e15bc86ff3f53a81ac407a811b8f7703c3c2e1"
  ],
  "Eagle": [
   "nreHieW/Eagle",
   "4370f89d72249065ce243e0588180d33e0314ca4"
  ],
  "Darkmyter": [
   "Darkmyter/Football-Players-Tracking",
   "7b3f585ddaa9b0563e9b854a2a438047ad552118"
  ],
  "ByteTrack": [
   "ifzhang/ByteTrack",
   "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99"
  ],
  "GSR": [
   "SoccerNet/sn-gamestate",
   "1c958345067218297d221e45e1a6405f975f83e0"
  ],
  "TrackLab": [
   "TrackingLaboratory/tracklab",
   "5767e86c32a6d6c68e2fc8ae7311f558fff6c7b2"
  ],
  "GS_HOTA": [
   "SoccerNet/sn-trackeval",
   "9c25232f6f2b56c9f203f1eb55784ff1e97df683"
  ],
  "Tracking": [
   "SoccerNet/sn-tracking",
   "b0bbba35e07ff58010b6313ef8aa59ef663ad392"
  ],
  "Kloppy": [
   "PySport/kloppy",
   "900cdc505aacffc80a1af0cda96d124a89dbaf30"
  ],
  "prtreid": [
   "VlSomers/prtreid",
   "30617a75967e84d5d516959c4b84cbeea6f56493"
  ],
  "bpbreid": [
   "VlSomers/bpbreid",
   "a2dc4304284784d8b2c061764512f0698aa38c21"
  ]
 },
 "assets": {
  "yolo/yolo11m.pt": [
   "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt",
   "sha256",
   "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"
  ],
  "darkmyter/yolov8l-football-players.pt": [
   "https://drive.usercontent.google.com/download?id=12dWRBsegmyGE3feTdy9LBf1eZ-hTZ9Sx&export=download&confirm=t",
   "sha256",
   "232b4aef4267ff84ae0880e17b9a71dd6cdbe6249efc8563d44c9d748456f439"
  ],
  "eagle/weights.zip": [
   "https://drive.usercontent.google.com/download?id=1QElXLlCC5KkB8pjgXKX94-8xGR4E537c&export=download&confirm=t",
   "sha256",
   "54c1bb9ee2a05bb72ba870c6f461a0e0c0ffadf7427922b9a18a3ac5d1283975"
  ],
  "wheels/tracklab-1.3.24-py3-none-any.whl": [
   "https://files.pythonhosted.org/packages/d4/1f/ad35513542ce5285b805fc374497ce10709d5d68a0b1d805dfde305b2741/tracklab-1.3.24-py3-none-any.whl",
   "sha256",
   "ff06ebfbb7f5ed8aa57a090c252b60fc346c118159da6172d965c65af401ebc7"
  ],
  "broadcast/chelsea_burnley/Labels-cameras.json": [
   "https://huggingface.co/datasets/SoccerNet/SN-Labels/resolve/main/england_epl/2014-2015/2015-02-21%20-%2018-00%20Chelsea%201%20-%201%20Burnley/Labels-cameras.json",
   "sha256",
   "8c6bd7f346a7c951cd514ae2a76ae604547cf8c07c580b337bd4542e98765148"
  ],
  "calibration/SV_lines": [
   "https://zenodo.org/records/12626395/files/SV_lines?download=1",
   "md5",
   "8bab28ca07ef2d6cefed9deae4be0989"
  ],
  "calibration/SV_kp": [
   "https://zenodo.org/records/12626395/files/SV_kp?download=1",
   "md5",
   "322d4a6c82d2966ea88b69963ba85f07"
  ],
  "reid/hrnetv2_w32_imagenet_pretrained.pth": [
   "https://zenodo.org/records/10604211/files/hrnetv2_w32_imagenet_pretrained.pth?download=1",
   "md5",
   "58ea12b0420aa3adaa2f74114c9f9721"
  ],
  "reid/prtreid-soccernet-baseline.pth.tar": [
   "https://zenodo.org/records/10653453/files/prtreid-soccernet-baseline.pth.tar?download=1",
   "md5",
   "9633825232bc89f23a94522c5561650e"
  ],
  "ocr/sar_resnet31_parallel-decoder_5e_st-sub_mj-sub_sa_real_20220915_171910-04eb4e75.pth": [
   "https://download.openmmlab.com/mmocr/textrecog/sar/sar_resnet31_parallel-decoder_5e_st-sub_mj-sub_sa_real/sar_resnet31_parallel-decoder_5e_st-sub_mj-sub_sa_real_20220915_171910-04eb4e75.pth",
   "sha256",
   "04eb4e75467fc951e9b189a273216dd2428d30f7d913368155ab5c69bbeb843c"
  ],
  "ocr/dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth": [
   "https://download.openmmlab.com/mmocr/textdet/dbnet/dbnet_resnet18_fpnc_1200e_icdar2015/dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth",
   "sha256",
   "7c0e94f2f52e014fa423f489e059640e10f765f3c34f38b80454d7b850174cfb"
  ]
 },
 "datasets": {
  "SN-GSR-2024/test.zip": [
   "3cc710eb6d53a23350a3d2863311c1c0a2e645d7",
   8845186210,
   "ac40080fadaebf3474477889576662de7970cae0cb375d7cd22d96f49aeefbfd"
  ],
  "SN-GSR-2024/train.zip": [
   "3cc710eb6d53a23350a3d2863311c1c0a2e645d7",
   9755097159,
   "f216ebed0347f5af52ee7d975a9b5f6f33b5370bdbed75dd1aded9f8b5ae8316"
  ],
  "SN-GSR-2024/valid.zip": [
   "3cc710eb6d53a23350a3d2863311c1c0a2e645d7",
   11169497921,
   "d60e517e0bfbce83d46a2805842d73bc98bbb65e84ba76be7b55af9bb3047a50"
  ],
  "SN-Tracking-2023/test.zip": [
   "3777f456d908570e10b19e7354744640e77c351e",
   8711601474,
   "46b248735ac068abc8c0d53c7a868826fa73a9b3b633295c6957f04bb7576716"
  ],
  "SN-Tracking-2023/train.zip": [
   "3777f456d908570e10b19e7354744640e77c351e",
   9575523385,
   "1a185032e2abf6a3babda48179535144d4b557a7fcc457324cce3cb05735db5b"
  ]
 }
}
root = Path.cwd()
out = Path(__file__).resolve().parent
lock = (out/"download.lock").open("a")
try:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("Another download is running.")
def gb(): return shutil.disk_usage(out).free/1e9
def digest(p,algorithm="sha256"):
    h=hashlib.new(algorithm)
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
    return h.hexdigest()
records={}
def save():
    f=out/"status.tmp"
    f.write_text(json.dumps(records,indent=2))
    f.replace(out/"status.json")
def fetch(url,p,verify,limit):
    if p.is_file():
        if verify(p): return p
        raise ValueError("existing file differs, kept unchanged")
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+".part")
    if gb()<limit/1e9+1: raise OSError("low disk space")
    print("Downloading",p.name,flush=True)
    for attempt in range(2):
        cmd=["curl","-fLsS","--proto","=https","--proto-redir","=https","--connect-timeout","20","--speed-time","100","--speed-limit","1024","--retry","1","--max-filesize",str(limit),"-o",str(temp),url]
        rc=subprocess.run(cmd,capture_output=True).returncode
        if not rc and verify(temp):
            temp.replace(p)
            return p
        if attempt==0: time.sleep(2)
    raise RuntimeError("download failed (curl "+str(rc)+")" if rc else "integrity check failed")
def repo(name):
    project,rev=M["repos"][name]
    def ok(p):
        if not zipfile.is_zipfile(p):return False
        with zipfile.ZipFile(p) as z:return z.comment.decode()==rev and z.testzip() is None
    p=fetch("https://codeload.github.com/"+project+"/zip/"+rev,out/"sources"/(name+".zip"),ok,190000000)
    return str(p.relative_to(out))
def asset(name):
    url,algo,expected=M["assets"][name]
    def ok(p):return digest(p,algo).startswith(expected)
    p=fetch(url,out/"assets"/name,ok,1100000000 if name.endswith(".zip") else 500000000 if name.startswith(("reid/","calibration/","ocr/")) else 120000000)
    return str(p.relative_to(out))
def dataset(name):
    revision,size,expected=M["datasets"][name]
    repo_id,fn=name.split("/")
    p=out/"data"/name
    p.parent.mkdir(parents=True,exist_ok=True)
    def ok(path):return path.is_file() and path.stat().st_size==size and digest(path)==expected
    candidates=[p]
    if (root/"data").is_dir():
        candidates += [x for x in (root/"data").rglob(fn) if x.is_file() and x.stat().st_size==size]
    for path in dict.fromkeys(candidates):
        if ok(path):return "verified "+str(path.relative_to(root))
    if p.exists():raise ValueError("unexpected local file, kept unchanged")
    if name=="SN-Tracking-2023/train.zip":
        folders=list((root/"data/tracking/train").glob("SNMOT-*"))
        if len(folders)==57 and all((q/"gt/gt.txt").is_file() and len(list((q/"img1").glob("*.jpg")))==750 for q in folders):
            return "reused 57 extracted training clips (counts checked)"
    if gb()<size/1e9+4:raise OSError("low disk space")
    print("Fetching",name,round(size/1e9,2),"GB. Large archives can take several minutes.")
    try:
        from huggingface_hub import hf_hub_download
        path=Path(hf_hub_download(repo_id="SoccerNet/"+repo_id,repo_type="dataset",filename=fn,revision=revision,local_dir=p.parent,token=False))
    except Exception as e:
        print("Hub unavailable for",name,type(e).__name__,"trying public HTTPS")
        if p.exists() and not ok(p): raise ValueError("incomplete archive")
        path=fetch("https://huggingface.co/datasets/SoccerNet/"+repo_id+"/resolve/"+revision+"/"+fn,p,ok,size+1024)
        return str(path.relative_to(root))
    if not ok(path): raise ValueError("SHA-256 or size mismatch")
    return str(path.relative_to(root))
def work(k):
    group,name=k.split(":",1)
    try:
        value={"repository":repo,"asset":asset,"split":dataset}[group](name)
        return {"ok":True,"location":value}
    except Exception as e:
        return {"ok":False,"reason":str(e)[:120] if type(e) in (RuntimeError,ValueError,OSError) else type(e).__name__}
def execute(names,workers):
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        tasks={pool.submit(work,k):k for k in names}
        for f in concurrent.futures.as_completed(tasks):
            k=tasks[f]
            records[k]=f.result()
            r=records[k]
            print("OK" if r["ok"] else "CHECK",k,r.get("reason",""))
            save()
if __name__=="__main__":
    print("P1-a download | disk free %.1f GB | saves in"%gb(),out)
    print("No changes to existing models, experiments or Python packages.")
    if not shutil.which("curl"):sys.exit("curl missing")
    (out/"sources.json").write_text(json.dumps(M,indent=2))
    import threading
    def heartbeat():
        while True:
            time.sleep(45)
            print("Download still running | completed checks",len(records),"| free %.1f GB"%gb())
    threading.Thread(target=heartbeat,daemon=True).start()
    execute(["repository:"+n for n in M["repos"]]+["asset:"+n for n in M["assets"]],3)
    execute(["split:"+n for n in sorted(M["datasets"],key=lambda x:(x.startswith("SN-GSR"),not x.endswith("valid.zip"),x))],1)
    missing=[k for k,v in records.items() if not v["ok"]]
    print("\n=== P1A DOWNLOAD SUMMARY ===")
    print("Checked",len(records)-len(missing),"/",len(records),"listed downloads | free %.1f GB"%gb())
    print("Needs attention:",missing or "none")
    print("Existing models:",[n for n in ("yolo11s.pt","yolo11n.pt") if (root/"models"/n).is_file()])
    print("Existing broadcast files:",len(list((root/"data/broadcast_pilot").rglob("*.mkv"))))
    print("Dev data:",[(n,len(list((root/"data/tracking/train"/("SNMOT-"+n)/"img1").glob("*.jpg")))) for n in ("071","112","076","105","067")])
    print("Not included: 45-minute reference tracks, lab-only assets and environment installation.")
    print("Saved",out/"status.json")
P1A_FETCH_END
  log="$script.log"
  nohup .venv/bin/python -u "$script" > "$log" 2>&1 < /dev/null &
  pid=$!
  echo "Download running. Reconnect with: cd ~/soccer_tracking && tail -n 25 -f $log"
  tail -n +1 -f --pid="$pid" "$log"
  wait "$pid"
)
