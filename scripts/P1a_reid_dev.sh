#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/reid_dev_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""P1-a appearance checks using only images and fixed predictions on four development clips."""
import csv,json,os,sys,hashlib,zipfile,time,importlib.util
from pathlib import Path
import numpy as np
import cv2
out=Path(__file__).resolve().parent
root=out.parents[1]
prior=root/"results/id_dev_VIfEG4Oz"
src=root/"results/dev_tradeoff_0vU8ZQyO"
pilot=root/"results/tracklab_gsr_8kfyvshr"
sn=pilot/"sn"
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(p)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def prepare():
    global identity,Link
    old=read(prior/"settings.json")
    check(digest(prior/"link.py")==old["link"] and digest(src/"core.py")==old["core"],"Inputs changed")
    sys.path.insert(0,str(prior))
    identity=module("identity",prior/"run.py")
    check(identity.src==src,"Working directory mismatch")
    code=(prior/"link.py").read_text()
    # Keep all the motion checks. Suppress candidates if appearance evidence is insufficient.
    marker="                left.setdefault(raw,[]).append((err,a))"
    check(code.count(marker)==1,"Unexpected motion linker")
    code=code.replace(marker,"""                if self.features is not None:
                    if old not in self.features or raw not in self.features:continue
                    score=float(self.features[old] @ self.features[raw])
                    if score<self.cut:continue
"""+marker)
    (out/"appearance_link.py").write_text(code)
    Link=module("appearance_link",out/"appearance_link.py").Link

def images(z,clip,key):
    if clip=="SNGS-060":
        p=Path(key)
        if not p.is_absolute():p=root/p
        check(digest(p)==digest(src/(clip+"_labels.json")),"Pilot label mismatch")
        files=sorted((q for q in p.parent.rglob("*.jpg") if q.stem.isdigit()),key=lambda f:int(f.stem))
        check([int(f.stem) for f in files]==list(range(1,751)),"Missing pilot images")
        return lambda i:cv2.imread(str(files[i]))
    check(hashlib.sha256(z.read(key)).hexdigest()==digest(src/(clip+"_labels.json")),"Label mismatch")
    base=Path(key).parent/"img1"
    return lambda i:cv2.imdecode(np.frombuffer(z.read(str(base/f"{i+1:06d}.jpg")),np.uint8),cv2.IMREAD_COLOR)

def context(c,rep):
    name=c+"_opt120_r"+str(rep)
    records=[json.loads(x) for x in (src/(name+".jsonl")).read_text().splitlines()]
    timings=identity.readcsv(src/(name+".csv"))
    check(len(records)==len(timings)==750 and all(i==r["frame0"]==int(t["frame0"]) and float(t["latency_ms"])<=2000
        for i,(r,t) in enumerate(zip(records,timings))),"Frame mismatch")
    label=src/(c+"_labels.json")
    gt=identity.core.references(label,[Path(f"{j:06d}.jpg") for j in range(1,751)])
    ims=sorted(read(label)["images"],key=lambda x:int(Path(x["file_name"]).stem))
    take=[i for i,im in enumerate(ims) if all(im.get(k) for k in ("has_labeled_pitch","has_labeled_person","has_labeled_camera"))]
    matches={};ids={}
    for i in take:
        g=gt[i]
        p=[t for t in records[i]["tracks"] if t["xy"] is not None]
        matches[i]=[]
        if not g or not p:continue
        sim=identity.core.ious(g,p)
        for a,b in zip(*identity.core.match(sim,sim>=.5)):
            matches[i].append((g[a]["id"],b))
            ids[i,p[b]["id"]]=g[a]["id"]
    return records,(take,gt,matches,ids)

def step_features(i,r,k,cache,when,reader,embed):
    # Refresh on first positioned sighting and after k input frames.
    need=[p for p in r["tracks"] if p["xy"] is not None and i-when.get(p["id"],-1000)>=k]
    if not need:return 0,0.
    img=reader(i)
    check(img is not None,"Decode failed at "+str(i))
    t=time.perf_counter()
    h,w=img.shape[:2]
    crops=[];keys=[]
    for p in need:
        x,y,b,d=map(round,p["box"])
        x,y,b,d=max(0,x),max(0,y),min(w,b),min(h,d)
        if b-x<2 or d-y<2:continue
        keys.append(p["id"])
        crops.append(cv2.cvtColor(img[y:d,x:b],cv2.COLOR_BGR2RGB))
    if crops:
        vec=embed(crops)
        check(len(vec)==len(keys) and np.isfinite(vec).all(),"Bad embedding")
        for key,v in zip(keys,vec):
            cache[key]=v
            when[key]=i
    return len(keys),1000*(time.perf_counter()-t)

def trial(c,rep,k,records,info,reader,embed):
    thresholds=[.50,.70] if k else [None]
    links=[];preds=[]
    for cut in thresholds:
        obj=Link(12,False)
        obj.cut=cut
        links.append(obj)
        preds.append([])
    times=[];count=0
    epoch=None
    for i,r in enumerate(records):
        if epoch!=r["epoch"]:
            cache={};when={}
            epoch=r["epoch"]
        num,ms=step_features(i,r,k,cache,when,reader,embed) if k else (0,0.)
        count+=num
        times.append(ms)
        for obj,seq in zip(links,preds):
            obj.features=cache if k else None
            seq.append(obj.step(i,epoch,r["tracks"]))
        if k and (i+1)%250==0:print(c,"pass",rep,"refresh",k,i+1,"/ 750")
    take,gt,match,ids=info
    results=[]
    for obj,seq in zip(links,preds):
        name=f"reid{k}_cos{int(obj.cut*100)}" if k else "motion12"
        q=identity.assess(c,rep,name,take,gt,seq,match,ids,obj.events)
        q.update(crops=count,active=sum(t>0 for t in times),extra_mean_ms=round(float(np.mean(times)),4),
                 extra_p95_ms=round(float(np.percentile(times,95)),4))
        results.append(q)
    return results

def run(embed,device):
    os.chdir(root)
    prepare()
    cv2.setNumThreads(2)
    clips={c:key for c,g,key in read(src/"settings.json")["clips"]}
    check(set(clips)=={"SNGS-023","SNGS-041","SNGS-060","SNGS-079"},"Development clips changed")
    base=identity.readcsv(prior/"per_run.csv")
    ref={(a["clip"],int(a["rep"])):a for a in base if a["method"]=="motion12"}
    protocol=dict(code=digest(out/"run.py"),gpu=device,clips=clips,window=12,refresh=[5,25],cosine=[.5,.7],
        notes="RGB PRTReID. Cosine on flattened normalized parts. Latest feature per raw ID in this epoch. Same motion12 window. Extra time covers crops, forward pass and CPU feature return on all inputs including zeros. Excludes image reads, linking, tracking and output.")
    if (out/"settings.json").exists():check(read(out/"settings.json")==protocol,"Settings changed")
    save(out/"settings.json",protocol)
    results=[]
    with zipfile.ZipFile(root/"resources/p1a_dec13/data/SN-GSR-2024/valid.zip") as z:
        for j,c in enumerate(sorted(clips)):
            reader=images(z,c,clips[c])
            for rep in (1,2):
                records,info=context(c,rep)
                for k in ([0,5,25] if (rep+j)%2 else [0,25,5]):
                    file=out/f"{c}_r{rep}_k{k}.json"
                    if file.exists():v=read(file)
                    else:
                        print("Starting",c,"pass",rep,"refresh",k,flush=True)
                        v=trial(c,rep,k,records,info,reader,embed)
                        for q in v:
                            orig=ref[c,rep]
                            for field in (["F1_2m","matched","pred","ref"] if k else ["F1_2m","IDF1_2m","joins","same","different","unknown"]):
                                check(abs(float(q[field])-float(orig[field]))<.001,"Mismatch "+field+" "+c)
                        save(file,v)
                    results.extend(v)
                    identity.core.save(out/"per_run.csv",results)
    methods=["motion12","reid5_cos50","reid5_cos70","reid25_cos50","reid25_cos70"]
    def mean(v,key):return round(float(np.mean([a[key] for a in v])),4)
    def total(v,key):return sum(a[key] for a in v)
    lines=["=== REID DEVELOPMENT SUMMARY ===","Four development clips x two passes. Same motion12 candidates before appearance checks.",
        "method,F1_2m,IDF1_2m,adj_changes,short_changes,long_changes,joins,same,different,unknown,crops,active_frames,mean_ms,mean_p95_ms"]
    for m in methods:
        v=[a for a in results if a["method"]==m]
        check(len(v)==8,"Incomplete method "+m)
        vals=[m,mean(v,"F1_2m"),mean(v,"IDF1_2m")]+[total(v,key) for key in ("adj_changes","short_changes","long_changes","joins","same","different","unknown","crops","active")]+[mean(v,"extra_mean_ms"),mean(v,"extra_p95_ms")]
        lines.append(",".join(map(str,vals)))
    lines+=["Clip IDF1 | "+" | ".join(methods)]
    for c in sorted(clips):
        lines.append(c+" | "+" | ".join(str(mean([a for a in results if a["clip"]==c and a["method"]==m],"IDF1_2m")) for m in methods))
    lines+=["Incremental appearance costs only. Same refresh shares embeddings across thresholds. Unknown joins unverified.","Saved "+str(out)]
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

def launch():
    os.chdir(sn)
    sys.path.insert(0,str(sn))
    import hydra,torch
    import tracklab.main
    from types import SimpleNamespace
    from sn_gamestate.reid import prtreid_api as api
    from tracklab.utils.download import check_md5
    check(torch.cuda.is_available(),"Missing CUDA")
    def local_only(url,local_filename,md5=None):
        p=Path(local_filename)
        check(p.is_file() and (not md5 or check_md5(p,md5)),"Missing/changed weight "+str(p))
        return p
    api.download_file=local_only
    @hydra.main(version_base=None,config_path="pkg://tracklab.configs",config_name="config")
    def start(cfg):
        opts=[cfg.modules[n] for n in cfg.pipeline if str(cfg.modules[n].get("_target_","")).endswith("PRTReId")]
        check(len(opts)==1,"Expected the pilot PRTReId module")
        # Only the module's dataset name and nickname are registered. No loader/training.
        m=hydra.utils.instantiate(opts[0],device="cuda",tracking_dataset=SimpleNamespace())
        check(not m.training_enabled,"Unexpected training setting")
        f=api.FeatureExtractor(m.cfg,model_path=m.cfg.model.load_weights,device="cuda",
            image_size=(m.cfg.data.height,m.cfg.data.width),model=m.model,verbose=False)
        @torch.no_grad()
        def embed(crops):
            output=f(crops,external_parts_masks=None)
            e=api.extract_test_embeddings(output,m.test_embeddings)[0].float()
            v=torch.nn.functional.normalize(e,dim=-1).reshape(len(crops),-1)
            return torch.nn.functional.normalize(v,dim=1).cpu().numpy()
        for n in [2,1,10]:
            print("Warmup",embed([np.zeros((96,48,3),np.uint8)]*n).shape)
        torch.cuda.synchronize()
        run(embed,torch.cuda.get_device_name(0))
    args=read(pilot/"args.json")[4:]
    sys.argv=[sys.argv[0]]+[a for a in args if not a.startswith("hydra.run.dir=")]+["hydra.run.dir="+str(out/"hydra")]
    start()
if __name__=="__main__":launch()
PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
d=$(cd "$(dirname "$0")" && pwd)
p="$PWD/results/tracklab_gsr_8kfyvshr"
py="$p/sn/.venv/bin/python"
test -x "$py" || { echo "Missing pilot interpreter $py"; exit 1; }
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
export PATH="$p/sn/.venv/bin:$PATH" TORCH_HOME="$p/torch" YOLO_CONFIG_DIR="$p/yolo"
export WANDB_MODE=disabled MPLBACKEND=Agg HYDRA_FULL_ERROR=1 YOLO_AUTOINSTALL=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
if ! "$py" -c 'import importlib.util as u,sys;sys.exit(0 if u.find_spec("torchreid") and u.find_spec("prtreid") else 1)'; then
  export PYTHONPATH="$p/bp:$p/prt"
fi
exec 9>"$d/active.lock"
flock -n 9 || { echo "Already running in $d"; exit 1; }
nohup "$py" -u "$d/run.py" >> "$d/run.log" 2>&1 < /dev/null &
pid=$!
echo "Appearance comparison | PID $pid | Ctrl+C stops viewing only"
echo "Check with tail -n 20 $d/run.log"
echo "Resume interrupted run with bash $d/resume.sh"
tail -n 3 --pid="$pid" -f "$d/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)

