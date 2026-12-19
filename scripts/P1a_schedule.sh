#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
dest=$(mktemp -d results/schedule_XXXXXXXX)
cat > "$dest/run.py" <<'PY'
"""Replay the delay interval with three tracking schedules. No pitch estimates yet."""
import csv,gc,hashlib,json,shutil,time
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
prior=Path("results/logo_paced_Y4oTFBoq")
cfg=json.loads((prior/"settings.json").read_text())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
if digest(prior/"run.py")!=cfg["source"]:
    raise RuntimeError("Previous run.py has changed")
shutil.copyfile(prior/"run.py",out/"paced_source.py")
import paced_source as p
check=p.check
video=Path(cfg["video"])
cues=Path("results/replay_cues_r1P8ftIM/cues.npz")
ann=Path("resources/p1a_dec13/assets/broadcast/chelsea_burnley/Labels-cameras.json")
check(digest(cues)==cfg["model"] and digest(ann)=="8c6bd7f346a7c951cd514ae2a76ae604547cf8c07c580b337bd4542e98765148","Template or labels changed")
with np.load(cues,allow_pickle=False) as z:
    model=z["template"].copy(),float(z["logo_threshold"])
start=24*60*25
n=5*60*25
schedules=["full","adaptive","stride2"]
pc=time.perf_counter
edge_fn=p.edge
def timed_edge(im):
    global edge_ms
    t=pc()
    v=edge_fn(im)
    edge_ms=(pc()-t)*1000
    return v
p.edge=timed_edge

def run(name):
    global edge_ms
    fn=out/(name+".csv")
    if fn.exists():
        with fn.open() as f: rows=list(csv.DictReader(f))
        check(len(rows)==n,"Incomplete timing data")
        print("Reusing completed",name)
        return rows
    cap=p.open_at(video,start)
    h,w=[int(cap.get(k)) for k in (p.cv2.CAP_PROP_FRAME_HEIGHT,p.cv2.CAP_PROP_FRAME_WIDTH)]
    print("Warmup",name)
    infer=p.make_dark((h,w,3))
    gate=p.Gate(model)
    rows=[]
    epoch=0
    previous_skip=False
    with (out/(name+".jsonl")).open("w") as f:
        t0=pc()
        for i in range(n):
            deadline=t0+i/25
            wait=deadline-pc()
            if wait>0:time.sleep(wait)
            begin=pc()
            im=p.decode(cap,start+i)
            decoded=pc()
            edge_ms=0.
            state,cut,reset,conf,_,hit=gate.step(im,i)
            ready=pc()
            # Gate always sees the full video. Keep the first live observation after reset.
            live=state=="live"
            q_ms=1000*(begin-deadline)
            skip=live and not reset and (
                 (name=="adaptive" and q_ms>=40. and not previous_skip)
                 or (name=="stride2" and i%2==1))
            previous_skip=skip
            tracked=live and not skip
            if reset:epoch+=1
            tracks=infer(im,reset) if tracked else []
            inferred=pc()
            emit=bool(tracked and p.measurements(im,tracks)[2])
            f.write(json.dumps(dict(frame0=start+i,state=state,epoch=epoch,skipped=skip,tracks=tracks if emit else []))+"\n")
            f.flush()
            done=pc()
            rows.append(dict(frame0=start+i,output_s=done-t0,latency=1000*(done-deadline),queue=q_ms,
                decode=1000*(decoded-begin),gate=1000*(ready-decoded),edge=edge_ms,
                detect_track=1000*(inferred-ready),output=1000*(done-inferred),
                work=1000*(done-begin),tracked=int(tracked),skip=int(skip),emit=int(emit),
                reset=int(reset),hit=int(hit),cut=int(cut),state=state,people=len(tracks)))
            if (i+1)%1500==0:print(name,i+1,"/",n,"| elapsed",round(done-t0,1),"s")
    cap.release()
    del infer
    gc.collect()
    p.torch.cuda.empty_cache()
    p.save(fn,rows)
    return rows

def report(runs,tags):
    seconds=n//25
    tags=np.array(tags)
    center=tags=="live_center"
    replays=tags=="replay"
    live_s=center.reshape(seconds,25).all(axis=1)
    check(center.any() and replays.any() and live_s.any(),"Missing camera groups")
    metrics=[]; stages=[]; minutes=[]
    for name,rows in runs.items():
        check(len(rows)==n and all(int(r["frame0"])==start+i for i,r in enumerate(rows)),"Misaligned timing")
        check(all(a["state"]==b["state"] and int(a["hit"])==int(b["hit"]) for a,b in zip(rows,runs["full"])),"Gate decisions differ")
        def col(key):return np.array([float(r[key]) for r in rows])
        def flag(key):return col(key)>0
        def pct(x,k):return round(float(np.percentile(x,k)),2)
        lag=col("latency")
        late=lag>2000
        keep=flag("emit")
        tracked=flag("tracked")
        timely=center&keep&~late
        t=col("output_s")
        # Count actual, on-time, nonempty center-view updates by emission second.
        bins=np.bincount(np.floor(t[timely&(t<seconds)]).astype(int),minlength=seconds)
        hist=bins[live_s]
        q=col("queue")
        check(not np.any(flag("skip")&flag("reset")),"Skipped a reset")
        metrics.append(dict(mode=name,fps=round(n/max(seconds,float(t[-1])),3),
            tracked=int(tracked.sum()),schedule_skips=int(flag("skip").sum()),p95_ms=pct(lag,95),max_ms=pct(lag,100),
            late=int(late.sum()),late_emitted=int((late&keep).sum()),replay_emissions=int(keep[replays].sum()),
            center_on_time=int(timely.sum()),mean_updates_s=round(float(hist.mean()),2),
            min_updates_s=int(hist.min()),sec_with_10plus=int((hist>=10).sum()),full_center_sec=len(hist)))
        keys=("queue","decode","gate","edge","detect_track","output","work")
        stages.append(dict(mode=name,**{key+"_mean_ms":round(float(col(key)[tracked].mean()),3) for key in keys}))
        for j in range(0,n,1500):
            select=(np.arange(n)>=j)&(np.arange(n)<j+1500)
            part=select&tracked
            minutes.append(dict(mode=name,minute=(start+j)//1500,late=int(late[select].sum()),
                schedule_skips=int(flag("skip")[select].sum()),max_queue_ms=pct(q[select],100),
                **{k+"_mean_ms":round(float(col(k)[part].mean()),3) if part.any() else None for k in keys[1:]}))
        p.save(out/(name+"_live_seconds.csv"),[dict(second=start//25+i,updates=int(bins[i])) for i in range(seconds) if live_s[i]])
    p.save(out/"metrics.csv",metrics)
    p.save(out/"stages.csv",stages)
    p.save(out/"minutes.csv",minutes)
    return ["=== SCHEDULE SUMMARY ===",f"24:00-29:00 | center frames {int(center.sum())} | replay frames {int(replays.sum())}",
       (out/"metrics.csv").read_text().strip(),"Tracked frame means. Edge time is included in gate time. Queue is delay before work.",
       (out/"stages.csv").read_text().strip(),"Updates count on-time nonempty box outputs by emission second in fully live center seconds.",
       "Saved "+str(out)]

def main():
    opts=dict(source=str(prior),gpu=p.torch.cuda.get_device_name(),code=digest(Path(__file__)),tracker=cfg["source"],
              video=str(video),model=cfg["model"],start_frame=start,frames=n,fps=25,deadline_ms=2000,
              mode="Five-minute development stress test, no homography or pitch claims.",
              adaptive="Skip detector and tracker if queue delay at least 40 ms, never twice in succession. Preserve resets.",
              stride2="Track even frame indices and always track first live frame after reset.",
              track_time="Tracker advances on processed images only. No interpolation or prediction during skipped frames.")
    if (out/"settings.json").exists():
        check(json.loads((out/"settings.json").read_text())==opts,"Settings differ from saved run")
    p.dump(out/"settings.json",opts)
    print("Timing three 5-minute runs on",opts["gpu"])
    runs={name:run(name) for name in schedules}
    tags,_=p.labels(ann,start,n)
    lines=report(runs,tags)
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
if __name__=="__main__":main()
PY
cat > "$dest/resume.sh" <<'SH'
#!/usr/bin/env bash
set -e
cd "$HOME/soccer_tracking"
dest=$(dirname "$0")
touch "$dest/run.log"
exec 9>"$dest/active.lock"
flock -n 9 || { echo "Already running. See $dest/run.log"; exit 1; }
nohup .venv/bin/python -u "$dest/run.py" >> "$dest/run.log" 2>&1 < /dev/null &
pid=$!
echo "Started PID $pid. Ctrl+C stops the display only."
echo "Check later with tail -n 20 ~/soccer_tracking/$dest/run.log"
echo "Resume after interruption with bash ~/soccer_tracking/$dest/resume.sh"
tail -n 2 --pid="$pid" -f "$dest/run.log"
wait "$pid"
SH
bash "$dest/resume.sh"
)
