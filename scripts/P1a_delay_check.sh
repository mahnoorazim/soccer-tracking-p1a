#!/usr/bin/env bash
(
set -e
cd "$HOME/soccer_tracking"
python3 - <<'PY'
import csv,math,itertools,statistics
from pathlib import Path
p=Path("results/logo_paced_Y4oTFBoq")
def stamp(i):
    sec=1140+i/25
    return f"{int(sec//60):02d}:{sec%60:05.2f}"
def pct(a,q):
    return round(sorted(a)[max(0,math.ceil(q*len(a))-1)],2) if a else None
def read(name):
    with (p/(name+".csv")).open() as f:r=list(csv.DictReader(f))
    if len(r)!=39000 or any(int(x["frame0"])!=28500+i for i,x in enumerate(r)):
        raise ValueError(name+" unexpected frame indices")
    lag=[float(x["latency_ms"]) for x in r]
    # Time from max(scheduled arrival, preceding completion) to completion.
    # Includes scheduling, I/O and stalls. This is not pure GPU time.
    gap=[l-max(0,lag[i-1]-40) if i else l for i,l in enumerate(lag)]
    passed=[bool(int(x["passed"])) for x in r]
    emitted=[bool(int(x["emit"])) for x in r]
    late=[l>2000 for l in lag]
    spans=[]
    for flag,idx in itertools.groupby(range(len(r)),key=lambda i:late[i]):
        if flag:
            a=list(idx)
            spans.append((a[0],a[-1]+1))
    print(name,"| late",sum(late),"| late with tracks",sum(e and l for e,l in zip(emitted,late)),
          "| late stretches",len(spans),"| longest s",max((b-a for a,b in spans),default=0)/25)
    tracked=[g for g,k in zip(gap,passed) if k]
    print("Tracked frame elapsed ms p50/p95/max",pct(tracked,.5),pct(tracked,.95),pct(tracked,1),
          "| over 40ms",sum(g>40 for g in tracked),"/",len(tracked))
    print("Peak delay ms",round(max(lag),1),"at",stamp(lag.index(max(lag))))
    print("Largest elapsed gaps (time, ms, state, reset)",[(stamp(i),round(gap[i],1),r[i]["state"],r[i]["reset"]) for i in sorted(range(len(r)),key=gap.__getitem__,reverse=True)[:4]])
    return lag,gap,passed,spans
print("=== DELAY CHECK ===")
base=read("later_view")
lag,gap,passed,spans=read("later_logo")
print("Longest late stretches. Times are video timestamps.")
print("start,end_exclusive,late_frames,peak_ms,preceding_5s_tracked,preceding_5s_largest_gap_ms")
for a,b in sorted(spans,key=lambda x:x[0]-x[1])[:5]:
    j=max(0,a-125)
    print(stamp(a),stamp(b),b-a,round(max(lag[a:b]),1),sum(passed[j:a]),round(max(gap[j:a],default=0),1),sep=",")
print("Minute with delays | late frames | peak ms | tracked frames | median tracked elapsed ms (logo/view)")
for a in range(0,len(lag),1500):
    b=a+1500
    count=sum(l>2000 for l in lag[a:b])
    if not count:continue
    common=[i for i in range(a,b) if passed[i] and base[2][i]]
    print(stamp(a),count,round(max(lag[a:b]),1),sum(passed[a:b]),pct([gap[i] for i in common],.5),pct([base[1][i] for i in common],.5))
print("Elapsed gaps include I/O and scheduling. No individual component times recorded.")
PY
)
