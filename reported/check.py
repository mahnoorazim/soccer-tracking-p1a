"""Check the reported aggregates, optionally against the original run tables. Python 3."""
import csv
import sys
from pathlib import Path
directory = Path(__file__).resolve().parent

def load(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def verify(test, message):
    if not test:
        raise ValueError(message)

def match(x, y, key):
    verify(float(x) == float(y), f"{key} differs, got {x}, expected {y}")

def totals(rows, key):
    return sum(int(r[key]) for r in rows)

role = load(directory/"roles.csv")
st = load(directory/"stability.csv")[0]
timing = load(directory/"timing.csv")
deadlines = load(directory/"deadlines.csv")
inserts = load(directory/"inserts.csv")
allrow = role[-1]
verify([r["game"] for r in role] == ["2","3","5","all"], "Game grouping")
for k in list(allrow)[1:]:
    match(totals(role[:-1], k), allrow[k], k)
for r in role:
    n,b,p,available = [int(r[k]) for k in ["seconds","base10","pair10","pg10"]]
    match(n, 30*sum(int(r[k]) for k in ("clip_wins","ties","losses")), "Duration")
    verify(max(b,p)<=available<=n and b<=int(r["base1"])<=n and p<=int(r["pair1"])<=n,"Role bounds")
    match(b+int(r["gained10"])-int(r["lost10"]),p,"Paired change")
    print(f"Game {r['game']}   All seconds {b/n:.2%} to {p/n:.2%}   Net {p-b:+d} s   Conditional {b/available:.2%} to {p/available:.2%}")
print(f"Net coverage change {100*(p-b)/n:+.2f} percentage points")
print(f"Extra outfield observations {int(st['pair_out'])-int(st['base_out']):,}")
print(f"Change in slot changes per 100 links {float(st['pair_changes_per_100'])-float(st['base_changes_per_100']):+.3f}")
verify([int(r['ms']) for r in deadlines]==[40,60,80,100,150,250,500,1000,2000],"Budgets")
for t in timing:
    q=[float(t[k]) for k in ["p50","p95","p99","max_ms"]]
    verify(q==sorted(q) and 0<=q[0]<=q[3]<2000 and int(t["late"])==0,"Delay range")
for r in deadlines:
    for k in ('1','10'):
        verify(max(int(r['base'+k]),int(r['pair'+k]))<=int(r['pg'+k])<=600,"Deadline counts")
    if int(r['ms'])>=float(timing[0]['max_ms']):
        match(r['late'],0,'Late records')
for r,t in zip(deadlines,deadlines[1:]):
    for k in list(r)[1:]:
        verify((int(t[k])-int(r[k]))*(-1 if k=='late' else 1)>=0,"Curve order "+k)
rr,sl = inserts
for r,duration in [(rr,6),(sl,4)]:
    match(int(r['events'])*duration*25,r['frames'],'Insert length')
    verify(int(r['pg2s'])<=int(r['pg'])<=int(r['boxes'])<=int(r['frames']),'Insert counts')
    print(f"{r['kind']} frames emitting a position {int(r['pg'])/int(r['frames']):.2%}")
print(f"Emission on repeats with an earlier position {int(rr['repeat_pg_on_source_pg'])/int(rr['source_pg']):.2%}")
print("Aggregate arithmetic passed.")
if len(sys.argv)==1:
    print("No original VM tables supplied. Only transcribed numbers were checked.")
    sys.exit(0)
root=Path(sys.argv[1])
clips=load(root/'roles_clips.csv')
verify(len(clips)==len({x["clip"] for x in clips})==44,"44 distinct clips")
for r in role:
    sub=[x for x in clips if r['game']=='all' or x['game']==r['game']]
    for k in ['seconds','base1','pair1','pg10','base10','pair10','gained10','lost10']:
        match(totals(sub,{'gained10':'gain10','lost10':'loss10'}.get(k,k)),r[k],k)
    deltas=[int(x['pair10'])-int(x['base10']) for x in sub]
    for k,v in [('clip_wins',sum(x>0 for x in deltas)),('ties',deltas.count(0)),('losses',sum(x<0 for x in deltas))]:
        match(v,r[k],k)
for k in ('base_out','pair_out','links'):
    match(totals(clips,k),st[k],k)
for k,col in [('base','a'),('pair','b')]:
    match(round(100*totals(clips,col)/int(st['links']),3),st[k+'_changes_per_100'],k)
def compare(rows,reported,key):
    lookup={r[key]:r for r in rows}
    verify(len(lookup)==len(rows)==len(reported),"Row count for "+key)
    for r in reported:
        for k,value in r.items():
            if k!=key:match(lookup[r[key]][k],value,k)
compare(load(root/'timing.csv'),timing,'run')
compare([x for x in load(root/'curve.csv') if x['run']=='original'],deadlines,'ms')
events=load(root/'inserts.csv')
verify(len(events)==20,"Controlled event count")
for r in inserts:
    sub=[x for x in events if x['kind']==r['kind']]
    match(len(sub),r['events'],'event count')
    match(sum(int(x['pg'])>0 for x in sub),r['events_with_pg'],'events with positions')
    for k in ['frames','flag','boxes','pg','pg2s','repeat_pg_on_source_pg','source_pg']:
        if r[k]:match(totals(sub,k),r[k],k)
print('Original result tables agree with the transcribed summaries.')
