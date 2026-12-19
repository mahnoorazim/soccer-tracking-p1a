#!/usr/bin/env bash
(
set -eu
cd "$HOME/soccer_tracking"
test -d results || { echo "Missing project results directory"; exit 1; }
py=python3
if [ -x .venv/bin/python ]; then py=.venv/bin/python; fi
"$py" -I -B - <<'PY'
# Private local archive. Reads summary tables and source, with no downloads or network operations.
from pathlib import Path
import json, re, sys, hashlib, zipfile, tempfile, os, platform
from importlib import metadata
from datetime import datetime,timezone
root=Path.cwd()
res=root/'results'
if res.is_symlink():raise SystemExit('Expected a local results directory')
primary={
'frozen_gsr_V8T97i35':'test_curve.csv valid_curve.csv test_clips.csv valid_clips.csv settings.json',
'frozen_mot_8dezkhqe':'combined.csv per_clip.csv excluded_references.csv settings.json',
'frozen_broadcast_oDmqXqs8':'timing.csv groups.csv boundaries.csv sample_overlap.csv settings.json',
'panorama_mXj1R3Rk':'metrics.json switches.csv persistence.csv settings.json',
'panorama_audit_bnS4G8l7':'temporal.csv gaps.csv',
'm7_sensitivity_REZMKZ62':'cost.json protocol.json metrics.csv five_minutes.csv persistence.csv'}
extra="""p1a_gsr5_8kfyvshr tracklab_gsr_8kfyvshr tracker_pair_cQNGNMyA eagle_LmsvXPA1 broadcast_pair_Lii2CbZZ broadcast_gate_a0NYrBzM replay_cues_r1P8ftIM logo_paced_Y4oTFBoq schedule_au6DrV3A auto_pitch_89RN2fwQ hybrid_pitch_f7vNgUrs pitch_core_BcNYO0UV team_pilot_pjm3d9xm roles_n7HAPrqO integrated_bavJ36QX dev_tradeoff_0vU8ZQyO id_dev_VIfEG4Oz reid_dev_7uHecpX3 live_motion_L9PTKuWX team_roles_dev_5OKuRmLy p1a_audit_XFFHeu0d ball_dev_f3b3dqs8 kit_dev_NvYkExb7 pitch_diag_3li71kAo filter_dev_vt8o1WnW loose4_live_yrZpLqKb heldout_D_20261210_025821_710043 pitch_pilot""".split()
allow=set("""summary.txt settings.json metadata.json metrics.json protocol.json cost.json runtime.json manifest.csv combined.csv per_clip.csv timing.csv groups.csv boundaries.csv episodes.csv center_seconds.csv sample_overlap.csv sample_hashes.json excluded_references.csv summary.csv results.csv timing_summary.csv quality.csv scores.csv metrics.csv switches.csv persistence.csv temporal.csv gaps.csv five_minutes.csv test_curve.csv valid_curve.csv test_local_curve.csv valid_local_curve.csv test_clips.csv valid_clips.csv clips.csv curve.csv comparison.csv ball.csv rules.csv teams.csv slots.csv broadcast_groups.csv map_comparison.csv run.py batch.py clock_stub.py engine.py tracker.py anchor.py motion.py core.py gate.py link.py linker.py live.py dev.py team.py teams.py role.py roles.py pipeline.py score.py evaluate.py""".split())
for names in primary.values():allow.update(names.split())
for split in ['valid','test']:
    for tag in ['pitch_only','pitch_role','pitch_role_team','full','full_100','full_250','full_500','full_1000','full_2000']:
        allow.add(split+'_'+tag+'.json')
# Skip suspicious content instead of silently editing source and invalidating hashes.
secret=re.compile(r"(?i)(?:hf_[a-z0-9]{15,}|gh[pousr]_[a-z0-9]{16,}|github_pat_|sk-[a-z0-9_-]{24,}|bearer\s+[a-z0-9._-]{12,}|-----BEGIN [^\n]*PRIVATE KEY|https?://[^\s/]+:[^\s/]+@|[?&](?:signature|x-amz-signature|token|sig)=|(?:password|secret|api[_-]?key|access[_-]?token|hf_token|token)[\"']?\s*[:=]\s*[\"'][^\"']{5,})")
seen={}; missing=[]; skipped=[]; total=0
env={'collected_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'platform':platform.system(),'current_environment_only':{}}
for pkg in ('torch','torchvision','ultralytics','numpy','scipy','opencv-python','opencv-python-headless','tracklab','sn-gamestate','sn-trackeval','ijson','SoccerNet'):
    try:env['current_environment_only'][pkg]=metadata.version(pkg)
    except metadata.PackageNotFoundError:pass
out=Path(tempfile.mkdtemp(prefix='p1a_evidence_',dir=res))
dest=out/'P1a_evidence.zip'
def record(name,data):
    global total
    if name in seen:return
    z.writestr(name,data)
    total+=len(data)
    seen[name]=hashlib.sha256(data).hexdigest()
def take(folder,names):
    if not folder.is_dir() or folder.is_symlink():return
    for name in sorted(names):
        p=folder/name
        if p.is_symlink() or not p.is_file() or p.resolve().parent!=folder:continue
        key=p.relative_to(root).as_posix()
        if p.stat().st_size>2500000 or total>45000000:
            skipped.append(key+' (size limit)');continue
        data=p.read_bytes()
        try:s=data.decode('utf8')
        except UnicodeError:skipped.append(key+' (binary)');continue
        if secret.search(s) or '\0' in s:
            skipped.append(key+' (content filter)');continue
        record(key,data)
with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for name in list(primary)+extra:
        folder=res/name
        take(folder,allow)
        if name in primary:
            absent=[x for x in ['summary.txt','run.py']+primary[name].split() if 'results/'+name+'/'+x not in seen]
            print(name,'|',('missing '+', '.join(absent)) if absent else 'key files present')
            missing.extend(name+'/'+a for a in absent)
    take(root/'src',set('baseline.py batch_tracking.py experiment_B.py experiment_C.py experiment_D.py experiment_E.py heldout_tracking.py kickoff_pitch_check.py paced_tracking.py score_tracking.py'.split()))
    runs=sorted(set(x.split('/')[1] for x in seen if x.startswith('results/')))
    import csv,math,io
    checks=[]
    def compare(idx,name,want,which=None,totals=False):
        path='results/'+list(primary)[idx]+'/'+name
        try:
            raw=z.read(path).decode('utf-8-sig')
            if name.endswith('.csv'):
                rows=[r for r in csv.DictReader(io.StringIO(raw)) if all(r.get(k)==str(v) for k,v in (which or {}).items())]
                if totals:
                    row={k:sum(float(r[k]) for r in rows) for k in want if k!='nrows'}
                    row['nrows']=len(rows)
                elif len(rows)!=1:raise ValueError('no unique row')
                else:row=rows[0]
            else:row=json.loads(raw)
        except (KeyError,ValueError,TypeError,UnicodeError):row={}
        for k,expected in want.items():
            try:
                val=float(row[k])
                if not math.isfinite(val):raise ValueError
                state='agree' if abs(val-expected)<(0.000001 if isinstance(expected,int) else 0.000501) else 'different'
            except (ValueError,KeyError,TypeError):
                val=None;state='unverified'
            checks.append(dict(path=path,where=which or {},field=k,expected=expected,stored=val,status=state))
    compare(0,'test_clips.csv',dict(nrows=49,eligible=33995,pos_by2s=34053,sec_10pos=1385,sec_10full=1385,skips=25,late_records=0,team_ref=450312,assigned=386727,correct=279257,slotted=205931),totals=True)
    compare(0,'valid_clips.csv',dict(nrows=5,eligible=3692,pos_by2s=3708,sec_10pos=150,sec_10full=145,late_records=0),totals=True)
    for ms in [100,250,500,1000,2000]:
        compare(0,'test_curve.csv',dict(F1=81.43 if ms==100 else 82.78,IDF1=53.05 if ms==100 else 53.87,GS_HOTA=16.281 if ms==100 else 16.693),dict(ms=ms))
        compare(1,'combined.csv',dict(HOTA=49.3834 if ms==100 else 50.0567,IDF1=55.8549 if ms==100 else 56.2625),dict(group='test',mode='boxes',ms=ms))
    for split,values in [('valid',[54.495,52.128,34.131,16.764]),('test',[54.281,51.643,41.172,16.693])]:
        for tag,value in zip(['pitch_only','pitch_role','pitch_role_team','full'],values):
            compare(0,split+'_'+tag+'.json',dict(value=value))
    for mode,hota,idf,sw in [('boxes',50.0567,56.2625,7478),('position_raw',48.6244,55.3342,7213),('position_link',48.91,56.0032,6368)]:
        compare(1,'combined.csv',dict(HOTA=hota,IDF1=idf,switches=sw),dict(group='test',ms=2000,mode=mode))
    compare(2,'timing.csv',dict(frames=67500,late=0,skips=4,timely_pos=46526,timely_slot=46208,p95_ms=69.69,max_ms=205.32),dict(window='all_00_45'))
    for window,n,p,q,replay,center in [('dev_13_19',170,168,168,1297,4240),('later_19_45',1125,1104,1098,3656,27827)]:
        compare(2,'timing.csv',dict(center_seconds=n,ge10_pos=p,ge10_slot=q),dict(window=window))
        compare(2,'groups.csv',dict(frames=replay,box_frames=0,pos_frames=0),dict(window=window,group='replay'))
        compare(2,'groups.csv',dict(pos_2s=center),dict(window=window,group='live_center'))
    compare(3,'metrics.json',dict(ref=1487717,pred=871039,matched=11989,pred_ids=18987,IDF1=0.06,switches=2539,eligible=0))
    compare(5,'cost.json',dict(frames=67500,late=0,timely_position_frames=46526,estimated_90min_machine_hours=1.50001))
    for radius,matches,idf,sw,lagvals in [
      (10,172049,0.402,10243,[85.708,29.253,11.441,0.619,0,0]),
      (20,444845,0.791,18776,[82.637,30.922,11.601,0.818,0.015,0]),
      (40,697545,1.182,26568,[80.947,33.213,13.633,1.093,0.061,0]),
      (80,747912,1.293,34592,[77.322,32.375,13.673,1.163,0.063,0])]:
        compare(5,'metrics.csv',dict(matches=matches,local_IDF1=idf,switches=sw),dict(radius_px=radius))
        for lag,number in zip([1,5,10,30,60,300],lagvals):
            compare(5,'persistence.csv',dict(conditional_pct=number),dict(radius_px=radius,lag_s=lag))
    record('report_checks.json',json.dumps(checks,indent=2,allow_nan=False).encode())
    report=dict(primary_missing=missing,skipped=skipped,folders_with_files=runs,other_missing_folders=[x for x in extra if x not in runs],environment=env)
    record('inventory.json',json.dumps(report,indent=2).encode())
    record('README.txt',b'Private supporting evidence. Review before sharing. Selected source, summaries and metadata only. Source paths can be local. No raw tracking streams, footage, weights or labels. Not a standalone reproduction package. Check inventory.json for missing items. SHA256SUMS covers all members except itself.\n')
    z.writestr('SHA256SUMS',''.join(v+'  '+k+'\n' for k,v in sorted(seen.items())))
with zipfile.ZipFile(dest) as z:
    if z.testzip() is not None:raise SystemExit('CRC verification failed')
    for k,v in seen.items():
        if hashlib.sha256(z.read(k)).hexdigest()!=v:raise SystemExit('Checksum failure '+k)
print('=== P1A EVIDENCE SUMMARY ===')
print('Run folders',len(runs),'| files verified',len(seen),'| key files missing',len(missing),'| skipped',len(skipped))
print('Additional folders without files',report['other_missing_folders'])
print('Selected report values vs stored tables', {k:sum(r['status']==k for r in checks) for k in ['agree','different','unverified']})
for r in [c for c in checks if c['status']!='agree'][:8]:
    print(r['status'],Path(r['path']).name,r['where'],r['field'],'expected',r['expected'],'stored',r['stored'])
print('ZIP SHA256',hashlib.sha256(dest.read_bytes()).hexdigest())
print('Saved',dest)
print('No transfer performed. Keep this ZIP private and inspect inventory.json before sharing.')
PY
)
