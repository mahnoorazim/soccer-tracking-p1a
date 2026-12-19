"""Check the archive and selected published tables. No VM data needed."""
import argparse
import ast
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def checksum_list(manifest,folder):
    n=0
    for line in (ROOT/manifest).read_text().splitlines():
        digest,name=line.split('  ',1)
        path=folder/name
        require(path.resolve().is_relative_to(folder.resolve()),'Path outside folder')
        require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,'SHA-256 mismatch for '+name)
        n+=1
    print('SHA-256 matches for',n,'files in',folder,flush=True)

def read(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def paper(tag):
    with (ROOT/'tables'/('Table_'+tag+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.reader(f))[1:]

def numbers(values):
    return [float(str(v).replace(',','')) for v in values]

def check_tables():
    idx=read('tables/index.csv')
    require(len(idx)==len(set(r['file'] for r in idx))==32,'Table inventory')
    for x in idx:
        require(read('tables/'+x['file']),x['file'])
    require(len(read('script_index.csv'))==len(list((ROOT/'scripts').glob('*.sh')))==55,'Script inventory')
    roles=read('reported/roles.csv')
    for row,r in zip(paper('11'),roles,strict=True):
        counts=[int(r['clip_wins'])+int(r['ties'])+int(r['losses']),r['seconds'],r['pg10'],r['base10'],r['pair10'],int(r['pair10'])-int(r['base10'])]
        require(row[0].lower()==r['game'] and numbers(row[1:])==numbers(counts),'Table 11')
    for row,r in zip(paper('12a'),read('reported/timing.csv'),strict=True):
        vals=[r[k] for k in ('hz','p50','p95','p99','max_ms','late')]
        require(row[0].lower()==r['run'] and numbers(row[1:])==numbers(vals),'Table 12a')
    curve=read('reported/deadlines.csv')
    require([int(r['ms']) for r in curve]==[40,60,80,100,150,250,500,1000,2000],'Deadlines')
    for j,r in enumerate(curve):
        row=paper('12b')[min(j,5)]
        vals=[r[k] for k in ('late','base1','pg10','base10','pair10')]
        require(numbers(row[1:])==numbers(vals) and r['base1']==r['pair1'],'Table 12b')
    for row,r in zip(paper('12c'),read('reported/inserts.csv'),strict=True):
        require(numbers(row[1:-1])==numbers([r[k] for k in ('frames','flag','boxes','pg2s')]),'Table 12c frames')
        require(numbers(row[-1].split('/'))==numbers([r['events_with_pg'],r['events']]),'Table 12c events')
    for row,stats in zip(paper('D1'),read('controls/identity/synthetic_summary.csv'),strict=True):
        values=[row[0].split()[0]]+row[2:5]+row[5].split('/')+row[6].split('/')
        keys=['noise_m','base_identity_pct','repair_identity_pct','confirmed_identity_pct',
              'confirmed_better','confirmed_worse','base_changes','confirmed_changes']
        require(numbers(values)==numbers([stats[k] for k in keys]),'Table D1')
    form=read('controls/formation/expected.csv')
    for i,r in enumerate(form):
        offset=3*(i//4)+1
        require(numbers(paper('D2')[i%4][offset:offset+2])==numbers([r['base_pct'],r['pair_pct']]),'Table D2')
    print('32 table exports and 55 launchers indexed. Selected values agree in 11, 12a, 12b, 12c, D1 and D2.',flush=True)
    subprocess.run([sys.executable,'-B',str(ROOT/'reported/check.py')],check=True)

def run_controls():
    import numpy,scipy
    print('Rerunning CPU controls with NumPy',numpy.__version__,'and SciPy',scipy.__version__,flush=True)
    with tempfile.TemporaryDirectory() as work:
        for case in ('identity','formation'):
            path=Path(work)/case
            path.mkdir()
            for py in (ROOT/'controls'/case).glob('*.py'):
                shutil.copyfile(py,path/py.name)
        for name,args in [('dev',['--dev']),('',[])]:
            folder=Path(work)/'identity'
            subprocess.run([sys.executable,'-B','stress.py']+args,cwd=folder,check=True,stdout=subprocess.PIPE)
            for csvfile in ('synthetic_summary.csv','synthetic_trials.csv'):
                actual=read(folder/name/csvfile)
                expected=read(ROOT/'controls/identity'/name/csvfile)
                if csvfile=='synthetic_trials.csv':
                    # Digest of float arrays may depend on NumPy build. Compare trial outcomes.
                    for item in actual+expected:
                        item.pop('scene_sha256',None)
                require(actual==expected,'Identity output differs in '+name+'/'+csvfile)
            print('Identity',name or 'follow-up','passed.',flush=True)
        out=subprocess.check_output([sys.executable,'-B','sim.py'],cwd=Path(work)/'formation',text=True)
        actual=[{k:str(v) for k,v in ast.literal_eval(line).items()} for line in out.splitlines() if line]
        require(actual==read('controls/formation/expected.csv'),'Formation control results differ')
        print('All eight formation scenarios passed.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls',action='store_true',help='Rerun synthetic experiments in a temporary directory')
    parser.add_argument('--papers',type=Path,help='Directory containing the submitted p1a final.pdf')
    args=parser.parse_args()
    checksum_list('SHA256SUMS',ROOT)
    if args.papers:
        checksum_list('paper_sha256.txt',args.papers)
    check_tables()
    if args.controls:
        run_controls()
