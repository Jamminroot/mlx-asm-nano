"""Full-worker interleaved verifier trials. Caller owns the GPU lock."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from nano_soak import send


def run(worker, src, shards, lab, tag):
    dense='dense' in tag
    exe=src/'build'/('nano-vdense' if dense else 'nano-vrec')
    if not dense:
        subprocess.run([exe,'--test-tree'],cwd=src,check=True)
    os.environ['NANO_WIRE']='1'
    rows=json.loads((src/'bench/nano_holdout.json').read_text())
    log=lab/f'{tag}.log'
    results=[]
    refs={}
    modes=[]
    with tempfile.TemporaryDirectory() as tmp, worker([exe,*shards],tmp,log) as p:
        assert p.stdout.read(8)==b'\xf0\xff\xff\xff\x01\0\0\0',log.read_text()[-500:]
        def request(mode,parts,limit,seed):
            (Path(tmp)/'vr.mode').write_text(str(mode))
            modes.append(mode)
            return send(p,parts,limit,seed,1)
        request(0,[3,'Write a story.',4],97,17)
        orders=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
        for i in range(0,len(rows),2):
            for j in range(4):
                for k in (i,i+1):
                    mode=orders[k%4][j]
                    row=rows[k]
                    req=row['req']
                    ids,text,m=request(mode,req['parts'],321,req['seed']+(613629 if dense else 192731))
                    ref=ids,text,m['sha256'],m['prompt'],m['reason']
                    assert not m['cached'] and refs.setdefault(k,ref)==ref,(k,mode,m)
                    results.append(dict(m,name=row['name'],mode=mode,n=len(ids)))
            print(len(results),'requests exact',flush=True)
    assert [int(r.split()[1]) for r in log.read_text().splitlines() if r.startswith('vrec ')]==modes
    (lab/f'{tag}.json').write_text(json.dumps(results))
