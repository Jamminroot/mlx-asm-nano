"""Caller owns GPU lock. Compare early draft submission and CPU QoS within one worker."""
import json
import os
from pathlib import Path
import tempfile
from nano_soak import send


def profile(worker, src, shards, lab, tag):
    """PU_PROFILE=1 build; compare frames with the uninstrumented control."""
    from statistics import median
    os.environ['NANO_WIRE']='1'
    rows=json.loads((src/'bench/nano_holdout.json').read_text())
    refs={r['name']:r for r in json.loads((lab/'pu40qos.json').read_text()) if not r['mode']}
    log=lab/f'{tag}.log'
    with tempfile.TemporaryDirectory() as tmp, worker([src/'build/nano-pu-profile',*shards],tmp,log) as p:
        (Path(tmp)/'pu.mode').write_text('1')
        assert p.stdout.read(8)==b'\xf0\xff\xff\xff\x01\0\0\0'
        send(p,[3,'Write a story.',4],97,17,1)
        for row in rows:
            req=row['req']
            _,_,m=send(p,req['parts'],321,req['seed']+70192,1)
            assert all(m[k]==refs[row['name']][k] for k in ('sha256','prompt','cached','reason','tokens'))
    text=log.read_text()
    assert 'native MTP 957: CDF 3 high 128' in text
    groups=[]
    for line in text.splitlines():
        if line.startswith('PU '):
            groups.append([])
        if line.startswith('cycle '):
            groups[-1].append(tuple(map(float,line.split()[1:])))
    assert len(groups)==1+len(rows)
    samples=[]
    for g in groups[1:]:
        assert len(g)>1
        for (a,b,c,d),nxt in zip(g,g[1:]):
            samples.append((b-a,c-b,d-c,d-a,nxt[0]-a))
    print(len(samples),'within-request intervals; 12 exact replies')
    for name,col in zip(('draft','gap','verify+commit','span','next start'),zip(*samples)):
        print(name,'ms median/p95',round(1000*median(col),4),round(1000*sorted(col)[int(.95*len(col))],4))
    print('draft fraction of summed start intervals',sum(r[0] for r in samples)/sum(r[4] for r in samples))


def run(worker, src, shards, lab, tag):
    os.environ['NANO_WIRE']='1'
    rows=json.loads((src/'bench/nano_holdout.json').read_text())
    orders=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
    log=lab/f'{tag}.log'
    results=[]
    refs={}
    modes=[]
    with tempfile.TemporaryDirectory() as tmp, worker([src/'build/nano-pu',*shards],tmp,log) as p:
        assert p.stdout.read(8)==b'\xf0\xff\xff\xff\x01\0\0\0'
        def request(mode,parts,limit,seed):
            (Path(tmp)/'pu.mode').write_text(str(mode))
            modes.append(mode)
            return send(p,parts,limit,seed,1)
        request(0,[3,'Write a story.',4],97,17)
        for block in range(3):
            for j in range(4):
                for k in range(4):
                    i=block*4+k
                    mode=orders[k][j]
                    row=rows[i]
                    req=row['req']
                    ids,text,m=request(mode,req['parts'],321,req['seed']+70192)
                    ref=ids,text,m['sha256'],m['prompt'],m['reason']
                    assert not m['cached'] and refs.setdefault(i,ref)==ref, (i,mode,m)
                    results.append(dict(m,name=row['name'],mode=mode,n=len(ids)))
                print('block',block,'pass',j,'exact',len(results),flush=True)
    records=[line.split() for line in log.read_text().splitlines() if line.startswith('PU ')]
    assert [int(r[1]) for r in records]==modes
    assert all(int(r[3])&1==m&1 for r,m in zip(records,modes))
    print('mode, flags, QoS',sorted({tuple(r[1::2]) for r in records}))
    assert len({r[5] for r in records})==2
    (lab/f'{tag}.json').write_text(json.dumps(results))
