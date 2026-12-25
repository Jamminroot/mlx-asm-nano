"""OUT TEMPERATURE PASSES. Needs MLXASM_ROOT, NANO_SHARD1, NANO_SHARD2, NANO_WIRE=1 and the NANO_* flags.
"""
import sys,os,json,subprocess as sp
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')]
import common,nano_soak
out,temp,passes=sys.argv[1],float(sys.argv[2]),int(sys.argv[3])
root=os.environ['MLXASM_ROOT']
sh=[os.environ['NANO_SHARD1'],os.environ['NANO_SHARD2']]
common.safe()
p=sp.Popen([root+'/build/mlx-asm-nano',*sh],cwd=root,stdin=sp.PIPE,stdout=sp.PIPE,stderr=open(out+'.log','w'))
print('ready',p.stdout.read(8).hex(),flush=True)
res=[]
try:
    C=common.cases(); nano_soak.send(p,C[5][1],200,9,temp)
    for k in range(passes):
        for name,parts,_,lim,seed in C:
            common.safe(); ids,text,m=nano_soak.send(p,parts,lim,seed,temp)
            res.append(dict(name=name,n=len(ids),decode=m['decode'],ttft=m['ttft'],cached=m['cached'],prompt=m['prompt'],rep=common.rep(ids),text=text.decode('utf8','replace')))
            print(k,name,len(ids),round((len(ids)-1)/m['decode'],1),'rep',res[-1]['rep'],flush=True)
finally:
    p.stdin.close()
    try: p.wait(30)
    except Exception: p.kill()
json.dump(res,open(out+'.json','w'),ensure_ascii=False)
