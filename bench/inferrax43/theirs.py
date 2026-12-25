"""OUT QUANT PASSES [claim]. Needs INFERRAX and INFERRAX_MODEL.

Pass -1 only warms the prompts. claim runs the author settings on Dijkstra.
"""
import sys,os,json,subprocess as sp,time,urllib.request as U
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import common
out,quant,passes=sys.argv[1],sys.argv[2],int(sys.argv[3])
claim=len(sys.argv)>4; common.safe(); B='http://127.0.0.1:18176'
p=sp.Popen([os.environ['INFERRAX']+'/target/release/inferrax','serve',os.environ['INFERRAX_MODEL'],'--plain','--host','127.0.0.1','--port','18176','--quant',quant,'--expert-cache-mib','28672' if claim else '49152','--lookahead','3','--cc','2','--max-model-len','16384','--prefix-cache-entries','0','--thinking','off' if claim else 'low',*(['--shared-cache-mib','12288'] if quant=='bf16' else [])],stdout=open(out+'.log','w'),stderr=sp.STDOUT)
def health(): return json.load(U.urlopen(B+'/health',timeout=5))
res=[]
try:
    for i in range(240):
        assert p.poll() is None,open(out+'.log').read()[-1500:]
        try: h=health();break
        except OSError: time.sleep(.5)
    print(json.dumps(h)[:900],flush=True)
    for k in range(-1,passes):          # pass -1 only warms the same prompts
        for name,_,text,lim,_ in (common.cases()[-1:] if claim else common.cases()):
            common.safe(); h0=health()
            body=json.dumps(dict(model='m',messages=[dict(role='user',content=text)],max_tokens=lim,stream=True,stream_options=dict(include_usage=True),**({} if claim else dict(reasoning_effort='low')))).encode()
            t0=time.perf_counter();first=last=None;u=None;txt=''
            with U.urlopen(U.Request(B+'/v1/chat/completions',data=body,headers={'Content-Type':'application/json'}),timeout=120) as r:
                for raw in r:
                    if not raw.startswith(b'data: ') or raw.strip()==b'data: [DONE]':continue
                    o=json.loads(raw[6:]);u=o.get('usage') or u
                    for c in o.get('choices',[]):
                        d=c.get('delta',{});s=(d.get('reasoning_content') or '')+(d.get('content') or '')
                        if s: last=time.perf_counter();first=first or last;txt+=s
            h1=health();n=u['completion_tokens'];g=lambda h,a,b:h[a][b]
            sd=lambda key:{x:h1[key][x]-h0[key][x] for x in h1[key] if isinstance(h1[key][x],int) and not isinstance(h1[key][x],bool)}
            dk=next((x for x in h1 if isinstance(h1[x],dict) and 'verified' in h1[x]),None)
            r=dict(name=name,n=n,decode=last-first,ttft=first-t0,prompt=u['prompt_tokens'],draft=sd(dk) if dk else None,miss=h1['expert_cache']['misses']-h0['expert_cache']['misses'],rep=common.rep(txt.split()),text=txt,k=k)
            print(k,name,n,round((n-1)/r['decode'],1),'prompt',r['prompt'],r['draft'],'miss',r['miss'],'rep',r['rep'],flush=True)
            if k>=0: res.append(r)
finally:
    p.terminate()
    try: p.wait(15)
    except Exception: p.kill()
json.dump(res,open(out+'.json','w'),ensure_ascii=False)
