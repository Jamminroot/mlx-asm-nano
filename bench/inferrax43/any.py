"""OUT ENGINE PASSES [limit_cases]. Times any engine over its HTTP chat stream.

ENGINE: nano, llama, llama-mtp1, asm, asm-q8, asm-bf16, omlx or omlx-mtp.
Paths come from the environment, only for the engine in use:
  nano         MLXASM_ROOT and the NANO_* flags; QWEN_WORKER, QWEN_GGUF
  llama*       LLAMA_SERVER, NANO_MTP_PATH (the MXFP4 GGUF)
  asm*         MLX_ASM (checkout), MLX_ASM_MODEL (Mistral safetensors)
  omlx*        OMLX (program), OMLX_MODELS (parent folder), OMLX_MODEL (name)
"""
import sys,os,json,subprocess as sp,time,urllib.request as U,urllib.error
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import common
out,eng,passes=sys.argv[1],sys.argv[2],int(sys.argv[3]); only=int(sys.argv[4]) if len(sys.argv)>4 else 99
common.safe(); P=18176; B=f'http://127.0.0.1:{P}'; E=os.environ
env=dict(E); cwd=None; model='nano'
L=[E.get('LLAMA_SERVER'),'--host','127.0.0.1','--port',str(P),'-c','8192','-np','1','-ngl','all','-fa','on','-lm','none','--jinja','--chat-template-kwargs','{"reasoning_effort":"low"}']
if eng=='llama': cmd=L+['-m',E['NANO_MTP_PATH']]
elif eng.startswith('llama-mtp'): cmd=L+['-m',E['NANO_MTP_PATH'],'--spec-type','draft-mtp','--spec-draft-n-max',eng[9:] or '3']
elif eng.startswith('asm'):
    cwd=E['MLX_ASM']; cmd=['build/mlx-asm',E['MLX_ASM_MODEL'],'--backend','metal','--serve','--host','127.0.0.1','--port',str(P),'--ctx','8192']
    if eng=='asm-q8': env['MLXASM_NC_Q4S_DENSE']='0'
    if eng=='asm-bf16': env['MLXASM_NC_QUANT']='bf16'; env['MLXASM_NC_Q4S_DENSE']='0'
elif eng=='nano':
    env.pop('NANO_WIRE',None); env['MLXASM_API_KEY']='x'; model='nemochonk-nano-95b-a7b'
    cmd=[env['MLXASM_ROOT']+'/build/nano-server',E['QWEN_WORKER'],E['QWEN_GGUF'],'--ctx','65536','--host','127.0.0.1','--port',str(P),'--serve']
elif eng.startswith('omlx'):
    base=os.path.abspath(out)+'-omlx'; os.makedirs(base,exist_ok=True); model=E['OMLX_MODEL']
    s=dict(mtp_enabled=eng.endswith('-mtp'))
    json.dump(dict(version=4,models={model:s}),open(base+'/model_settings.json','w'))
    cmd=[E['OMLX'],'serve','--model-dir',E['OMLX_MODELS'],'--host','127.0.0.1','--port',str(P),'--base-path',base,'--api-key','x','--no-cache','--headless','--no-hf-cache','--memory-guard','off']
p=sp.Popen(cmd,cwd=cwd,env=env,stdout=open(out+'.log','w'),stderr=sp.STDOUT)
def call(text,lim):
    b=json.dumps(dict(model=model,messages=[dict(role='user',content=text)],max_tokens=lim,temperature=0,stream=True,reasoning_effort='low',chat_template_kwargs=dict(reasoning_effort='low'),stream_options=dict(include_usage=True))).encode()
    t0=time.perf_counter();first=last=None;u=None;tm=None;txt='';fin=None
    with U.urlopen(U.Request(B+'/v1/chat/completions',data=b,headers={'Content-Type':'application/json','Authorization':'Bearer x'}),timeout=150) as r:
        for raw in r:
            if not raw.startswith(b'data:') or b'[DONE]' in raw: continue
            o=json.loads(raw[5:]);u=o.get('usage') or u;tm=o.get('timings') or o.get('mlx_asm_stats') or tm
            for c in o.get('choices') or []:
                d=c.get('delta') or {};s=(d.get('reasoning_content') or d.get('reasoning') or '')+(d.get('content') or '');fin=c.get('finish_reason') or fin
                if s: last=time.perf_counter();first=first or last;txt+=s
    return dict(n=u['completion_tokens'],prompt=u['prompt_tokens'],ttft=first-t0,decode=last-first,text=txt,stats=tm,fin=fin)
res=[]
try:
    t0=time.time()
    while True:
        assert p.poll() is None and time.time()-t0<240,open(out+'.log').read()[-2500:]
        try: U.urlopen(U.Request(B+'/v1/models',headers={'Authorization':'Bearer x'}),timeout=3); h=1
        except urllib.error.HTTPError as e: h=0
        except OSError: h=0
        if h:
            try: call('Say hi.',16); break
            except urllib.error.HTTPError as e:
                if e.code!=503: print(e.code,e.read()[:600]); raise
        time.sleep(.5)
    print('ready',round(time.time()-t0,1),'s',flush=True)
    for k in range(passes):
        for name,_,text,lim,_ in common.cases()[:only]:
            common.safe(); r=call(text,lim); r.update(name=name,k=k,rep=common.rep(r['text'].split())); res.append(r)
            st=r['stats'] or {}
            print(k,name,r['n'],round((r['n']-1)/r['decode'],1),'prompt',r['prompt'],'own',{x:st[x] for x in('predicted_per_second','draft_n','draft_n_accepted','decode_tps','accept_rate') if x in st},'rep',r['rep'],r['fin'],flush=True)
finally:
    p.terminate()
    try: p.wait(20)
    except Exception: p.kill()
    json.dump(res,open(out+'.json','w'),ensure_ascii=False)
