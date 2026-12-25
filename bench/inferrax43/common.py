"""Shared cases for ours.py and theirs.py: 12 holdout prompts and the inferrax Dijkstra prompt.

INFERRAX is an inferrax checkout.
"""
import json,subprocess as sp,sys,os
ROWS=json.load(open(os.path.join(os.path.dirname(__file__),'..','nano_holdout.json')))
import re
src=open(os.environ['INFERRAX']+'/benchmarks/compare.py').read()
m=re.search(r'CODE_PROMPT_MISTRAL5 = (\(.*?\n\))',src,re.S)
DIJ=eval(m.group(1),{'__builtins__':{}})
def cases():
    out=[]
    for r in ROWS:
        p=r['req']['parts']; assert p[0]==36 and p[2]==37 and p[3]==3 and p[5]==4 and len(p)==6,r['name']
        out.append((r['name'],p,p[4],513,r['req']['seed']))
    out.append(('their_dijkstra',[36,'{"reasoning_effort": "low"}',37,3,DIJ,4],DIJ,128,1))
    return out
def safe():
    assert sp.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level'],text=True).strip()=='1','pressure'
    assert 'AC Power' in sp.check_output(['pmset','-g','batt'],text=True)
    assert sp.run(['lsof','-nP','-iTCP:8097','-sTCP:LISTEN'],capture_output=True).returncode==1,'service up'
def rep(ids): # share of 8-grams seen before
    s=set();d=0
    for i in range(len(ids)-7):
        g=tuple(ids[i:i+8]);d+=g in s;s.add(g)
    return round(d/max(1,len(ids)-7),3)
