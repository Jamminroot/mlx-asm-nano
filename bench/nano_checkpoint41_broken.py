"""Write broken copies of nano_checkpoint41.inc, one directory each: src test out."""
import os
import sys

BROKEN = {
    'partition': ('if(pos+w>common || ckCode(&span)!=ckStep[k]) break;', 'if(pos+w>common) break;'),
    'tokens': ('unsigned common=nano_prefix(ckIds,new,MIN(ckClean,prompt-1));', 'unsigned common=MIN(ckClean,prompt-1);'),
    'keep_beyond': ('while(ckCount && ck[ckCount-1].at>at) ckCount--;', ''),
    'pending_row': ('ckCopy(c->data,from,0,mtp);', 'ckCopy(c->data,from,0,0);'),
    'watermark': ('mtp?from-1:0', 'mtp?from:0'),
    'nomtp': (' || (CK_NEEDS_MTP(prompt) && !ck[i-1].mtp)', ''),
    'dirty': ('ckLive=start==ckClean && pos==start;', 'ckLive=1;ckClean=start;'),
    'slot': ('(at&7)*n;\n        memcpy', '((at+1)&7)*n;\n        memcpy'),
    'width_only': ('return s->width|(s->tail!=0)<<10|s->activeTile<<11;', 'return s->width;'),
    'last_token': ('MIN(ckClean,prompt-1)', 'MIN(ckClean,prompt)'),
}
source, test, out = sys.argv[1:]
text = open(source).read()
for name, (old, new) in BROKEN.items():
    assert text.count(old) == 1, name
    os.makedirs(f'{out}/{name}')
    open(f'{out}/{name}/nano_checkpoint41.inc', 'w').write(text.replace(old, new))
    open(f'{out}/{name}/test.m', 'w').write(open(test).read())
