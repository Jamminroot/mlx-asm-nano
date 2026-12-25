"""Append broken copies of the NANO_LONG kernels to a private nano_long41.metal."""
import re
import sys

path = sys.argv[1]
text = open(path).read()
for kernel, suffix, old, new in (
    ('long_prep', 'bound', 'rows[row].error=error*1.01f', 'rows[row].error=error*1e-4f'),  # bound far too small
    ('long_dot', 'half', 'mul.run(b,key,acc);', ''),  # a matmul with 11 bits of the query
    ('long_top', 'off', 'if(before<need)', 'if(before<need && need-before!=1u)'),  # loses one position
    ('long_top', 'skip', 'if(!fallback) return;', 'return;'),  # rows that need the old way are left undone
):
    body = re.search(r'^kernel void %s\(.*?^}\n' % kernel, text, re.S | re.M).group(0)
    assert body.count(old) == 1, (kernel, suffix)
    open(path, 'a').write(body.replace(old, new).replace(kernel + '(', f'{kernel}_{suffix}(', 1))
