"""Compare fake-device traces of the base worker and of NANO_VHEAD=1.

Only the four-row screen may change: two kernels, the bounds they use, one
extra packing step. Everything else must be equal up to buffer numbering.
"""
import glob
import re
import sys

arity = {}
for f in glob.glob('src/metal/nano*.metal') + glob.glob('bench/nano*.metal'):
    for name, args in re.findall(r'^kernel void (\w+)\(([^{]*)\)\s*\{', open(f).read(), re.M):
        arity[name] = sum(bool(re.match(r'\s*(device|constant|R|F|BW)\b', x)) for x in args.split(','))


def load(path):
    lines = []
    for text in open(path):
        w = text.split()
        if w[0] in ('threads', 'groups'):
            args = {int(k): v for k, v in (a.split('=') for a in w[3:])}
            n = arity.get(w[1], 16)
            lines.append((w[0], w[1], w[2], [args[i] for i in sorted(args) if i < n]))
        else:
            lines.append(tuple(w))
    return lines


def base(ref):
    return ref.split(':')[0]


old, new = map(load, sys.argv[1:3])
at = [i for i, l in enumerate(new) if l[1:2] == ('vhead_pack',)]
assert len(at) == 1 and new[at[0] - 1][1] == 'h6_pack', at
_, _, size, (weights, columns, codes, rest, bounds, fine) = new.pop(at[0])
assert size == '65536x1/128'
for ref, words in ((columns, 3072), (codes, 262144 * 384), (rest, 262144 * 192), (bounds, 262144 * 2), (fine, 262144)):
    assert ref.endswith(f':{words * 4}+0'), ref
quant = next(l for l in new if l[1:2] == ('vhead_quant',))[3]
hidden, _, scaled, digits, scale = quant
assert quant[1] == columns and [r.split(':')[1] for r in quant[2:]] == ['49152+0', '24576+0', '16+0']
private = {base(r) for r in (columns, fine, digits, scale, scaled)}
new = [l for l in new if not (l[0] == 'data' and base(l[1]) in private)]
# The old pair of screens ran side by side; vhead_four waits for vhead_quant.
for i in [i for i, l in enumerate(new) if l[1:2] == ('vhead_four',)][::-1]:
    assert new[i - 1][0] == 'barrier' and new[i - 2][1] == 'vhead_quant', new[i - 2:i + 1]
    del new[i - 1]
# head_exact read its dimensions from a buffer, vhead_exact has them built in.
dims = [base(next(l for l in t if l[1:2] == ('head_mask',))[3][0]) for t in (old, new)]
assert any(l[1:2] == ('head_exact',) and base(l[3][0]) == dims[0] for l in old)
old, new = ([l for l in t if not (l[0] == 'data' and base(l[1]) == d)] for t, d in zip((old, new), dims))
there, back = {}, {}


def same(a, b):
    if a == b and not a.startswith('b'):
        return True
    return there.setdefault(base(a), base(b)) == base(b) and back.setdefault(base(b), base(a)) == base(a) and a.split(':')[1:] == b.split(':')[1:]


assert len(old) == len(new), (len(old), len(new))
# Old and new kernel, new size, old role -> new role of the shared buffers.
STAGES = [
    ('head_screen4', 'vhead_quant', '1x1/128', lambda x: [x[2], columns, scaled, digits, scale]),
    ('h6_four', 'vhead_four', '8192x1/32', lambda x: [codes, bounds, digits, scale, x[3]]),
    ('h6_cut', 'h6_cut', '256x4/256', lambda x: [x[0], bounds, scaled, x[3], x[4]]),
    ('h6_merge', 'h6_merge', '1x4/256', lambda x: list(x)),
    ('head_exact', 'vhead_exact', '2048x1/128', lambda x: [x[1], x[2], x[3], bounds, x[5], rest, scaled, fine]),
]
added = {columns, codes, rest, bounds, fine, scaled, digits, scale}
stage, count = 0, 0
for i, (a, b) in enumerate(zip(old, new)):
    if a[0] == 'data':
        assert b[0] == 'data' and same(a[1], b[1]) and a[2] == b[2], (i, a, b)
    elif a[0] not in ('threads', 'groups'):
        assert a == b, (i, a, b)
    elif a[1] == STAGES[stage][0] and (stage or b[1] == 'vhead_quant'):
        _, kernel, size, roles = STAGES[stage]
        want = roles(a[3])
        assert b[1:3] == (kernel, size) and len(want) == len(b[3]), (i, a, b)
        for u, v in zip(want, b[3]):
            assert u == v if u in added else same(u, v), (i, a, b)
        count += stage == 4
        stage = (stage + 1) % 5
    else:
        assert not stage and a[:3] == b[:3] and len(a[3]) == len(b[3]) and all(map(same, a[3], b[3])), (i, a, b)
# A barrier must separate every pair of dependent screening steps.
names = [l[1] if l[0] in ('threads', 'groups') else l[0] for l in new]
for i, n in enumerate(names):
    if n in ('h6_cut', 'h6_merge', 'vhead_exact'):
        kind = next(x for x in reversed(names[:i]) if x in ('serial', 'concurrent'))
        assert kind == 'serial' or names[i - 1] in ('barrier', 'serial', 'concurrent'), (i, names[i - 3:i + 1])
assert count and not stage
print(f'{len(new)} trace lines, {count} verifier heads replaced, everything else identical')
