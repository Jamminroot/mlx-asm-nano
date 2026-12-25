"""off.trace on.trace: NANO_FAST43 sends the same work in other steps.

Every new step is written back as the steps it replaces: mtp_mqa_part+mqa_join
as mqa, tree_state5/tree_cache5 as their single copies, wide_* as index_top,
and the waves of an attention layer in their old pairs. Steps that newly share a
wave may share the row parameters and weights only. The rest must be equal,
line by line, with buffers renamed one to one. Prints what was replaced.
"""
from collections import Counter
import re
import sys


def commands(path):
    out, cur, data = [], [], {}
    for line in open(path):
        w = line.split()
        if w[0] == 'data':
            data[w[1]] = w[2]
        elif w[0] == 'commit':
            out.append((cur, data))
            cur, data = [], {}
        elif w[0] != 'wait':
            cur.append(w)
    assert not cur, 'work after the last commit'
    return out


def args(w):
    a = [x.split('=', 1) for x in w[3:]]
    assert [int(i) for i, _ in a] == list(range(len(a))), w
    return [x for _, x in a]


def words(data, ref):  # contents of an 8-byte buffer
    raw = bytes.fromhex(data[ref.split('+')[0] + '+0'])
    assert len(raw) == 8, ref
    return int.from_bytes(raw[:4], 'little'), int.from_bytes(raw[4:], 'little')


seen = Counter()


WIDE = ('wide_count', '16'), ('wide_cut', '1'), ('wide_gather', '16'), ('wide_rank', '1'), ('wide_write', '16')
scratch = set()


def top(steps):
    """The index_top that five wide steps stand for."""
    rows = steps[0][2].split('/')[0].split('x')[1]
    assert not any(w[1].startswith('wide') for w in steps[5:])
    for w, (name, groups) in zip(steps, WIDE):
        assert w[1] == name and w[2] == f'{groups}x{rows}/256' and w[0] == steps[0][0], w
    a, b, c, d, e = map(args, steps)
    scores, counts, p = a
    info, opened, indices = b[1], c[2], e[2]
    assert b == [counts, info, p] and c == d == [scores, info, opened, p] and e == [scores, info, indices, p], steps
    assert len({scores, counts, p, info, opened, indices}) == 6, steps
    scratch.add((counts, info, opened))
    seen['index_top, %s rows' % rows] += 1
    return [steps[0][0], 'index_top', f'1x{rows}/256', f'0={scores}', f'1={indices}', f'2={p}'], p


def old_waves(work):
    out, i = [], 0
    while i < len(work):
        if work[i][0] != 'barrier' or i + 1 == len(work) or work[i + 1][1:2] != ['wide_count'] or work[i + 1][2] not in ('16x4/256', '16x1/256'):
            if work[i][1:2] == ['wide_count']:
                out.append(top(work[i:i + 5])[0])
                i += 5
            else:
                out.append(work[i])
                i += 1
            continue
        waves, pairs = [], 5 + (work[i + 1][2] == '16x4/256')
        while len(waves) < pairs + 4:
            assert work[i] == ['barrier', '1'], work[i]
            waves.append([])
            i += 1
            while work[i][0] == 'groups':
                waves[-1].append(work[i])
                i += 1
        assert [len(w) for w in waves] == [2]*pairs + [1]*4, [[s[1] for s in w] for w in waves]
        first, p = top([w[0] for w in waves[:5]])
        for w in waves[:pairs]:
            shared = {x for x in args(w[0]) if x[0] == 'b'} & {x for x in args(w[1]) if x[0] == 'b'}
            assert shared <= {p}, ('hazard', shared, w)
        for k, main in enumerate([first] + [w[0] for w in waves[5:]]):
            out += [['barrier', '1'], main, waves[k][1]]
    return out


def old_steps(work, data):
    """Attention pairs folded, copies taken out as a multiset."""
    out, copies, i, work = [], Counter(), 0, old_waves(work)
    while i < len(work):
        w = work[i]
        i += 1
        name = w[1] if len(w) > 2 else ''
        if name == 'mtp_mqa_part':
            j = work[i]
            i += 1
            a, b = args(w), args(j)
            assert w[2] == '128x1/128' and j[:3] == [w[0], 'mqa_join', '32x1/128'], (w, j)
            assert len(a) == 5 and len(b) == 2 and a[2] == b[0] and a[2].split(':')[1] == '532480+0', (w, j)
            w = [w[0], 'mqa', '16x1/256'] + [f'{k}={x}' for k, x in enumerate([a[0], a[1], b[1], a[3], a[4]])]
            seen['attention'] += 1
        elif name in ('tree_state', 'tree_cache', 'tree_state5', 'tree_cache5'):
            a, state = args(w), name.startswith('tree_state')
            x, group = w[2].split('x1/')
            threads, many = int(x) * int(group), name.endswith('5')
            size, n = words(data, a[-1])
            if many:
                assert len(a) == 8 and 1 <= n <= 5 and threads == size * n and len(set(a[:5])) == n, w
                size *= 4 if state else 1
                assert not state or size // 4 % 32 == 0, w
            else:
                assert len(a) == 4 and threads == size and n == (0 if state else 1), w
                n = 1
            for ref in a[:n]:
                copies[state, ref, *a[-3:-1], size] += 1
            seen[name] += 1
            continue
        out.append(w)
    return out, copies


names, back = {}, {}


def rename(x):
    return re.sub(r'\bb\d+(?=:)', lambda m: names.get(m[0], '?' + m[0]), x)


def bind(a, b):  # a buffer of the new trace is met for the first time
    for x, y in zip(re.findall(r'\bb\d+(?=:)', a), re.findall(r'\bb\d+(?=:)', b)):
        assert names.setdefault(y, x) == x and back.setdefault(x, y) == y, ('buffers', a, b)


a, b = commands(sys.argv[1]), commands(sys.argv[2])
assert len(a) == len(b), ('commands', len(a), len(b))
for n, ((x, dx), (y, dy)) in enumerate(zip(a, b)):
    (x, cx), (y, cy) = old_steps(x, dx), old_steps(y, dy)
    assert len(x) == len(y), ('steps', n, len(x), len(y))
    for p, q in zip(x, y):
        bind(' '.join(p), ' '.join(q))
        assert p == [rename(s) for s in q], (n, ' '.join(p)[:200], ' '.join(q)[:200])
    for p, q in zip(sorted(cx, key=lambda c: int(c[1][1:].split(':')[0])), sorted(cy, key=lambda c: int(c[1][1:].split(':')[0]))):
        bind(' '.join(map(str, p)), ' '.join(map(str, q)))
    assert cx == Counter({tuple(rename(s) if isinstance(s, str) else s for s in c): k for c, k in cy.items()}), ('copies', n)
    assert not cx or max(cx.values()) == 1, 'copied twice'
    for ref, value in dy.items():
        old = rename(ref)
        if '?' in old or old not in dx:
            continue  # new configuration, checked above
        if old.split(':')[1].startswith('2048+'):
            continue  # NANO_YIELD group counts: each is in its step's line
        assert dx[old] == value, ('CPU data', n, old)
assert len(scratch) <= 1, scratch
assert seen['attention'] and seen['index_top, 1 rows'] and seen['index_top, 4 rows'] and seen['tree_state5'] and seen['tree_cache5'] or '--same' in sys.argv, seen
print(len(a), 'commands;', dict(seen))
