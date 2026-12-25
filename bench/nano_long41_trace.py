"""Compare fake-device traces: old.trace against NANO_LONG=1 and its A/B.

Only index_weights, index_score and index_top of prompt blocks may turn into
long_prep, long_dot and long_top, on the same buffers. Buffers are numbered by
first use, so numbers are matched one to one; a binding left over from those
three steps is ignored until something else sets the slot.
"""
import re
import sys

SWAP = {'index_weights': 'long_prep', 'index_score': 'long_dot', 'index_top': 'long_top'}


def parse(path):
    for line in open(path):
        w = line.split()
        if w[0] in ('groups', 'threads', 'second', 'third'):
            yield w[0], w[1], w[2], dict(b.split('=') for b in w[3:])
        else:
            yield w[0], None, ' '.join(w[1:]), {}


def compare(old, new, always):
    names, taken, ours = {}, {}, set()

    def same(a, b, what):
        if a[0] != 'b' or b[0] != 'b':
            assert a == b, (what, a, b)
            return
        (x, u), (y, v) = a.split(':'), b.split(':')
        assert u == v and names.setdefault(x, y) == y and taken.setdefault(y, x) == x, (what, a, b)

    a, b = parse(old), parse(new)
    left, right, count, plain, score = {}, {}, 0, 0, None
    for x in a:
        y = next(b)
        while y[0] == 'data' and y[2].split(':')[0] in ours:  # key bounds, counters
            y = next(b)
        if y[1] and y[1].startswith('long_'):
            assert SWAP[x[1]] == y[1] and x[0] == y[0], (x, y)
            rows, end = int(x[2].split('/')[0].split('x')[1]), x[2].split('x')[0]
            o, n = x[3], y[3]
            if y[1] == 'long_prep':
                assert y[2] == x[2] == f'1x{rows}/128'
                pairs = [('0', '0'), ('1', '1'), ('2', '2')]
                ours |= {n[k].split(':')[0] for k in '456'}
            elif y[1] == 'long_dot':
                assert y[2] == f'1024x{(rows + 15) // 16}/128' and rows <= 512 and int(end) > 512, (x, y)
                pairs, score = [('1', '1'), ('3', '3'), ('4', '4')], o
                assert {n[k].split(':')[0] for k in '02'} <= ours
            else:
                assert y[2] == x[2] == f'1x{rows}/256'
                pairs = [('0', '0'), ('1', '1'), ('2', '2')]
                for k, j in (('0', '3'), ('1', '4'), ('2', '5')):
                    same(score[k], n[j], y)
                ours.add(n['7'].split(':')[0])
                count += 1
            for k, j in pairs:
                same(o[k], n[j], y)
            left, right = dict(o), dict(n)
            continue
        assert x[:2] == y[:2], (x, y)
        if x[0] == 'data':
            (p, s), (q, t) = x[2].split(), y[2].split()
            same(p, q, x)
            assert s == t, (x, y)
            continue
        assert x[2] == y[2], (x, y)
        if x[1] is None:
            left, right = ({}, {}) if x[0] != 'barrier' else (left, right)
            continue
        plain += x[1] == 'index_top'
        for k in x[3].keys() | y[3].keys():
            o, n = x[3].get(k), y[3].get(k)
            if (o is None or o == left.get(k)) and (n is None or n == right.get(k)) and (k in left or k in right):
                continue
            left.pop(k, None), right.pop(k, None)
            assert o and n, (x, y, k)
            same(o, n, x)
    assert next(b, None) is None, 'extra work'
    assert count and count % 8 == 0 and (always or plain > count), (count, plain)
    print(f'{new.split("/")[-1]}: {count} block selections replaced, {plain} left (decoding, short blocks{"" if always else ", A requests"})')


compare(sys.argv[1], sys.argv[2], True)
compare(sys.argv[1], sys.argv[3], False)
