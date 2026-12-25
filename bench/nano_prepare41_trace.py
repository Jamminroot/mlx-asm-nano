"""off.trace on.trace: with NANO_PREPARE the GPU gets the same work.

A tree cycle may arrive as two commands, proposal then the rest. Joined they
must equal the command of the base, dispatch by dispatch, barriers and
encoder kinds included. Only index_score may cover up to one more group per
four possible rows: never less, at most one group more.
Prints: commands, cycles split, groups added.
"""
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
        elif w[0] == 'wait':
            pass
        else:
            cur.append(line.rstrip('\n'))
    assert not cur, 'work after the last commit'
    return out


extra = 0


def same(a, b):
    global extra
    if a == b:
        return True
    if len(a) != len(b):
        return False
    more = 0
    for x, y in zip(a, b):
        if x != y:
            p = [re.fullmatch(r'(groups index_score )(\d+)(x.*)', s) for s in (x, y)]
            if not all(p) or p[0][1] != p[1][1] or p[0][3] != p[1][3]:
                return False
            d = int(p[1][2]) - int(p[0][2])
            assert 0 <= d <= 1, ('index_score covers', y[:60], 'needed', x[:60])
            more += d
    extra += more
    return True


a, b = commands(sys.argv[1]), commands(sys.argv[2])
i = split = 0
for n, (work, data) in enumerate(a):
    assert i < len(b), 'commands missing'
    got, seen = b[i]
    i += 1
    if not same(work, got):
        assert i < len(b), ('command differs', n)
        rest, later = b[i]
        i += 1
        assert any(' tree_accept ' in s for s in rest) and not any(' tree_accept ' in s for s in got), ('command differs', n)
        assert same(work, got + rest), ('split command differs', n)
        for k in seen.keys() & later.keys():
            assert seen[k] == later[k], ('CPU data changed between the halves', n, k)
        seen = {**seen, **later}
        split += 1
    assert data == seen, ('CPU data differs', n, [k for k in data if data[k] != seen.get(k)])
assert i == len(b), 'more commands than the base'
assert split or '--same' in sys.argv, 'nothing was split'
print(f'{len(a)} commands, {split} cycles split, {extra} index groups added')
