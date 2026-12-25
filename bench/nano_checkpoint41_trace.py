"""chat0.trace chat1.trace: a restored request must encode exactly the last
commands of its cold run, a continuation or cold request all of them. Buffer
numbers (order of first use) are matched one to one. Waits and the contents of
small buffers, whose unused tails are left from earlier steps, are not compared."""
import sys


def requests(path):
    out, commit = [[]], []  # first the work of the start
    for line in open(path):
        line = line.rstrip('\n')
        if line == 'request':
            out[-1].append(commit)
            out.append([])
            commit = []
        elif line == 'commit':
            out[-1].append(commit)
            commit = []
        else:
            commit.append(line)
    out[-1].append(commit)
    return out


names, taken = {}, {}
STOPPED = 11, 13  # of nano_checkpoint41_chat.py


def word(a, b):
    key = a.partition('=')[0] + '=' if '=' in a else ''
    x, y = a[len(key):], b[len(key):]
    if x[:1] == 'b' and x[1:2].isdigit() and ':' in x:
        (p, s), (q, t) = x.split(':'), y.split(':')
        return b.startswith(key) and s == t and names.setdefault(p, q) == q and taken.setdefault(q, p) == p
    return a == b


cold, warm = map(requests, sys.argv[1:3])
assert len(cold) == len(warm)
skipped = 0
for i, (a, b) in enumerate(zip(cold, warm)):
    if i in STOPPED:  # timing decides where it ends
        continue
    assert 0 < len(b) <= len(a), i
    skipped += len(a) - len(b)
    for j, (x, y) in enumerate(zip(a[len(a)-len(b):], b)):
        x, y = ([s for s in c if s != 'wait' and not s.startswith('data')] for c in (x, y))
        assert len(x) == len(y), (i, j, len(x), len(y))
        for s, t in zip(x, y):
            s, t = s.split(' '), t.split(' ')
            assert len(s) == len(t) and all(map(word, s, t)), (i, j, s, t)
print(f'traces: {len(cold)} requests, {sum(map(len, cold))} commands cold, {skipped} skipped')
