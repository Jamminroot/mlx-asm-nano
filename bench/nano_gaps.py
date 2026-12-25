"""Analyze Metal command-buffer intervals, excluding prefill and inter-request gaps."""
import collections
import math
import statistics as st
import sys


def summarize(path):
    groups = collections.defaultdict(list)
    requests = collections.defaultdict(list)
    for line in open(path):
        if line.startswith('gap '):
            _, req, kind, ahead, *times = line.split()
            requests[int(req)].append((kind, int(ahead), *[float(v)*1e6 for v in times]))
    for req, rows in requests.items():
        prompt = max(i for i, r in enumerate(rows) if r[0] == 'prompt')
        first = prompt+1
        if first < len(rows) and rows[first][0] == 'ctx':
            first += 1
        for i in range(first, len(rows)):
            prev, _, _, _, _, last, ready = rows[i-1]
            kind, ahead, begin, submit, start, end, _ = rows[i]
            assert last > 0 and end >= start > 0 and submit >= begin
            # Some drivers can report overlapping intervals. Do not count
            # overlap as negative idle or attribute it to host code.
            gap = max(0, start-last)
            overlap = max(0, min(last, submit)-begin)
            exposed = max(0, submit-max(begin, last))
            host = max(0, begin-ready) if ready else 0
            wait = ready-last if ready else 0
            launch = start-max(submit, last)
            sample = gap, end-start, wait, host, exposed, launch, overlap
            groups['all'].append(sample)
            if req>1:
                groups['warm'].append(sample)
                groups[f'{prev}>{kind}'+('*' if ahead else '')].append(sample)
            groups[f'req{req}'].append(sample)
    print(path, 'units us, * = prepared ahead; transitions exclude first request')
    print('transition             n   gap%   gap50   gap95    gpu50    wake    host  encode  submit  hidden')
    for label, rows in sorted(groups.items()):
        gap, gpu, *rest = zip(*rows)
        fraction = 100*sum(gap)/(sum(gap)+sum(gpu))
        p95 = sorted(gap)[math.ceil(.95*len(rows))-1]
        print(f'{label:20} {len(rows):4} {fraction:6.2f} {st.median(gap):7.1f} {p95:7.1f} '
              f'{st.median(gpu):8.1f}', *(f'{st.median(a):7.1f}' for a in rest))
    assert groups


for path in sys.argv[1:]:
    summarize(path)
