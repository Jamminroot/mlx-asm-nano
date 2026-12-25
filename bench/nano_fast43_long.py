"""NANO_FAST43 on long prompts: EXE OUT SHARD1 SHARD2 [--limit 769] [--chars N,N].

Two prompts, code and prose of this repository, at each length, two
passes per side in ABBA BAAB order after a warm request. Replies must be
identical on both sides. NANO_FAST43 and NANO_FAST43_OFF choose the sides.
Above 8191 rows a budget under 512 tokens turns the draft off.
Takes the GPU lock.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import statistics as st
import subprocess as sp

import nano_soak
import nano_yield957_ab as ab

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('exe')
parser.add_argument('out', type=Path)
parser.add_argument('shards', nargs=2)
parser.add_argument('--limit', type=int, default=769)
parser.add_argument('--chars', default='26000,62000,98000')
args = parser.parse_args()
root = Path(__file__).resolve().parent.parent
code, prose = ((root / f).read_text().replace('\r', '') for f in ('src/metal/nano.m', 'docs/nano.md'))
prompts = []
for chars in map(int, args.chars.split(',')):
    for name, text, ask in (('code', code, 'Explain step by step what this code does.'),
                            ('prose', prose, 'Summarize these notes in detail.')):
        prompts.append((f'{name}-{chars}', [36, '{"reasoning_effort": "low"}', 37, 3, f'{ask}\n\n{text[:chars]}\n\n{ask}', 4]))
schedule = [(prompts[0], 1)]
for i in range(0, len(prompts), 2):
    schedule += zip(prompts[i:i+2]*4, (0, 1, 1, 0, 1, 0, 0, 1))
log = args.out / 'fast43-long.log'
env = dict(os.environ, NANO_FAST43=os.environ.get('NANO_FAST43', '7'), NANO_FAST43_AB='1')
replies, samples = {}, []
ab.LOCK.mkdir()
try:
    ab.safe()
    with log.open('w') as err:
        proc = sp.Popen([args.exe, *args.shards], stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, env=env)
        try:
            assert proc.stdout.read(8) == nano_soak.struct.pack('<II', 0xfffffff0, 1)
            for (name, parts), on in schedule:
                ab.safe(proc.pid)
                ids, _, meta = nano_soak.send(proc, parts, args.limit, 5, 1)
                assert replies.setdefault(name, (ids, meta['sha256'], meta['prompt'])) == (ids, meta['sha256'], meta['prompt']), name
                samples.append(dict(meta, name=name, n=len(ids), mode=on))
            proc.stdin.close()
            assert proc.wait(timeout=30) == 0, log
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
finally:
    ab.LOCK.rmdir()
modes = [tuple(map(int, m)) for m in re.findall(r'^fast43 mode (\d) rows (\d+)$', log.read_text(), re.M)]
high, low = int(env['NANO_FAST43']), int(env.get('NANO_FAST43_OFF', '0'))
assert modes == [(high if s['mode'] else low, s['prompt']) for s in samples], modes
(args.out / 'fast43-long.json').write_text(json.dumps(samples, indent=1))
print(f'{len(samples)} requests, replies identical, mask {low} against {high}')
times = defaultdict(lambda: ([], []))
for s in samples[1:]:
    times[s['name'], s['prompt'], s['n']][s['mode']].append(s['decode'])
for (name, rows, n), (a, b) in times.items():
    print(f'{name:12s} {rows:6d} rows {n:4d} tokens  {(n-1)/st.mean(a):6.2f} -> {(n-1)/st.mean(b):6.2f} tok/s  {st.mean(a)/st.mean(b)-1:+.2%}'
          f'   off {" ".join(f"{x:.3f}" for x in a)}  on {" ".join(f"{x:.3f}" for x in b)}')
