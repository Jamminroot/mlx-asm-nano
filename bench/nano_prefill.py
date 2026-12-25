"""Compare first-token latency using the same Tekken IDs on both backends.

Run separately with one resident backend at a time. First save the cases
with `save`, then use `native` or `reference` with the same cases file.
The reference endpoint must support /completion with an integer prompt.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from nano_api import request


def payload(text):
    return request(dict(messages=[dict(role='user', content=text)],
                        reasoning_effort='low', temperature=0, max_tokens=1, seed=1))


def save(args):
    cases = [dict(name=path.name, req=payload(path.read_text())) for path in args.files]
    lines = ''.join(json.dumps(case['req']['parts']) + '\n' for case in cases)
    result = subprocess.check_output(args.command, cwd=ROOT, text=True, input=lines,
                                     env=dict(os.environ, NANO_TOKENIZE='1'))
    for case, line in zip(cases, result.splitlines(), strict=True):
        case['ids'] = list(map(int, line.split()))
        if not case['ids']:
            raise ValueError('Invalid prompt: '+case['name'])
    with args.cases.open('x') as out:
        json.dump(cases, out)


def native(proc, case, decode, temperature, metal_only=False, experiment=None):
    req = dict(case['req'], limit=decode+1, temperature=temperature)
    if metal_only:
        req['metal_only'] = True
    if experiment is not None:
        req['experiment'] = experiment
    data = json.dumps(req, ensure_ascii=False).encode()+b'\n'
    start = time.perf_counter()
    proc.stdin.write(data)
    proc.stdin.flush()
    meta = json.loads(proc.stdout.readline())
    if meta.get('cached') != 0 or meta.get('prompt') != len(case['ids']):
        raise RuntimeError(meta)
    row = json.loads(proc.stdout.readline())
    first = time.perf_counter()
    ids = [row.get('id')]
    if decode:
        if 'id' not in row:
            raise RuntimeError('No first token')
        for _ in range(decode):
            row = json.loads(proc.stdout.readline())
            if 'id' not in row:
                raise RuntimeError('Early EOS; use a longer task')
            ids.append(row['id'])
    elapsed = time.perf_counter()-first if decode else first-start
    if 'done' not in row and 'done' not in json.loads(proc.stdout.readline()):
        raise RuntimeError('Expected end of generation')
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if case.setdefault('digest', digest) != digest:
        raise RuntimeError('Non-reproducible token stream: '+case['name'])
    return elapsed


def paired(proc, args):
    cases = json.loads(args.cases.read_text())
    def run(case, metal):
        return native(proc, case, args.decode, args.temperature, metal,
                      None if metal else args.experiment)
    run(cases[0], True)
    run(cases[0], False)
    base, hybrid, changes = [], [], []
    for r in range(args.runs):
        for i, case in enumerate(cases):
            order = (False, True) if (i+r)%2 else (True, False)
            times = {metal: run(case, metal) for metal in order}
            base.append(times[True])
            hybrid.append(times[False])
            changes.append(100*(base[-1]/hybrid[-1]-1))
            print(f"{case['name']} Metal {args.decode/base[-1]:.2f} hybrid "
                  f"{args.decode/hybrid[-1]:.2f} tok/s {changes[-1]:+.2f}%", flush=True)
    print(f"{len(base)} pairs: Metal {args.decode/statistics.mean(base):.2f} "
          f"hybrid {args.decode/statistics.mean(hybrid):.2f} tok/s, "
          f"median change {statistics.median(changes):+.2f}%")


def reference(url, case, decode):
    data = json.dumps(dict(prompt=case['ids'], temperature=0, n_predict=decode+1, cache_prompt=False)).encode()
    req = urllib.request.Request(url.rstrip('/')+'/completion', data, {'Content-Type':'application/json'})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        result = json.load(r)
    elapsed = time.perf_counter()-start
    timings = result['timings']
    if timings['prompt_n'] != len(case['ids']) or timings.get('cache_n', 0):
        raise RuntimeError(timings)
    if decode:
        if timings['predicted_n'] != decode+1:
            raise RuntimeError('Early EOS; use a longer task')
        return timings['predicted_ms']/1000
    return elapsed


def bench(args, run):
    cases = json.loads(args.cases.read_text())
    run(cases[0])  # page-in and pipeline warmup; exclude from the median
    times = [[] for _ in cases]
    for _ in range(args.runs):
        for case, samples in zip(cases, times):
            samples.append(run(case))
    for case, samples in zip(cases, times):
        count = args.decode or len(case['ids'])
        median = statistics.median(samples)
        print(f"{case['name']}: {count} tokens, {median:.3f} s, {count/median:.1f} tok/s",
              case.get('digest', ''))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['save','native','reference'])
    parser.add_argument('cases', type=Path)
    parser.add_argument('files', nargs='*', type=Path)
    parser.add_argument('--shards', type=Path, nargs=2)
    parser.add_argument('--worker', type=Path, default=ROOT/'build'/'mlx-asm-nano',
                        help='native worker binary (e.g. build/nano-ane-worker)')
    parser.add_argument('--paired', action='store_true', help='alternate Metal and hybrid in one experimental worker')
    parser.add_argument('--experiment', type=int,
                        help='paired mask: early=1, short head=2, Core ML context=4, GPU INT8 context=8, '
                             'MLP8=16, body8=32, fast policy=64')
    parser.add_argument('--url', default='http://127.0.0.1:18176')
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--decode', type=int, default=0, help='measure N tokens after the first')
    parser.add_argument('--temperature', type=float, default=0, help='native sampling replay; fixed seed 1')
    args = parser.parse_args()
    if args.paired and (args.mode != 'native' or not args.decode):
        parser.error('--paired requires native decode')
    if args.experiment is not None:
        if not args.paired or not os.getenv('NANO_ANE_CONTEXT'):
            parser.error('--experiment requires --paired with NANO_ANE_CONTEXT')
        mask = args.experiment
        if not 0 < mask < 128 or mask & 12 == 12 or mask & 48 == 48:
            parser.error('choose at most one context and one draft variant')
        if mask & 48 and not mask & 2:
            parser.error('INT8 draft variants require the short head')
        if mask & 32 and not os.getenv('NANO_BODY8'):
            parser.error('full INT8 draft requires NANO_BODY8')
        if mask & 16 and not (os.getenv('NANO_BODY8') or os.getenv('NANO_MLP8')):
            parser.error('MLP INT8 requires NANO_MLP8 or NANO_BODY8')
        if mask & 64 and not mask & 48:
            parser.error('fast policy requires an INT8 draft')
        for bit, name in [(2,'NANO_SHORT_HEAD'), (8,'NANO_CTX8')]:
            if args.experiment & bit and not os.getenv(name):
                parser.error(f'--experiment {args.experiment} requires {name}')
    if args.decode < 0 or args.runs < 1:
        parser.error('require --decode >= 0 and --runs >= 1')
    if not 0 <= args.temperature <= 10 or (args.temperature and args.mode != 'native'):
        parser.error('--temperature is only for native replay and must be in [0,10]')
    if args.mode != 'reference':
        if not args.shards:
            parser.error('--shards FIRST SECOND required')
        args.command = [args.worker.resolve(), *(s.resolve() for s in args.shards)]
    if args.mode == 'save':
        if not args.files:
            parser.error('provide at least one input text file')
        save(args)
    elif args.mode == 'reference':
        bench(args, lambda case: reference(args.url,case,args.decode))
    else:
        with subprocess.Popen(args.command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
            ready = json.loads(p.stdout.readline())
            if not ready.get('ready'):
                raise RuntimeError('Worker did not initialize')
            if args.paired:
                if not ready.get('hybrid'):
                    raise RuntimeError('The worker did not initialize a hybrid path')
                paired(p, args)
            else:
                bench(args, lambda case: native(p,case,args.decode,args.temperature))
