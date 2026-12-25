"""GPU A/B of NANO_AUTOLOAD: start the worker, one reply, a second reply, stop.

Called by nano_autoload.sh ab with the production environment:
  ab [--order ABBABAAB] [--states cold,first,second,resident] [--limit 200]
A = off, B = NANO_AUTOLOAD=1. States: both shards evicted, only the first or the
second one resident, both resident. Reports time to ready and to the first token
from process start, decode speed of the second reply, and requires identical
reply bytes. Holds /tmp/qwen4-gpu.lock; refuses to run with clients on :8097.
"""
import argparse
import hashlib
import os
import re
import statistics
import struct
import subprocess as sp
import sys
from time import monotonic, sleep

LOCK = '/tmp/qwen4-gpu.lock'
WARM = dict(cold=(0, 0), first=(1, 0), second=(0, 1), resident=(1, 1))


def text(*cmd):
    return sp.run(cmd, stdout=sp.PIPE, stderr=sp.DEVNULL, text=True).stdout


def safe():
    for name in ('nano-server', 'mlx-asm', 'mlx-asm-nano', 'llama-server'):
        assert sp.run(['pgrep', '-x', name], stdout=sp.DEVNULL).returncode == 1, f'stop {name} before benchmarking'
    assert 'No thermal warning' in text('pmset', '-g', 'therm'), 'thermal warning'
    assert 'AC Power' in text('pmset', '-g', 'batt'), 'not on AC power'
    assert text('sysctl', '-n', 'kern.memorystatus_vm_pressure_level').strip() == '1', 'memory pressure'
    assert not text('lsof', '-nP', '-iTCP:8097', '-sTCP:ESTABLISHED').strip(), 'clients on :8097'


def swap():
    return float(re.search(r'used = ([\d.]+)M', text('sysctl', '-n', 'vm.swapusage'))[1])


def prepare(evict, shards, state):
    for shard, warm in zip(shards, WARM[state], strict=True):
        sp.run(['cat', shard] if warm else [evict, shard], check=True, stdout=sp.DEVNULL)
    seen = [float(x) for x in re.findall(r'-> ([\d.]+)%', text(evict, '-', *shards))]
    assert all(x > 98 if warm else x < 2 for x, warm in zip(seen, WARM[state], strict=True)), (state, seen)


def request(ids, limit):
    payload = b''.join(struct.pack('<I', i | 0x80000000) for i in ids)
    return struct.pack('<4sIIQffffII', b'NAS1', len(payload), limit, 42, 0., .005, 1., 1., 0, 64) + payload


def once(exe, shards, on, log, limit):
    env = dict(os.environ, NANO_AUTOLOAD=str(on))
    start = monotonic()
    with open(log, 'w') as err:
        p = sp.Popen([exe, *shards], stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, env=env)
        try:
            def header():
                b = p.stdout.read(8)
                assert len(b) == 8, open(log).read()[-1500:]
                return struct.unpack('<II', b)

            def reply(ids, n):
                p.stdin.write(request(ids, n))
                p.stdin.flush()
                marker, _ = header()
                assert 0x80000000 < marker <= 0x8000ffff, hex(marker)
                raw, times = b'', []
                while True:
                    token, k = header()
                    if token == 0xfffffff2:
                        return raw, times
                    assert token < 262144 and k <= 1024
                    raw += struct.pack('<I', token) + p.stdout.read(k)
                    times.append(monotonic())

            assert header() == (0xfffffff0, 1)
            ready = monotonic() - start
            one, t1 = reply(range(4000, 4300), 16)
            two, t2 = reply(range(20000, 20610), limit)
            speed = (len(t2) - 1) / (t2[-1] - t2[0]) if len(t2) > 1 else float('nan')
            return ready, t1[0] - start, speed, hashlib.sha256(one + two).hexdigest()
        finally:
            p.terminate()
            try:
                p.wait(timeout=12)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()


def main():
    split = sys.argv.index('--')
    exe, evict, out, *shards = sys.argv[1:split]
    a = argparse.ArgumentParser()
    a.add_argument('--order', default='ABBABAAB')
    a.add_argument('--states', default='cold,first,second,resident')
    a.add_argument('--limit', type=int, default=200)
    o = a.parse_args(sys.argv[split + 1:])
    states = o.states.split(',')
    assert set(states) <= set(WARM) and set(o.order) == set('AB'), 'bad --states or --order'
    os.mkdir(LOCK)  # fails if somebody else holds the GPU
    try:
        reference = None
        for state in states:
            rows = {'A': [], 'B': []}
            for i, side in enumerate(o.order):
                safe()
                prepare(evict, shards, state)
                log = f'{out}/ab-{state}-{i}{side}.log'
                before = swap()
                r = once(exe, shards, int(side == 'B'), log, o.limit)
                rows[side].append(r)
                note = [x.strip() for x in open(log) if x.startswith('autoload:')]
                print(f'{state} {side}: ready {r[0]:.2f} s, first token {r[1]:.2f} s, {r[2]:.1f} tok/s, '
                      f'swap {swap() - before:+.0f} MB, {r[3][:12]}', *note, flush=True)
                reference = reference or r[3]
                assert r[3] == reference, 'replies differ'
                assert side == 'B' or not note, 'autoload ran in A'
                sleep(3)
            for k, name in enumerate(('ready s', 'first token s', 'tok/s')):
                x, y = ([r[k] for r in rows[s]] for s in 'AB')
                print(f'{state} {name}: A median {statistics.median(x):.2f} [{min(x):.2f}..{max(x):.2f}], '
                      f'B {statistics.median(y):.2f} [{min(y):.2f}..{max(y):.2f}]')
    finally:
        os.rmdir(LOCK)


main()
