"""GPU A/B of NANO_VHEAD with the whole production worker.

Called by nano_vhead.sh ab with the production environment:
  ab [--modes 0,1] [--rounds 2] [--limit 193]
  dump FILE [--limit 193]   one launch of the diagnostic build, saves head inputs
Every round launches each mode once, the second round in reverse order. All
launches answer the same twelve prompts at T=1; reply bytes must be identical.
Speed: tokens after the first per second, and the paired ratio per prompt.
Holds /tmp/qwen4-gpu.lock; refuses to run with clients on :8097.
"""
import argparse
import math
import os
import statistics
import struct
import subprocess as sp
import sys
from pathlib import Path
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import nano_api

LOCK = '/tmp/qwen4-gpu.lock'
PROMPTS = [
    'Explain how a bicycle stays upright, and which common explanation is wrong.',
    'Почему хлеб черствеет быстрее в холодильнике, чем на столе? Объясни подробно.',
    'Write a Python class for a ring buffer with overwrite semantics, type hints and doctests.',
    'Напиши рассказ о смотрителе маяка, который нашёл в бутылке карту собственного острова.',
    'Prove that the sum of the first n odd numbers is n squared in two different ways.',
    'Напиши на C функцию разбора целого числа из строки с проверкой переполнения и объясни её.',
    'Compare B-trees and LSM trees for a write-heavy workload with occasional range scans.',
    'Составь план трёхдневной поездки по Карелии с детьми, учти погоду в мае.',
    'Write an SQL query that finds gaps in a sequence of invoice numbers, then explain it line by line.',
    'Сколькими способами можно разложить 12 одинаковых шаров по 4 разным ящикам? Дай полное решение.',
    'Describe the life cycle of a star of eight solar masses for a curious teenager.',
    'Implement binary search over a rotated sorted array in Go and discuss the edge cases.',
]


def text(*cmd):
    return sp.run(cmd, stdout=sp.PIPE, stderr=sp.DEVNULL, text=True).stdout


def safe():
    assert 'AC Power' in text('pmset', '-g', 'batt'), 'not on AC power'
    assert text('sysctl', '-n', 'kern.memorystatus_vm_pressure_level').strip() == '1', 'memory pressure'
    assert not text('lsof', '-nP', '-iTCP:8097', '-sTCP:ESTABLISHED').strip(), 'clients on :8097'


def frame(prompt, limit, seed):
    req = nano_api.request(dict(messages=[dict(role='user', content=prompt)], reasoning_effort='low', max_tokens=limit))
    payload = b''
    for part in req['parts']:
        raw = b'' if isinstance(part, int) else part.encode()
        payload += struct.pack('<I', part | 0x80000000 if isinstance(part, int) else len(raw)) + raw
    return struct.pack('<4sIIQffffII', b'NAS1', len(payload), limit, seed, 1., .005, 1., 1., 0, 64) + payload


def launch(exe, shards, mode, log, limit):
    with open(log, 'w') as err:
        p = sp.Popen([exe, *shards], stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, env=dict(os.environ, NANO_VHEAD=str(mode)))
        try:
            def header():
                b = p.stdout.read(8)
                assert len(b) == 8, open(log).read()[-1500:]
                return struct.unpack('<II', b)
            assert header() == (0xfffffff0, 1)
            replies, speeds = [], []
            for i, prompt in enumerate(PROMPTS):
                p.stdin.write(frame(prompt, limit, 9100 + i))
                p.stdin.flush()
                marker, _ = header()
                assert 0x80000000 < marker <= 0x8000ffff, hex(marker)
                raw, times = b'', []
                while True:
                    token, k = header()
                    if token == 0xfffffff2:
                        break
                    assert token < 262144 and k <= 1024
                    raw += struct.pack('<I', token) + p.stdout.read(k)
                    times.append(monotonic())
                assert len(times) > 1, 'reply too short to time'
                replies.append(raw)
                speeds.append((len(times) - 1, times[-1] - times[0]))
            return replies, speeds
        finally:
            p.terminate()
            try:
                p.wait(timeout=12)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()


def main():
    split = sys.argv.index('--')
    exe, out, *shards = sys.argv[1:split]
    a = argparse.ArgumentParser()
    a.add_argument('--modes', default='0,1')
    a.add_argument('--dump')
    a.add_argument('--rounds', type=int, default=2)
    a.add_argument('--limit', type=int, default=193)
    o = a.parse_args(sys.argv[split + 1:])
    if o.dump:
        os.mkdir(LOCK)
        try:
            safe()
            os.environ['NANO_VHEAD_DUMP'] = o.dump
            launch(exe, shards, 0, f'{out}/dump.log', o.limit)
        finally:
            os.rmdir(LOCK)
        n = os.path.getsize(o.dump)
        assert n and n % (4 * 12302) == 0, n
        print(f'{n // (4 * 12302)} cycles, {n / 1e6:.1f} MB in {o.dump}')
        return
    modes = [int(m) for m in o.modes.split(',')]
    results = {m: [] for m in modes}
    reference = None
    os.mkdir(LOCK)  # fails if somebody else holds the GPU
    try:
        for r in range(o.rounds):
            for m in modes[::-1] if r % 2 else modes:
                safe()
                log = f'{out}/ab-{r}-{m}.log'
                replies, speeds = launch(exe, shards, m, log, o.limit)
                note = [x.strip() for x in open(log) if x.startswith('vhead:')]
                assert (not m) == (not note) and not any('differ' in x for x in note), (m, note)
                reference = reference or replies
                assert replies == reference, 'replies differ from the first launch'
                results[m].append(speeds)
                print(f'round {r} mode {m}: {sum(n for n, _ in speeds) / sum(t for _, t in speeds):.2f} tok/s', *note, flush=True)
                sleep(3)
    finally:
        os.rmdir(LOCK)
    base = results[modes[0]]
    for m in modes[1:]:
        # Time of a prompt summed over rounds, so drift inside a round cancels.
        ratio = [math.log(sum(r[i][1] for r in base) / sum(r[i][1] for r in results[m])) for i in range(len(PROMPTS))]
        mean = statistics.mean(ratio)
        half = 2.2 * statistics.stdev(ratio) / len(ratio) ** .5  # t, 11 degrees of freedom
        print(f'mode {m} vs {modes[0]}: {100 * math.expm1(mean):+.2f}% tok/s, 95% {100 * math.expm1(mean - half):+.2f}..{100 * math.expm1(mean + half):+.2f}%, '
              f'{sum(x > 0 for x in ratio)}/{len(ratio)} prompts faster')
    print('all replies identical')


main()
