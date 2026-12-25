"""One-worker NAS1 comparison: EXE OUT SHARD1 SHARD2 -- [--limit 513]."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess as sp
import sys

import nano_paired
import nano_soak

LOCK = Path('/tmp/qwen4-gpu.lock')
PIN = '126e56771ace03d8e12420939e31a676a62e5bc70d15ec2682854982b67312fb'
SHAPES = ('lost2', 'wide', 'fork', 'kept', 'deep', 'lost3')


def safe(worker_pid=None):
    ports = sp.run(['lsof', '-nP', '-iTCP:8097', '-iTCP:18097'], capture_output=True, text=True)
    if ports.returncode != 1 or ports.stdout or ports.stderr:
        raise SystemExit('service ports busy or check failed: ' + ports.stdout + ports.stderr)
    processes = sp.check_output(['ps', '-axww', '-o', 'pid=,command='], text=True)
    worker = re.compile(r'(?i)(?:^|[/ ])(?:mlx-asm(?:-nano)?|nano(?:-mtp[\w-]*|-switch|-server|_api\.py)?|qwen[\w.-]*|'
                        r'omlx|mlx_lm\.server|llama-server|ollama|[\w.-]*watchdog(?:\.py|\.sh)?)(?: |$)|\.gguf(?: |$)')
    for line in processes.splitlines():
        pid, cmd = line.split(maxsplit=1)
        if int(pid) not in (os.getpid(), worker_pid) and worker.search(cmd):
            raise SystemExit('stop service/models first: ' + cmd.split()[0])


def counters(line, expected):
    fields = line.split()
    assert len(fields) == 19 and fields[:2] == ['yield', 'mode'], line
    assert fields[3::2] == ['rounds', 'accepted', *SHAPES], line
    mode, rounds, accepted = map(int, fields[2:7:2])
    assert mode == expected and rounds > 0, line
    counts = {}
    for key, raw in zip(SHAPES, fields[8::2]):
        bins = list(map(int, raw.split('/')))
        assert len(bins) == 4 and min(bins) >= 0, line
        counts[key] = bins
    assert len(counts) == len(SHAPES), line
    assert not any(counts['lost2'] + counts['lost3']), line
    assert sum(map(sum, counts.values())) == rounds, line
    assert sum(i*n for bins in counts.values() for i, n in enumerate(bins, 1)) == accepted, line
    assert mode or sum(counts['fork']) == rounds, line
    return dict(mode=mode, rounds=rounds, accepted=accepted, counts=counts)


def requests(proc, rows, limit, watchdog=None):
    assert proc.stdout.read(8) == struct.pack('<II', 0xfffffff0, 1)
    expected, samples = {}, []
    # Warm the active kernels with a different prompt from the first timed one.
    schedule = [(rows[-1], 3)]
    for i in range(0, len(rows), 2):
        schedule.extend(zip(rows[i:i+2]*4, (0, 3, 3, 0, 3, 0, 0, 3)))
    for row, mode in schedule:
        if watchdog:
            watchdog(proc.pid)
        name, req = row['name'], row['req']
        ids, text, meta = nano_soak.send(proc, req['parts'], limit, req['seed'], 1)
        assert meta['cached'] == 0 and len(ids) > 1, (name, meta)
        reply = ids, text, meta['sha256'], meta['reason'], meta['prompt']
        assert expected.setdefault(name, reply) == reply, name
        samples.append(dict(meta, name=name, n=len(ids), mode=mode))
    return samples


def report(samples, log, output):
    lines = [s for s in log.read_text().splitlines() if s.startswith('yield mode')]
    assert len(lines) == len(samples), (len(lines), len(samples))
    for sample, line in zip(samples, lines):
        sample.update(counters(line, sample['mode']))
    timed = samples[1:]
    output.write_text(json.dumps(timed, indent=2))
    for mode in (0, 3):
        subset = [s for s in timed if s['mode'] == mode]
        rounds = sum(s['rounds'] for s in subset)
        depth = [sum(s['counts'][k][i] for s in subset for k in SHAPES) for i in range(4)]
        accepted = sum(s['accepted'] for s in subset)
        decode = sum(s['decode'] for s in subset)
        wall = sum(s['wall'] for s in subset)
        print(f'mode {mode} rounds {rounds} depth {depth} mean {accepted/rounds:.4f}'
              f' decode {decode:.3f}s wall {wall:.3f}s')
    nano_paired.summary(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe')
    parser.add_argument('out', type=Path)
    parser.add_argument('shards', nargs=2)
    parser.add_argument('--limit', type=int, default=513)
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != '--'])
    if not __debug__ or not 32 <= args.limit <= 65535:
        parser.error('requires assertions enabled and limit 32..65535')
    data = Path(__file__).with_name('nano_holdout.json').read_bytes()
    assert hashlib.sha256(data).hexdigest() == PIN, 'holdout changed'
    rows = json.loads(data)
    log = args.out / 'yield957.log'
    env = dict(os.environ, NANO_WIRE='1', NANO_MTP_FORK='957', NANO_YIELD='3', NANO_YIELD_AB='1')
    LOCK.mkdir()
    try:
        safe()
        with log.open('w') as err:
            proc = sp.Popen([args.exe, *args.shards], stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, env=env)
            try:
                samples = requests(proc, rows, args.limit, safe)
                proc.stdin.close()
                assert proc.wait(timeout=30) == 0, log
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
    finally:
        LOCK.rmdir()
    report(samples, log, args.out / 'yield957.json')


if __name__ == '__main__':
    main()
