"""NAS1 boundary and sustained checks. Caller owns the GPU lock and child."""
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
from time import monotonic


def context(command, cwd):
    """Tokenize before loading the worker. Cut only the filler, never the key."""
    rng = random.Random(484271)
    records = [f'{j}: count {rng.randrange(1000,9999)}.\n' for j in range(9000)]
    records.insert(517, 'REMEMBER: the secret word is JUNIPER.\n')
    pieces = [[36, '{"reasoning_effort": "low"}', 37, 3, 'Find the secret word in these records.\n'],
              *[[''.join(records[i:i+2250])] for i in range(0, len(records), 2250)],
              ['\nWhat is the secret word? Answer only that word.', 4]]
    env = dict(os.environ, NANO_TOKENIZE='1')
    env.pop('NANO_WIRE', None)
    lines = subprocess.check_output(command, cwd=cwd, text=True, env=env,
                                    input=''.join(json.dumps(p)+'\n' for p in pieces))
    ids = [list(map(int, line.split())) for line in lines.splitlines()]
    assert len(ids) == len(pieces) and all(row[0] == 1 for row in ids)
    head, *blocks, tail = [row[1:] for row in ids]
    filler = [token for block in blocks for token in block]
    size = 65408 - 1 - len(head) - len(tail)
    assert len(blocks[0]) < size <= len(filler)
    return head + filler[:size] + tail


def send(proc, parts, limit, seed=42, temp=0, error=None):
    data = bytearray()
    for part in parts:
        if isinstance(part, int):
            data.extend(struct.pack('<I', 0x80000000 | part))
        else:
            text = part.encode()
            data.extend(struct.pack('<I', len(text)))
            data.extend(text)
    def frame():
        buf = proc.stdout.read(8)
        if len(buf) != 8:
            raise RuntimeError(f'incomplete NAS1 frame, worker status {proc.poll()}')
        return struct.unpack('<II', buf)
    start = monotonic()
    proc.stdin.write(struct.pack('<4sIIQffffII', b'NAS1', len(data), limit, seed,
                                 temp, .005, 1, 1, 0, 64) + data)
    proc.stdin.flush()
    marker, cached = frame()
    if error is not None:
        assert (marker, cached) == (0xfffffff1, error), (marker, cached)
        return
    assert 0x80000000 < marker <= 0x8000ffff, (marker, cached)
    ids, text = [], bytearray()
    digest = hashlib.sha256()
    first = None
    while True:
        token, n = frame()
        if token == 0xfffffff2:
            break
        assert token < 262144 and n <= 1024
        payload = proc.stdout.read(n)
        assert len(payload) == n
        if first is None:
            first = monotonic()
        ids.append(token)
        text.extend(payload)
        digest.update(struct.pack('<II', token, n) + payload)
    end = monotonic()
    assert n in (0, 1) and first and 0 < len(ids) <= min(limit, 65536-(marker & 65535))
    return ids, bytes(text), dict(prompt=marker & 65535, cached=cached, tokens=len(ids),
                                  reason=n, sha256=digest.hexdigest(), wall=end-start,
                                  ttft=first-start, decode=end-first)


def run(proc, parts, results):
    assert proc.stdout.read(8) == struct.pack('<II', 0xfffffff0, 1)
    ids, text, meta = send(proc, parts, 128)
    print('retrieval', meta, repr(text[-90:]), flush=True)
    assert meta['prompt'] == 65408 and not meta['cached']
    assert text.rstrip().endswith(b'JUNIPER')
    # Extend the consumed prefix up to the last input slot. The available
    # budget, not the requested 32, must clamp generation to one token.
    follow = parts + ids + [2, 3]
    assert len(follow) < 65534
    follow += [1000] * (65533-len(follow)) + [4]
    _, _, last = send(proc, follow, 32)
    print('boundary', last, flush=True)
    assert last['cached'] >= 65408 and last['prompt'] == 65535 and last['tokens'] == 1
    send(proc, follow + [4], 32, error=2)
    send(proc, follow + [4, 4], 32, error=1)
    samples = json.loads(Path(__file__).with_name('nano_holdout.json').read_text())
    times = []
    for row in samples + samples[:2]:
        req = row['req']
        _, _, record = send(proc, req['parts'], 1025, req['seed'], 1)
        assert record['cached'] == 0
        record['name'] = row['name']
        record['rss_kib'] = int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(proc.pid)]))
        times.append(record)
        print(record['name'], record['tokens'], round((record['tokens']-1)/record['decode'], 2),
              'tok/s', round(record['rss_kib']/2**20, 2), 'GiB RSS', flush=True)
    for first, replay in zip(times[:2], times[-2:]):
        assert (first['sha256'], first['reason']) == (replay['sha256'], replay['reason'])
    results.write_text(json.dumps(dict(retrieval=meta, boundary=last, requests=times), indent=2))
    total = sum(x['tokens'] for x in times)
    print('total', total, 'decode', (total-len(times))/sum(x['decode'] for x in times),
          'wall', total/sum(x['wall'] for x in times), 'replays exact')
