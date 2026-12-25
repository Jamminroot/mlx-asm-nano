"""Cold against restored on one worker: EXE OUT SHARD1 SHARD2 [--fake].

The same requests go to a worker with NANO_CHECKPOINT=0 (every request that
leaves the history is a cold run there) and to one with NANO_CHECKPOINT=1.
Token ids, bytes, stop reasons and the hashes of state, KV, index keys and MTP
rows at the end of every prompt must be identical. Models run one at a time.
The caller owns the GPU lock. --fake: no GPU, traces for nano_checkpoint41_trace.py.
"""
import json
import os
from pathlib import Path
import signal
import struct
import subprocess as sp
import sys
from time import sleep

import nano_soak

HEAD = [36, '{"reasoning_effort": "high"}', 37]
ROOT = Path(__file__).resolve().parent.parent


def filler():
    text = ''.join((ROOT/f).read_text() for f in ('src/metal/nano.metal', 'src/aarch64/nano_mtp_rows.S', 'src/metal/nano.m'))
    at = 0
    while True:
        n = yield text[at:at+4096]
        at += 4096
        assert n is None and at < len(text)


def cancel(proc, parts, tokens):
    """Stop after the header (tokens=0: inside the prefill) or some output."""
    data = b''.join(struct.pack('<I', 0x80000000 | p) if isinstance(p, int) else
                    struct.pack('<I', len(p.encode())) + p.encode() for p in parts)
    proc.stdin.write(struct.pack('<4sIIQffffII', b'NAS1', len(data), 600, 1, 0, .005, 1, 1, 0, 64) + data)
    proc.stdin.flush()
    assert struct.unpack('<II', proc.stdout.read(8))[0] > 0x80000000
    sent = False
    while True:
        if not sent and tokens <= 0:
            sleep(.6)
            os.kill(proc.pid, signal.SIGUSR1)
            sent = True
        token, n = struct.unpack('<II', proc.stdout.read(8))
        if token == 0xfffffff2:
            return
        proc.stdout.read(n)
        tokens -= 1


def session(proc):
    """Yields (name, comparable result, meta). Later prompts use the replies."""
    more = filler()
    chunk = lambda n: ''.join(next(more) for _ in range(n))
    system = HEAD + [17, 'You are a coding agent. Reference material:\n' + chunk(2), 18]
    turns = []                                 # [user text, reply ids with reasoning]

    def prompt(strip, last):
        out = list(system)
        for text, reply in turns:
            if strip and 35 in reply:
                reply = reply[reply.index(35)+1:]
            elif strip:
                reply = reply[-40:]
            out += [3, text, 4] + reply + ([] if reply and reply[-1] == 2 else [2])
        return out + [3, last, 4]

    def ask(name, parts, limit=160, temp=0, seed=1):
        ids, text, meta = nano_soak.send(proc, parts, limit, seed, temp)
        return ids, (name, (ids, text.hex(), meta['reason'], meta['prompt']), meta)

    q = 'Which function above is the longest? Answer in one sentence.'
    ids, r = ask('first', prompt(True, q)); yield r
    turns.append([q, ids])
    q = 'Tool output:\n' + chunk(1) + '\nWhat changed? Be brief.'
    ids, r = ask('reasoning dropped', prompt(True, q)); yield r
    keep = q, ids
    _, r = ask('same prompt, sampled', prompt(True, q), temp=1, seed=7); yield r
    _, r = ask('edit inside the last message', prompt(True, q[:-60] + ' Why? Be brief.')); yield r
    turns.append(list(keep))
    q = 'And in Russian, one sentence?'
    ids, r = ask('back to the branch', prompt(True, q)); yield r
    turns.append([q, ids])
    q = 'Continue.'
    whole = prompt(True, turns[-1][0])
    turns_reply = turns[-1][1]
    ids, r = ask('plain continuation', whole + turns_reply + ([] if turns_reply[-1] == 2 else [2]) + [3, q, 4]); yield r
    turns.append([q, ids])
    q = 'Shorter.'
    ids, r = ask('dropped after a continuation', prompt(True, q), limit=1100); yield r
    turns.append([q, ids])
    ids, r = ask('row ring wrapped', prompt(True, 'Again.'), limit=60); yield r
    q = 'Next file:\n' + chunk(4) + '\nOne line summary.'
    ids, r = ask('past 8192', prompt(True, q), limit=600); yield r
    turns.append([q, ids])
    q = 'More:\n' + chunk(2) + '\nOne line summary.'
    ids, r = ask('dropped past 8192', prompt(True, q), limit=600); yield r
    cancel(proc, prompt(True, q + chunk(3)), 0)
    ids, r = ask('after a stopped prefill', prompt(True, q + ' In English.'), limit=600); yield r
    cancel(proc, prompt(True, 'Write a long story.'), 5)
    ids, r = ask('after a stopped reply', prompt(True, 'Write one word.'), limit=600); yield r
    _, r = ask('long, small budget', prompt(True, 'Write two words.'), limit=40); yield r
    turns.pop()
    ids, r = ask('back below 8192', prompt(True, 'Summary, one line.')); yield r
    turns.clear()
    ids, r = ask('new chat, same system', prompt(True, 'Hello. What is 17*23?')); yield r


def run(exe, shards, out, mode, env):
    env = dict(os.environ, NANO_WIRE='1', NANO_CHECKPOINT=mode, NANO_CHECKPOINT_HASH='1', **env)
    log = out/f'chat{mode}.log'
    with log.open('w') as err:
        proc = sp.Popen([exe, *shards], stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, env=env)
        try:
            assert proc.stdout.read(8) == struct.pack('<II', 0xfffffff0, 1)
            rows = list(session(proc))
            proc.stdin.close()
            assert proc.wait(timeout=60) == 0, log
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return rows, log.read_text().splitlines()


def main():
    fake = '--fake' in sys.argv
    exe, out, *shards = [a for a in sys.argv[1:] if a != '--fake']
    out = Path(out)
    result = {}
    for mode in '01':
        env = {'TRACE': str(out/f'chat{mode}.trace')} if fake else {}
        result[mode] = run(exe, shards, out, mode, env)
    (cold, coldlog), (warm, warmlog) = result['0'], result['1']
    hashes = [[s for s in log if s.startswith('checkpoint hash')] for log in (coldlog, warmlog)]
    bad = 0
    print(f'{"":30}{"prompt":>7}{"cached":>7}{"TTFT cold":>11}{"restored":>10}')
    for (name, a, x), (_, b, y) in zip(cold, warm, strict=True):
        bad += a != b
        print(f'{name:30}{x["prompt"]:7}{y["cached"]:7}{x["ttft"]:11.3f}{y["ttft"]:10.3f}  {"same" if a == b else "DIFFERS"}')
    # A stopped prefill has no hash, a stopped reply has one.
    # The prompt of every compared request must be there.
    assert [int(h.split()[3]) for h in hashes[0] if h] and len(hashes[0]) >= len(cold), 'hash lines'
    if hashes[0] != hashes[1]:
        bad += 1
        for a, b in zip(*hashes):
            if a != b:
                print('cold    ', a, '\nrestored', b)
    lines = [s for s in warmlog if s.startswith('checkpoint: prompt')]
    restored = sum(' restored common' in s for s in lines)
    print(lines[-1])
    (out/'chat.json').write_text(json.dumps([dict(name=n, cold=x, restored=y, same=a == b)
                                             for (n, a, x), (_, b, y) in zip(cold, warm)], indent=2))
    assert restored >= 14, f'only {restored} restored'
    print('hashes', len(hashes[0]), 'requests', len(cold), 'restored', restored, 'different', bad)
    sys.exit(bad != 0)


if __name__ == '__main__':
    main()
