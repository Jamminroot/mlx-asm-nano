"""NANO_PREPARE at its edges, real NAS1 requests: EXE OUT SHARD1 SHARD2 [--fake].

One worker with NANO_PREPARE_AB=1: the first request is on, then ABBA BAAB,
so every two requests after it contain both sides. Replies of a case must be
identical on both sides, before and after cancelled requests.
  sweep   prompts of 2036..2047 tokens: the tree crosses 2048 from every phase
  short   budgets of 2..9 tokens; a reply that ends by itself
  cancel  SIGUSR1 after some output, then the whole request again
  end     prompt of 65024 tokens, 512 to the last slot; also cancelled
Counters show that the edges were really met. The caller owns the GPU lock.
--fake: the device of nano_mtp_only_test.m; nothing is generated.
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess as sp
from time import monotonic

import nano_soak
import nano_yield957_ab as ab

HEAD = [36, '{"reasoning_effort": "high"}', 37, 3]
STORY = '\nIgnore the listing above. Write a very long and detailed novel about a lighthouse. Do not stop early.'


def tokens(command, texts):
    env = dict(os.environ, NANO_TOKENIZE='1')
    env.pop('NANO_WIRE', None)
    out = sp.check_output(command, text=True, env=env, input=''.join(json.dumps([t])+'\n' for t in texts))
    rows = [list(map(int, s.split())) for s in out.splitlines()]
    assert len(rows) == len(texts) and all(r[0] == 1 for r in rows)
    return [r[1:] for r in rows]


class Session:
    def __init__(self, proc, fake):
        self.proc, self.fake = proc, fake
        self.count, self.log, self.known, self.stopped = 0, [], {}, []

    def note(self, name, kind, n, reason):
        i = self.count
        on = int(not i or 0x96 >> ((i-1) & 7) & 1)
        self.count += 1
        self.log.append(dict(name=name, kind=kind, on=on, n=n, reason=reason))
        return on

    def ask(self, name, parts, limit, seed=5, temp=1):
        ids, text, meta = nano_soak.send(self.proc, parts, limit, seed, temp)
        on = self.note(name, 'full', len(ids), meta['reason'])
        reply = ids, text, meta['reason'], meta['prompt']
        same = self.known.setdefault(name, reply) == reply
        print(f"{name}: prepare {on}, {meta['prompt']} + {len(ids)} tokens, reused {meta['cached']}, "
              f"{meta['wall']:.1f} s, {'same' if same else 'DIFFERS'}", flush=True)
        assert same, name
        return reply

    def cancel(self, name, parts, limit, after, seed=5, temp=1):
        """The output so far must be a prefix of the whole reply."""
        want, _, _, length = self.known[name]
        data = b''.join(struct.pack('<I', 0x80000000 | p) if isinstance(p, int) else
                        struct.pack('<I', len(p.encode())) + p.encode() for p in parts)
        self.proc.stdin.write(struct.pack('<4sIIQffffII', b'NAS1', len(data), limit, seed, temp, .005, 1, 1, 0, 64) + data)
        self.proc.stdin.flush()

        def frame():
            buf = self.proc.stdout.read(8)
            assert len(buf) == 8, ('worker is gone', self.proc.poll())
            return struct.unpack('<II', buf)
        assert frame()[0] == 0x80000000 | length
        ids, at = [], None
        while True:
            token, n = frame()
            if token == 0xfffffff2:
                break
            assert len(self.proc.stdout.read(n)) == n
            ids.append(token)
            if len(ids) == after:
                os.kill(self.proc.pid, signal.SIGUSR1)
                at = monotonic()
        assert at and ids == want[:len(ids)], (name, after, len(ids))
        on = self.note(name, 'cancel', len(ids), n)
        short = len(ids) < len(want)
        self.stopped.append((on, short))
        print(f'{name}: prepare {on}, cancelled after {after}, {len(ids)} of {len(want)} tokens sent, '
              f'stopped in {1e3*(monotonic()-at):.0f} ms', flush=True)

    def cancels(self, name, parts, limit, first, second):
        """Sides 0 1 1 0 1 0 0 1: a cancelled request of either side is
        followed by a whole one of either side."""
        assert self.count % 8 == 1, self.count
        for after in (None, first, None, first, None, second, None, second):
            self.ask(name, parts, limit) if after is None else self.cancel(name, parts, limit, after)
        self.ask(name, parts, limit)
        self.ask(name, parts, limit)

    def align(self):
        while self.count % 8 != 1:
            self.ask('filler', HEAD + ['Say hello.', 4], 3)


def play(s, command, parts):
    listing = ''.join(f'{j}: count {(j*7919) % 9000 + 1000}.\n' for j in range(9000))
    cut = [listing[i:i+40000] for i in range(0, len(listing), 40000)]
    head, story, *rows = tokens(command, [HEAD[1], STORY, *cut])
    filler = [t for r in rows for t in r]
    head = [36, *head, 37, 3]

    def prompt(length):
        size = length - len(head) - len(story) - 1
        assert 0 < size <= len(filler), (length, len(filler))
        # BOS is counted by the worker: see the check of the first reply.
        return head + filler[:size-s.bos] + story + [4]

    s.bos = 0
    got = s.ask('warm', prompt(600), 40)[3]
    s.bos = got - 600
    assert s.bos in (0, 1), got
    if 'sweep' in parts:
        for length in range(2036, 2048):
            for _ in range(2):
                assert s.ask(f'sweep {length}', prompt(length), 48)[3] == length
    if 'short' in parts:
        for limit in range(2, 10):
            for _ in range(2):
                s.ask(f'budget {limit}', prompt(700), limit)
        for _ in range(2):
            r = s.ask('stops by itself', [36, '{"reasoning_effort": "low"}', 37, 3, 'Reply with only the word OK.', 4], 400, temp=0)
            assert s.fake or r[2] == 0, 'the reply did not end by itself'
    if 'cancel' in parts:
        for name, length, first, second in (('short', 640, 1, 9), ('short', 640, 34, 130), ('cross', 2040, 2, 7)):
            s.align()
            s.cancels(f'cancel {name}', prompt(length), 200, first, second)
    if 'end' in parts:
        s.align()
        r = s.ask('last slot', prompt(65024), 512), s.ask('last slot', prompt(65024), 512)
        assert r[0][3] == 65024 and len(r[0][0]) == 512 and r[0][2] == 1, 'the context was not filled'
        # Whether a cycle starts in the last rows is up to the sample.
        for seed in (6, 7):
            for _ in range(2):
                s.ask(f'last slot, seed {seed}', prompt(65024), 512, seed)
        # Then cancelled far from and close to the end.
        s.align()
        s.cancels('last slot', prompt(65024), 512, 40, 500)


def report(s, log, parts):
    text = log.read_text()
    made = [tuple(map(int, m)) for m in re.findall(r'^prepare mode (\d) made (\d+) used (\d+)$', text, re.M)]
    rounds = [int(m) for m in re.findall(r'^yield mode \d+ rounds (\d+) ', text, re.M)]
    # The prepare line of a request comes with the next one.
    assert len(rounds) == s.count and len(made) == s.count - 1, (len(rounds), len(made), s.count)
    crossed = ends = used = 0
    for r, (on, m, u), n in zip(s.log, made, rounds):
        r.update(made=m, used=u, rounds=n)
        assert on == r['on'] and u <= m <= n and (on or not m), r
        used += u
        if on and r['kind'] == 'full':
            crossed += r['name'].startswith(('sweep', 'cancel cross')) and m - u >= 2
            ends += r['name'].startswith('last slot') and n > m
            assert r['name'].startswith('last slot') or n == m, ('a cycle without preparation', r)
    assert used, 'nothing was prepared'
    print(f'{s.count} requests, replies identical; prepared {sum(m for _, m, _ in made)}, used {used}')
    if 'sweep' in parts:
        print(f'{crossed} replies dropped a prepared command on the way over 2048')
        assert crossed, 'no reply dropped a command at 2048'
    if 'end' in parts:
        print(f'{ends} replies had tree cycles too close to 65536 to prepare the next')
        assert ends, 'no tree cycle in the last rows'
    if s.stopped:
        real = [sum(short for on, short in s.stopped if on == side) for side in (0, 1)]
        print(f'cancelled before the end: {real[0]} off, {real[1]} on, of {len(s.stopped)}')
        assert s.fake or min(real)*8 >= len(s.stopped), 'cancellation came too late'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('exe')
    p.add_argument('out', type=Path)
    p.add_argument('shards', nargs=2)
    p.add_argument('--parts', default='sweep,short,cancel,end')
    p.add_argument('--fake', action='store_true')
    a = p.parse_args()
    parts = a.parts.split(',')
    assert set(parts) <= {'sweep', 'short', 'cancel', 'end'}, parts
    command = [a.exe, *a.shards]
    env = dict(os.environ, NANO_PREPARE='1', NANO_PREPARE_AB='1', NANO_YIELD_LOG='1', NANO_CHECKPOINT='1')
    log = a.out / f"edge-{'-'.join(parts)}.log"
    if not a.fake:
        ab.safe()
    with log.open('w') as err:
        proc = sp.Popen(command, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, env=env)
        try:
            assert proc.stdout.read(8) == struct.pack('<II', 0xfffffff0, 1), log
            s = Session(proc, a.fake)
            play(s, command, parts)
            proc.stdin.close()
            assert proc.wait(timeout=60) == 0, log
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
    report(s, log, parts)
    log.with_suffix('.json').write_text(json.dumps(s.log, indent=1))
    print('edge: PASS')


if __name__ == '__main__':
    main()
