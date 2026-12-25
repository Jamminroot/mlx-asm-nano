"""Compare two Nano workers in tokenizer-only mode (no inference)."""
import argparse
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import time


def corpus():
    yield []
    yield [36, '{"reasoning_effort":"low"}', 37, 3, '[ARGS][TOOL_CALLS][/INST]', 4]
    yield ['a\0b', '', 999, '🌋\u200d🌫️\r\n\t', '𐐀́AbCΔЕ́\u3000', 'A\u00a0B']
    yield [' ' * 8192, 'a' * 2000, '№' * 217, ' 12345678901234567890', '\n/' * 1024]
    yield ['０１２３４５６７８９ ٣١٤١٥٩ ①②③④ ⅢⅤ⁴⁷ 001٢٣']
    yield ['Русский текст с ё и ё. HTTPServerFoo123. 中文，한글。हिन्दी العربية']
    for p in ('src/gguf.c', 'src/metal/nano.m', 'tools/nano_api.py', 'docs/nano.md'):
        yield [Path(p).read_text()]
    rng = random.Random(97)
    alphabet = 'aAЖ́0\t \r\n!/𝟜🪿'
    # Isolate chunks with explicit control parts so segmentation errors cannot
    # be masked by a neighbouring string.
    it = itertools.product(alphabet, repeat=4)
    while group := list(itertools.islice(it, 80)):
        yield [s for word in group for s in (''.join(word), 4)]
    for _ in range(2000):
        yield [''.join(rng.choices(alphabet + 'abcdЁёβΓ,$~_\\<>[]()\u200d', k=rng.randrange(1,200)))]
    for _ in range(400):
        codes = (rng.randrange(0x110000) for _ in range(160))
        yield [''.join(chr(cp) for cp in codes if not 0xd800 <= cp <= 0xdfff)]
    for _ in range(400):
        yield [''.join(rng.choices('ABCabc' if rng.randrange(2) else 'котпи', k=rng.randrange(1,600)))]


def run(root, shards, payload):
    return subprocess.run([root/'build/mlx-asm-nano', *shards], cwd=root, input=payload,
                          env=dict(os.environ, NANO_TOKENIZE='1'), stdout=subprocess.PIPE,
                          timeout=120, check=True).stdout.splitlines()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('shards', nargs=2, type=Path)
    args = parser.parse_args()
    rows = list(corpus())
    payload = b''.join(json.dumps(r, ensure_ascii=False).encode() + b'\n' for r in rows)
    results = []
    for root in [args.reference.resolve(), Path.cwd()]:
        start = time.monotonic()
        res = run(root, [p.resolve() for p in args.shards], payload)
        assert len(res) == len(rows)
        print(root.name, len(res), 'requests;', sum(len(x.split()) for x in res),
              'IDs;', round(time.monotonic()-start, 3), 's incl. startup and framing')
        results.append(res)
    failures = 0
    for i, (a,b) in enumerate(zip(*results)):
        if a != b:
            if failures < 4:
                j = next((j for j,(u,v) in enumerate(zip(a.split(),b.split())) if u != v),
                         min(len(a.split()), len(b.split())))
                print(i, repr(rows[i])[:150], j, a.split()[j:j+8], b.split()[j:j+8])
            failures += 1
    if failures:
        raise SystemExit(f'{failures} mismatches')
