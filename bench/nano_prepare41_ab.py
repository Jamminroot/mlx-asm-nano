"""NANO_PREPARE on real requests: EXE OUT SHARD1 SHARD2 [--limit 513].

One worker, 12 prompts, two passes per side in ABBA BAAB order after a warm
request. Every reply must be identical on both sides. Takes the GPU lock.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess as sp

import nano_paired
import nano_yield957_ab as ab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe')
    parser.add_argument('out', type=Path)
    parser.add_argument('shards', nargs=2)
    parser.add_argument('--limit', type=int, default=513)
    args = parser.parse_args()
    assert 32 <= args.limit <= 65535
    rows = json.loads(Path(__file__).with_name('nano_holdout.json').read_bytes())
    log = args.out / 'prepare41.log'
    env = dict(os.environ, NANO_PREPARE='1', NANO_PREPARE_AB='1')
    ab.LOCK.mkdir()
    try:
        ab.safe()
        with log.open('w') as err:
            proc = sp.Popen([args.exe, *args.shards], stdin=sp.PIPE, stdout=sp.PIPE, stderr=err, env=env)
            try:
                samples = ab.requests(proc, rows, args.limit, ab.safe)
                proc.stdin.close()
                assert proc.wait(timeout=30) == 0, log
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
    finally:
        ab.LOCK.rmdir()
    # The counters of a request are printed when the next one starts.
    lines = [tuple(map(int, m)) for m in re.findall(r'^prepare mode (\d) made (\d+) used (\d+)$', log.read_text(), re.M)]
    assert len(lines) == len(samples) - 1, (len(lines), len(samples))
    made = used = 0
    for sample, (on, m, u) in zip(samples, lines):
        assert on == bool(sample['mode']) and (on or not m) and u <= m, (sample['name'], on, m, u)
        made += m
        used += u
    assert used, 'nothing was prepared'
    print(f'{len(samples)} requests, replies identical; prepared {made}, used {used}')
    output = args.out / 'prepare41.json'
    output.write_text(json.dumps(samples[1:], indent=2))
    nano_paired.summary(output)  # mode 0 = off, 3 = on


if __name__ == '__main__':
    main()
