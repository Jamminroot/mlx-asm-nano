"""NANO_FAST43 on real requests: EXE OUT SHARD1 SHARD2 [--limit 513].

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
    log = args.out / 'fast43.log'
    env = dict(os.environ, NANO_FAST43=os.environ.get('NANO_FAST43', '3'), NANO_FAST43_AB='1')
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
    lines = [int(m) for m in re.findall(r"^fast43 mode (\d) rows \d+$", log.read_text(), re.M)]
    assert [bool(m) for m in lines] == [bool(s["mode"]) for s in samples], "modes"
    print(f"{len(samples)} requests, replies identical")
    output = args.out / 'fast43.json'
    output.write_text(json.dumps(samples[1:], indent=2))
    nano_paired.summary(output)  # mode 0 = off, 3 = on


if __name__ == '__main__':
    main()
