"""Decode-only attribution for -DNANO_GAPS -DNANO_YIELD_COMPARE grid runs."""
from collections import defaultdict
import sys


def summarize(path):
    groups = defaultdict(list)
    ends = {}
    with open(path) as log:
        for line in log:
            if not line.startswith("yield "):
                continue
            _, request, mode, kind, pos, emitted, ms = line.split()
            if request == "1":  # grid warmup
                continue
            pos, emitted, ms = int(pos), int(emitted), float(ms)
            if pos != ends.get(request, 0) or emitted < 1 or ms <= 0:
                raise ValueError(line)
            ends[request] = pos + emitted
            groups[mode, kind].append((emitted, ms))
    if not groups:
        raise ValueError(f"No measured cycles in {path}")
    print(path, "requests", len(ends))
    print("mode path    cycles tokens  tok/cycle  ms/cycle    tok/s")
    for (mode, kind), rows in sorted(groups.items()):
        count = len(rows)
        tokens, ms = map(sum, zip(*rows))
        print(f"{mode:4} {kind:7} {count:6} {tokens:6} {tokens/count:10.3f}"
              f" {ms/count:9.2f} {1000*tokens/ms:8.2f}")


for filename in sys.argv[1:]:
    summarize(filename)
