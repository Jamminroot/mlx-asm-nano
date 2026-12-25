"""Read paired branch grids: nano_branches.py run.log 0 1 2 3"""
from collections import defaultdict
from statistics import median
import sys


def summarize(log, modes):
    # First request warms up the pipelines. Rotate, then reverse on alternate
    # passes in the same way as the grid harness. No per-prompt early exits.
    records = []
    labels = []
    gpu = defaultdict(lambda: defaultdict(list))
    for line in log:
        fields = line.split()
        if line.startswith("branch_mode "):
            labels.append(fields[1])
        elif line.startswith("DFlash2 rounds "):
            rounds, copies, accepts = map(int, fields[2:7:2])
        elif line.startswith("tree rounds "):
            trees, branches, sides = int(fields[2]), int(fields[4]), int(fields[7])
            assert rounds == trees + copies
            records.append((trees, branches, sides, rounds, accepts + rounds))
        elif line.startswith("gap "):
            _, rid, kind, _, _, _, start, end, _ = fields
            gpu[int(rid)][kind].append(1000*(float(end)-float(start)))
    n = len(modes)
    assert len(records) > 1 and (len(records)-1) % n == 0
    assert not labels or len(labels) == len(records)
    totals = defaultdict(list)
    for rid, stats in enumerate(records[1:], 2):
        prompt, offset = divmod(rid-2, n)
        if (prompt//n) % 2:
            offset = n-1-offset
        mode = modes[(offset+prompt) % n]
        assert not labels or labels[rid-1] == mode
        row = gpu[rid]
        if row:
            assert len(row['tree']) == len(row['draft']) == stats[0]
            stats = (*stats, median(row['draft']), median(row['tree']))
        totals[mode].append(stats)
    print("mode tree branches side_hits all_rounds all_tokens yield_incl_copy",
          "draft_ms verify_ms" if any(gpu.values()) else "")
    for mode, rows in totals.items():
        cols = list(zip(*rows))
        counts = list(map(sum, cols[:5]))
        print(mode, *counts, round(counts[4]/counts[3], 4),
              *(round(median(c), 3) for c in cols[5:]))
        print("  tree rounds per prompt:", *cols[0])


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        summarize(f, sys.argv[2:])
