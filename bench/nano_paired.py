"""Read per-request JSON timings, aggregating repeats before pairing prompts."""
import json
import random
import statistics
import sys
from collections import defaultdict


def summary(path):
    by_mode = defaultdict(lambda: defaultdict(list))
    for sample in json.load(open(path)):
        by_mode[sample["mode"]][sample["name"]].append(sample)
    base = next(iter(by_mode.values()))
    names = list(base)
    print(path, len(names), "paired prompts")
    for mode, cases in by_mode.items():
        assert cases.keys() == base.keys()
        for name in names:
            assert [r["n"] for r in cases[name]] == [r["n"] for r in base[name]]
        print("mode", mode)
        for metric in ("wall", "decode"):
            def cost(rows):
                return [statistics.mean(r[metric] for r in rows[name]) for name in names]
            a, b = cost(base), cost(cases)
            speed = sum(cases[n][0]["n"] - (metric == "decode") for n in names) / sum(b)
            delta = [x / y - 1 for x, y in zip(a, b)]
            rng = random.Random(137)
            draws = []
            # Resample whole prompts; repeated passes are not independent.
            for _ in range(5000):
                ix = rng.choices(range(len(names)), k=len(names))
                draws.append(sum(a[i] for i in ix) / sum(b[i] for i in ix) - 1)
            draws.sort()
            print(f"  {metric:6s} {speed:6.2f} tok/s  {sum(a)/sum(b)-1:+.2%}"
                  f"  median {statistics.median(delta):+.2%}  wins {sum(d > 0 for d in delta)}"
                  f"  bootstrap 95% [{draws[125]:+.2%}, {draws[4874]:+.2%}]")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        summary(filename)
