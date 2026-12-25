"""Analyze -DNANO_FRONTIER stderr. Skip the warmup request by default."""
import argparse
import struct
from collections import Counter, defaultdict


def fp(bits):
    return struct.unpack('f', struct.pack('I', bits))[0]


def analyze(lines, skip):
    counts = defaultdict(Counter)
    suffixes = defaultdict(Counter)
    past, history, end = {}, [], -1
    cycles = tokens = requests = 0
    scales = (0, .25, .5, .75, 1, 1.25, 1.5, 2)
    for line in lines:
        if line.startswith('DFlash2 rounds'):
            requests += 1
            end = -1
        if requests < skip or not line.startswith('frontier '):
            continue
        data = list(map(int, line.split()[1:]))
        assert len(data) == 306
        pos, n = data[:2]
        nodes = [data[i:i+4] for i in range(2, 18, 4)]
        # No prompt or copy rows in this trace. Only use contiguous spans:
        # an unobserved suffix must not be treated as a known match.
        if pos != end:
            past, history = {}, []
        end = pos+n
        cycles += 1
        tokens += n
        j = 0
        for depth in range(n):
            token, _, d, target = nodes[j]
            assert d == depth
            history.append(token)
            for width in (2, 3, 4):
                if len(history) < width:
                    continue
                key = tuple(history[-width:])
                if not depth and key in past:
                    hits = suffixes[width]
                    hits['seen'] += 1
                    hits['correct'] += past[key] == target
                    hits['new'] += past[key] == target and n == 1
                past[key] = target
            c = counts[depth]
            c['rows'] += 1
            children = [i for i in range(j+1, 4) if nodes[i][1] == j]
            hit = next((i for i in children if nodes[i][0] == target), None)
            if not children:
                c['leaf'] += 1
                assert depth == n-1
                break
            at = 18 + 96*j
            options = [(data[i], fp(data[i+1]), fp(data[i+2]))
                       for i in range(at, at+96, 3)]
            assert len({i for i, _, _ in options}) == 32, pos
            c['attempts'] += 1
            c['slots'] += len(children)
            c['high'] += target >= 65536
            c['pool'] += any(i == target for i, _, _ in options)
            for scale in scales:
                ranked = sorted(options, key=lambda t: t[1]+scale*(t[2]-t[1]), reverse=True)
                c[scale] += ranked[0][0] == target
                if scale == 1:
                    c['top3'] += any(i == target for i, _, _ in ranked[:3])
                    c['top2'] += any(i == target for i, _, _ in ranked[:2])
                    assert ranked[0][0] == nodes[children[0]][0], (pos, j)
            if hit is None:
                assert depth == n-1
                break
            c['hits'] += 1
            j = hit
    assert cycles and tokens == cycles + sum(c['hits'] for c in counts.values())
    assert counts[0]['attempts'] == cycles
    print('tree cycles', cycles, 'tokens', tokens, 'yield', round(tokens/cycles, 4))
    print('depth rows leaf attempts slots hits high pool top2 top3 | top1 selector scales', *scales)
    for d, c in sorted(counts.items()):
        print(d, *(c[k] for k in 'rows leaf attempts slots hits high pool top2 top3'.split()),
              '|', *(c[s] for s in scales))
    for width, c in sorted(suffixes.items()):
        print('suffix', width, 'seen', c['seen'], 'correct', c['correct'], 'new root hits', c['new'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=argparse.FileType('r'))
    parser.add_argument('--skip', type=int, default=1)
    args = parser.parse_args()
    analyze(args.log, args.skip)
