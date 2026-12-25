"""Print the file offsets of output.weight and output_norm.weight in a GGUF."""
import struct
import sys

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
f = open(sys.argv[1], 'rb')


def read(fmt):
    fmt = '<' + fmt
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def text():
    return f.read(read('Q')[0])


def skip(kind):
    if kind == 8:
        text()
    elif kind == 9:
        inner, n = read('IQ')
        if inner in SIZE:
            f.seek(SIZE[inner] * n, 1)
        else:
            for _ in range(n):
                skip(inner)
    else:
        f.seek(SIZE[kind], 1)


magic, _, tensors, keys = read('4sIQQ')
assert magic == b'GGUF'
for _ in range(keys):
    assert text() != b'general.alignment'
    skip(read('I')[0])
found = {}
want = {b'output.weight': ((3072, 262144), 30), b'output_norm.weight': ((3072,), 0)}
for _ in range(tensors):
    name = text()
    dims = read('Q' * read('I')[0])
    kind, offset = read('IQ')
    if name in want:
        assert (tuple(d for d in dims if d != 1), kind) == want[name], (name, dims, kind)
        found[name] = offset
start = (f.tell() + 31) // 32 * 32
print(*(start + found[n] for n in want))
