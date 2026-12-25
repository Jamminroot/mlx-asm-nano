"""Check every production shader composition against the source files."""
import ctypes
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]


def source(suffix):
    return (root / 'src/metal' / f'nano{suffix}.metal').read_bytes().replace(b'\r\n', b'\n')


with tempfile.TemporaryDirectory() as tmp:
    dylib = Path(tmp) / 'nano.dylib'
    subprocess.run(['clang', '-dynamiclib', 'src/aarch64/nano_shaders.S',
                    'src/aarch64/nano_memory.S', '-o', dylib], cwd=root, check=True)
    compose = ctypes.CDLL(str(dylib)).nano_shaders
    compose.argtypes = [ctypes.c_uint]
    compose.restype = ctypes.c_char_p
    base = b'#define MAX_BATCH 512\n' + source('').replace(
        b'#include "nano_mxfp4.metal"', source('_mxfp4'))
    variants = [source('_' + name) for name in 'mqa expert dense escape draft sparse head6'.split()]
    variants[4] += b'\n' + source('_gqa')
    for mask in range(128):
        expected = base + b''.join(b'\n' + s for i, s in enumerate(variants) if mask >> i & 1)
        assert compose(mask) == expected, mask
    print('128 shader variants byte-exact')
