#!/bin/zsh
# nano_parts differential test, CPU only. Usage: nano_parts.sh [worker]
# With a worker (build/mlx-asm-nano) also compares the corpus of nano_tokens.py
# with its JSON encode(). Tokenizer-only mode does not open Metal.
# Build products stay in /tmp/nano-parts-build and are overwritten.
# NANO_PARTS_S tests another source file, without timing or the worker.
set -eu -o pipefail
here=${0:A:h}
root=$here:h
worker=${1:+${1:A}}
base=$HOME/models/nemochonk-nano/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000
model=${base}1-of-00002.gguf
out=${NANO_PARTS_OUT:-/tmp/nano-parts-build}
mkdir -p $out
clang -c -D_tek_encode=_testEncode -I$root/src/aarch64 ${NANO_PARTS_S:-$root/src/aarch64/nano_parts.S} -o $out/parts.o
clang -O3 -Wall -Wextra -Wno-unused-function -D_malloc=_testMalloc $here/nano_parts.c $out/parts.o \
    $root/src/aarch64/nano_{memory,tekken,long}.S $root/src/gguf.c -o $out/test
jobs=()
for i in 0 1 2 3 4 5; do $out/test $model utf8 $i 6 & jobs+=$!; done
for seed in 1 2 3 4; do $out/test $model random $seed ${NANO_PARTS_CASES:-6000} & jobs+=$!; done
for job in $jobs; do wait $job; done
if [[ -n ${NANO_PARTS_S:-} ]]; then exit 0; fi
$out/test $model time $root/src/metal/nano.m $root/docs/nano.md
if [[ -z $worker ]]; then exit 0; fi
cd $root
PYTHONPATH=$here python3 -B - $out <<'P'
import json, struct, sys
from nano_tokens import corpus
with open(sys.argv[1]+'/requests','wb') as b, open(sys.argv[1]+'/json','wb') as j:
    for row in corpus():
        p = b''.join(struct.pack('<I', 1<<31|x) if isinstance(x,int) else
                     struct.pack('<I', len(x.encode()))+x.encode() for x in row)
        b.write(struct.pack('<I', len(p))+p)
        j.write(json.dumps(row, ensure_ascii=False).encode()+b'\n')
P
$out/test $model ids $out/requests > $out/mine
env -u NANO_SPARSE -u NANO_BYTE_UP -u NANO_WIRE NANO_TOKENIZE=1 $worker $model ${base}2-of-00002.gguf < $out/json > $out/theirs
cmp $out/mine $out/theirs
echo "worker: $(wc -l < $out/mine | tr -d ' ') requests, $(wc -w < $out/mine | tr -d ' ') ids identical"
