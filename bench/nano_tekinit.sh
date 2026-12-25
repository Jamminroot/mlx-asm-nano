#!/bin/zsh
# tek_init differential test, CPU only. Usage: nano_tekinit.sh [other.gguf]
set -eu -o pipefail
here=${0:A:h}
model=${1:-$HOME/models/nemochonk-nano/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf}
out=$(mktemp -d /tmp/nano-tekinit.XXXXXX)
trap 'rm -f "$out/test"; rmdir "$out"' EXIT
clang -O3 -Wall -Wextra -Wno-unused-function -D_malloc=_testMalloc -D_calloc=_testCalloc -D_free=_testFree \
    $here/nano_tekinit.c $here/../src/aarch64/nano_{tekinit,memory,tekken,long}.S $here/../src/gguf.c -o $out/test
$out/test $model basic 0 0
jobs=()
for seed in 1 2 3; do $out/test $model random 300 $seed & jobs+=$!; done
# Allocations next to unmapped pages: catches writes past the tables.
DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib MALLOC_STRICT_SIZE=1 $out/test $model random 20 4 2>&1 | sed '/^GuardMalloc/d;s/^/gmalloc: /' & jobs+=$!
for job in $jobs; do wait $job; done
