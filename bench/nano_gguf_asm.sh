#!/bin/zsh
# nano_gguf_parse differential test. CPU only, reads the GGUF headers only.
# Usage: nano_gguf_asm.sh [more.gguf ...]
set -eu -o pipefail
here=${0:A:h}
models=${NANO_MODELS:-$HOME/models/nemochonk-nano/unsloth-230bd63}
out=$(mktemp -d /tmp/nano-gguf.XXXXXX)
trap 'rm -f "$out/test"; rmdir "$out"' EXIT
clang -O2 -Wall -Wextra -D_malloc=_testMalloc -D_calloc=_testCalloc $here/nano_gguf_asm.c $here/../src/aarch64/nano_gguf_parse.S -o $out/test
$out/test 2000 1500 $models/*-00001-of-00002.gguf "$@" &
$out/test 0 60000 $models/*-00002-of-00002.gguf &
# Every allocation against an unmapped page: catches writes past the tables.
DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib MALLOC_STRICT_SIZE=1 $out/test 20 0 2>&1 | sed '/^GuardMalloc/d;s/^/gmalloc: /' &
for job in ${${(v)jobstates##*:*:}%=*}; do wait $job; done
