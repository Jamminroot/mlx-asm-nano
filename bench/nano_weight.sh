#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/nano_weight.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

if [ "$#" -eq 2 ]; then
    S1="$1"
    S2="$2"
else
    DIR="$HOME/models/nemochonk-nano/unsloth-230bd63"
    set -- "$DIR"/*.gguf
    [ "$#" -eq 2 ] || { echo "Expected 2 GGUF shards in $DIR; pass SHARD1 SHARD2" >&2; exit 2; }
    S1="$1"
    S2="$2"
fi

clang -c "$ROOT/src/aarch64/nano_weight.S" -o "$TMP/nano_weight.o"
size "$TMP/nano_weight.o" | awk 'NR==2{printf "asm .text size: %s bytes\n", $1}'

SRCS="$ROOT/bench/nano_weight.m $TMP/nano_weight.o $ROOT/src/aarch64/nano_tensor_name.S $ROOT/src/aarch64/nano_gguf.S $ROOT/src/aarch64/nano_gguf_parse.S"

clang -O3 -Wall -Wextra -Werror -framework Foundation -framework Metal $SRCS -o "$TMP/nano_weight"
"$TMP/nano_weight" "$S1" "$S2"

clang -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -framework Foundation -framework Metal \
    "$ROOT/bench/nano_weight.m" "$ROOT/src/aarch64/nano_weight.S" \
    "$ROOT/src/aarch64/nano_tensor_name.S" "$ROOT/src/aarch64/nano_gguf.S" "$ROOT/src/aarch64/nano_gguf_parse.S" \
    -o "$TMP/nano_weight_san"
"$TMP/nano_weight_san" "$S1" "$S2" >/dev/null
echo "ASan/UBSan: clean"
