#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/nano_tree_run_test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

SRCS="$ROOT/bench/nano_tree_run_test.m $ROOT/src/aarch64/nano_tree.S $ROOT/src/aarch64/nano_dispatch.S $ROOT/src/aarch64/nano_tekken.S $ROOT/src/aarch64/nano_wire.S"

clang -O3 -Wall -Wextra -Werror -framework Foundation -framework Metal $SRCS -o "$TMP/nano_tree_run_test"
"$TMP/nano_tree_run_test"

clang -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -framework Foundation -framework Metal $SRCS -o "$TMP/nano_tree_run_test_san"
"$TMP/nano_tree_run_test_san" >/dev/null
echo "ASan/UBSan: clean"
