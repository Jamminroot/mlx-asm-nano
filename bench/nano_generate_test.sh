#!/bin/sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/nano_generate_test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# Link REAL nano_plan, nano_prompt_step, nano_params, nano_commit_ids, nano_window,
# nano_credit, nano_init_draw, nano_suffix while hiding only _nano_linear so the C
# harness can mock nano_linear without modifying any source file.
clang -c "$ROOT/src/aarch64/nano_sample.S" -o "$TMP/sample.o"
ld -r -unexported_symbol _nano_linear "$TMP/sample.o" -o "$TMP/sample_nol.o"

ASM="$ROOT/src/aarch64/nano_generate.S $TMP/sample_nol.o $ROOT/src/aarch64/nano_draw.S $ROOT/src/aarch64/nano_exp.S $ROOT/src/aarch64/nano_ties.S $ROOT/src/aarch64/nano_zip.S"

clang -O3 -Wall -Wextra -Werror "$ROOT/bench/nano_generate_test.c" $ASM -o "$TMP/nano_generate_test"
"$TMP/nano_generate_test"

clang -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined "$ROOT/bench/nano_generate_test.c" $ASM -o "$TMP/nano_generate_test_san"
"$TMP/nano_generate_test_san" >/dev/null
echo "ASan/UBSan: clean"
