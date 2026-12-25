#!/bin/zsh
# CPU-only independent audit & negative test for src/aarch64/nano_build_draft.S.
# Uses sparse files only (zero model file access, zero GPU, engine untouched).
set -eu -o pipefail
cd ${0:A:h}/..

out=$(mktemp -d "${TMPDIR:-/tmp}/nano_draft_guard.XXXXXX")
trap 'rm -rf "$out"' EXIT

# Export Ldf_header / Ldf_offsets from src/aarch64/nano_draft_layout.inc as
# read-only test symbols without modifying any engine source file.
cat >"$out/layout_export.S" <<'EOF'
.section __TEXT,__const
.p2align 4
.globl _guard_expected_header
_guard_expected_header:
#include "src/aarch64/nano_draft_layout.inc"
.globl _guard_expected_offsets
_guard_expected_offsets = Ldf_offsets
EOF

clang -c -I. "$out/layout_export.S" -o "$out/layout_export.o"
shasum -a 256 src/aarch64/nano_build_draft.S | awk '{print "target SHA256:", $1}'

asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"})
flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable)

clang $flags -framework Foundation -framework Metal \
    bench/nano_draft_guard.m "$out/layout_export.o" $asm -o "$out/guard"
"$out/guard"

clang -O1 -g -Wall -Wextra -Wno-unused-function -Wno-unused-variable -fsanitize=address,undefined \
    -framework Foundation -framework Metal \
    bench/nano_draft_guard.m "$out/layout_export.o" $asm -o "$out/guard_san"
"$out/guard_san" >/dev/null
echo "ASan/UBSan: clean"
