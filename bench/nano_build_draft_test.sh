#!/bin/zsh
# CPU-only differential test for buildDraft (native ASM vs NANO_DISPATCH_REFERENCE C).
# Build products stay in a temp dir (or NANO_BUILD_DRAFT_OUT). Zero GPU/Metal device.
# Optional override: NANO_BUILD_DRAFT_S=/path/to/nano_build_draft.S
set -eu -o pipefail
cd ${0:A:h}/..

if [[ -n ${NANO_BUILD_DRAFT_OUT:-} ]]; then
    out=$NANO_BUILD_DRAFT_OUT
    mkdir -p "$out"
else
    out=$(mktemp -d "${TMPDIR:-/tmp}/nano_build_draft_test.XXXXXX")
    trap 'rm -rf "$out"' EXIT
fi

model=${1:-$HOME/models/nemochonk-nano/dflash2/model.safetensors}
[[ -f $model ]] || { echo "DFlash2 checkpoint not found: $model" >&2; exit 2; }

flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable)
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"})
extra_asm=()
if [[ -n ${NANO_BUILD_DRAFT_S:-} ]]; then
    asm=(${asm:#*nano_build_draft.S})
    clang -c -Isrc/aarch64 "$NANO_BUILD_DRAFT_S" -o "$out/build_draft.o"
    extra_asm=("$out/build_draft.o")
fi

clang $flags -c bench/nano_build_draft_test.m -o "$out/native.o" & first=$!
clang $flags -DNANO_DISPATCH_REFERENCE -c bench/nano_build_draft_test.m -o "$out/reference.o"
wait $first

clang -framework Foundation -framework Metal "$out/native.o" "$out/reference.o" $extra_asm $asm -o "$out/test"
env -i HOME="$HOME" NANO_DFLASH="$model" "$out/test" "$model"
