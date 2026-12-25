#!/bin/zsh
# CPU-only differential test for ARM64 ASM buildGpuContext (bench/nano_ctx_plan.{S,inc})
# against the C buildGpuContext() on the real contextGraph built by buildDraft(). Zero GPU.
set -eu -o pipefail
cd ${0:A:h}/..

out=$(mktemp -d "${TMPDIR:-/tmp}/nano_ctx_plan.XXXXXX")
trap 'rm -rf "$out"' EXIT

model=${1:-$HOME/models/nemochonk-nano/dflash2/model.safetensors}
[[ -f $model ]] || { echo "DFlash2 checkpoint not found: $model" >&2; exit 2; }

clang -c src/aarch64/nano_ctx_plan.S -o "$out/ctx_plan.o"
size "$out/ctx_plan.o" | awk 'NR==2{printf "asm .text size: %s bytes\n", $1}'

asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n' | grep -v nano_ctx_plan.S)"})
flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable)

clang $flags -framework Foundation -framework Metal bench/nano_ctx_plan.m "$out/ctx_plan.o" $asm -o "$out/test"
env -i HOME="$HOME" NANO_DFLASH="$model" "$out/test" "$model"

clang -O1 -g -Wall -Wextra -Wno-unused-function -Wno-unused-variable -fsanitize=address,undefined \
    -framework Foundation -framework Metal bench/nano_ctx_plan.m "$out/ctx_plan.o" $asm -o "$out/test_san"
env -i PATH="$PATH" HOME="$HOME" NANO_DFLASH="$model" "$out/test_san" "$model" >/dev/null
echo "ASan/UBSan: clean"
