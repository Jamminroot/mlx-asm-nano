#!/bin/zsh
# CPU-only differential test for ARM64 ASM buildScreen (bench/nano_screen_plan.{S,inc})
# against the C buildScreen() in src/metal/nano.m across all 16 flag combinations. Zero GPU.
set -eu -o pipefail
cd ${0:A:h}/..

out=$(mktemp -d "${TMPDIR:-/tmp}/nano_screen_plan.XXXXXX")
trap 'rm -rf "$out"' EXIT

clang -c src/aarch64/nano_screen_plan.S -o "$out/screen_plan.o"
size "$out/screen_plan.o" | awk 'NR==2{printf "asm .text size: %s bytes\n", $1}'

asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n' | grep -v nano_screen_plan.S)"})
flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable)

# Compile in BOTH normal mode AND NANO_DISPATCH_REFERENCE mode (verifies include order safety!)
clang $flags -framework Foundation -framework Metal bench/nano_screen_plan.m "$out/screen_plan.o" $asm -o "$out/test"
"$out/test"

clang $flags -DNANO_DISPATCH_REFERENCE -framework Foundation -framework Metal bench/nano_screen_plan.m "$out/screen_plan.o" $asm -o "$out/test_ref"
"$out/test_ref" >/dev/null
echo "NANO_DISPATCH_REFERENCE build: clean"

clang -O1 -g -Wall -Wextra -Wno-unused-function -Wno-unused-variable -fsanitize=address,undefined \
    -framework Foundation -framework Metal bench/nano_screen_plan.m "$out/screen_plan.o" $asm -o "$out/test_san"
"$out/test_san" >/dev/null
echo "ASan/UBSan: clean"
