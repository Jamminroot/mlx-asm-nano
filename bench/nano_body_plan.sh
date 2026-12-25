#!/bin/zsh
# nano_body_plan differential test, CPU only, no Metal device. Build products
# stay in /tmp/nano-body-build. NANO_BODYPLAN_S and NANO_BODYPLAN_INC test other copies.
set -eu -o pipefail
cd ${0:A:h}/..
out=${NANO_BODYPLAN_OUT:-/tmp/nano-body-build}
source=${NANO_BODYPLAN_S:-src/aarch64/nano_body_plan.S}
inc=${NANO_BODYPLAN_INC:-$PWD/src/metal/nano_body_plan.inc}
rounds=${NANO_BODYPLAN_ROUNDS:-10000}
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
mkdir -p $out
flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable "-DNANO_PLAN_INC=\"$inc\"")
clang -c -Ibench -Isrc/aarch64 $source -o $out/plan.o
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n' | grep -v nano_body_plan.S)"})
clang $flags -DNANO_DISPATCH_REFERENCE -c bench/nano_body_plan.m -o $out/test.o
clang -framework Foundation -framework Metal $out/{test,plan}.o $asm -o $out/test
draft=(NANO_DFLASH=$model/dflash2/model.safetensors)
fast=($draft NANO_TREE=1 NANO_SCREEN=1 NANO_SPARSE=1 NANO_DOWN2=1 NANO_BYTE_UP=3 NANO_SHORT_EXACT=1)
jobs=()
check() { env -i HOME=$HOME ${@:2} $out/test $shards $1 $rounds & jobs+=$!; }
check head $draft NANO_TREE=1 NANO_SCREEN=1
check fast8 $fast NANO_HEAD6=1 NANO_UP2=1 NANO_MASKED=1
for job in $jobs; do wait $job; done
