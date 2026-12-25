#!/bin/zsh
# nano_decode_plan differential test, CPU only, no Metal device. Build products
# stay in /tmp/nano-plan-build. NANO_PLAN_S and NANO_PLAN_INC test other copies.
set -eu -o pipefail
cd ${0:A:h}/..
out=${NANO_PLAN_OUT:-/tmp/nano-plan-build}
source=${NANO_PLAN_S:-src/aarch64/nano_decode_plan.S}
inc=${NANO_PLAN_INC:-$PWD/src/metal/nano_decode_plan.inc}
rounds=${NANO_PLAN_ROUNDS:-20000}
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
mkdir -p $out
flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable "-DNANO_PLAN_INC=\"$inc\"")
clang -c -Ibench -Isrc/aarch64 $source -o $out/plan.o
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n' | grep -v nano_decode_plan.S)"})
clang $flags -DNANO_DISPATCH_REFERENCE -c bench/nano_decode_plan.m -o $out/test.o
clang -framework Foundation -framework Metal $out/{test,plan}.o $asm -o $out/test
draft=(NANO_DFLASH=$model/dflash2/model.safetensors)
fast=($draft NANO_TREE=1 NANO_SCREEN=1 NANO_SPARSE=1 NANO_DOWN2=1 NANO_BYTE_UP=3 NANO_SHORT_EXACT=1)
jobs=()
check() { env -i HOME=$HOME ${@:2} $out/test $shards $1 $rounds & jobs+=$!; }
check plain
check draft $draft
check fast $fast NANO_UP2=1 NANO_MASKED=1 NANO_HEAD6=1
check pair $draft NANO_BYTE_UP=1 NANO_ROUTER16=1 NANO_ROUTE_WIDTH=2
check router4 $fast NANO_ROUTER16=1 NANO_ROUTE_WIDTH=4 NANO_GATE12=1
check router1 $draft NANO_ROUTER16=1 NANO_PACK=1 NANO_GATE12=1
for job in $jobs; do wait $job; done
