#!/bin/zsh
# nano_expert_plan differential test, CPU only, no Metal device. Build products
# stay in /tmp/nano-expert-build. NANO_EXPERTPLAN_S and NANO_EXPERTPLAN_INC test other copies.
set -eu -o pipefail
cd ${0:A:h}/..
out=${NANO_EXPERTPLAN_OUT:-/tmp/nano-expert-build}
source=${NANO_EXPERTPLAN_S:-src/aarch64/nano_expert_plan.S}
inc=${NANO_EXPERTPLAN_INC:-$PWD/src/metal/nano_expert_plan.inc}
rounds=${NANO_EXPERTPLAN_ROUNDS:-10000}
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
mkdir -p $out
flags=(-O2 -Wall -Wextra -Wno-unused-function -Wno-unused-variable "-DNANO_PLAN_INC=\"$inc\"")
clang -c -Ibench -Isrc/aarch64 $source -o $out/plan.o
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n' | grep -v nano_expert_plan.S)"})
clang $flags -DNANO_DISPATCH_REFERENCE -c bench/nano_expert_plan.m -o $out/test.o
clang -framework Foundation -framework Metal $out/{test,plan}.o $asm -o $out/test
jobs=()
check() { env -i HOME=$HOME ${@:3} $out/test $shards $1 $2 & jobs+=$!; }
check plain $rounds
check other $((rounds+1))
check pack $((rounds/2)) NANO_PACK=1 NANO_PACK2=1
check router16 ${NANO_EXPERTPLAN_ROUTER:-300} NANO_ROUTER16=1 NANO_ROUTE_WIDTH=2
for job in $jobs; do wait $job; done
