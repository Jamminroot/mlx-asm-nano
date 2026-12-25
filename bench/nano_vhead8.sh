#!/bin/zsh
# INT8 matrix variant of nano_vhead.sh: 8 x 32 tiles, no 4-bit codes. Same
# patch, benchmark and A/B, with the kernels and the graph of nano_vhead8.*.
#   check       CPU only: kernels on the emulator
#   compile     Metal pipelines, no GPU commands
#   bench FILE  GPU: head alone on these inputs (about 3 GB); takes the lock
#   build       patched production worker -> $out/tree/build/nano-mtp-wire
#   ab [args]   GPU: whole worker, nano_vhead_ab.py; takes the lock
# Works on an archive of the base commit, never on the work tree.
set -eu -o pipefail
repo=${0:A:h}/..
cd $repo
what=${1:-check}; shift || true
out=${NANO_VHEAD_OUT:-$(mktemp -d /tmp/nano-vhead8.XXXXXX)}
mkdir -p $out/tree
for t in tree; do git -c core.autocrlf=false archive ${NANO_VHEAD_BASE:-6e75323} src bench tools Makefile | tar -x -C $out/$t; done
cp bench/nano_vhead* $out/tree/bench/
cp ${NANO_VHEAD_METAL:-bench/nano_vhead8.metal} $out/tree/bench/nano_vhead.metal
cp bench/nano_vhead8.inc $out/tree/bench/nano_vhead.inc
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME NANO_WIRE=1 NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_ONLY=1 NANO_MTP_AB=1 NANO_MTP_CACHE=1 NANO_MTP_FORK=957 NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 NANO_FORK_HIGH=128 NANO_DIRECT_DOWN=1
      NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
python=$HOME/.omlx-venv/bin/python
cd $out/tree
patch -s -p1 < bench/nano_vhead.patch
libs=(-framework Foundation -framework Metal)
flags=(-DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP)
if [[ $what == compile || $what == bench ]]; then
    clang -O2 -Wall -Wextra -Wno-unused-function -DNANO_MTP_BENCH -DNANO_MTP_EMBED $libs bench/nano_vhead_bench.m $(make -s nano-asm-sources) -o $out/bench
    [[ $what == compile ]] && { env -i $base $out/bench --compile $(sed -n 's/^kernel void \([a-z0-9_]*\)(.*/\1/p' bench/nano_vhead.metal); exit; }
    file=${1:?bench FILE}
    mkdir /tmp/qwen4-gpu.lock
    trap 'rmdir /tmp/qwen4-gpu.lock' EXIT
    [[ -z $(lsof -nP -iTCP:8097 -sTCP:ESTABLISHED) ]] || { echo "clients on :8097"; exit 1; }
    env -i $base $out/bench $shards $file
    exit
fi
if [[ $what == build || $what == ab ]]; then
    make -s nano-mtp-wire
    [[ $what == build ]] && { echo $out/tree/build/nano-mtp-wire; exit; }
    env -i PATH=$PATH $base $python -B bench/nano_vhead_ab.py $out/tree/build/nano-mtp-wire $out $shards -- "$@"
    exit
fi
[[ $what == check ]] || { sed -n '2,10p' $repo/bench/nano_vhead8.sh; exit 2; }
# Emulator and matmul2d model of nano_vhead_cpu.cpp. No contraction.
sed '/^\/\/ Metal as C++\./,$d' bench/nano_opt_down_cpu.cpp | sed 's/nano_opt_down: /nano_vhead8: /' > $out/emulator.h
sed '/^#include "screen.h"/,$d' bench/nano_vhead_cpu.cpp > $out/model.h
sed -e 's/^kernel /static /' -e 's/auto \([ab]\)=tensor(/auto \1=makeTensor(/' bench/nano_vhead.metal > $out/kernels.h
clang++ -std=c++20 -O2 -ffp-contract=off -Wno-unknown-attributes -Wno-unused -I$out bench/nano_vhead8_cpu.cpp -o $out/cpu
offsets=($($python -I bench/nano_vhead_offset.py $shards[2]))
jobs=()
for seed in 1 2 3; do $out/cpu $seed & jobs+=$!; done
for seed in 4 5 6; do $out/cpu $seed $shards[2] $offsets[1] & jobs+=$!; done
failed=0; for j in $jobs; do wait $j || failed=1; done
exit $failed
