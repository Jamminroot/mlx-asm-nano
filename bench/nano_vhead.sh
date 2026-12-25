#!/bin/zsh
# NANO_VHEAD: cheaper lossless screening for the verifier's four-row head.
#   check       CPU only: kernels on the emulator, graph on a fake Metal device
#   compile     Metal pipelines, no GPU commands
#   dump FILE   GPU: production worker, saves real head inputs; takes the lock
#   bench FILE  GPU: head alone on these inputs (about 3 GB); takes the lock
#   build       patched production worker -> $out/tree/build/nano-mtp-wire
#   ab [args]   GPU: whole worker, nano_vhead_ab.py; takes the lock
#   gpu         dump, bench and ab
# Works on an archive of the base commit, never on the work tree.
set -eu -o pipefail
repo=${0:A:h}/..
cd $repo
what=${1:-check}; shift || true
if [[ $what == gpu ]]; then # all GPU steps in order
    file=$(mktemp -d /tmp/nano-vhead-in.XXXXXX)/head.bin
    zsh bench/nano_vhead.sh dump $file
    zsh bench/nano_vhead.sh bench $file
    zsh bench/nano_vhead.sh ab "$@"
    exit
fi
out=${NANO_VHEAD_OUT:-$(mktemp -d /tmp/nano-vhead.XXXXXX)}
mkdir -p $out/{old,tree}
for t in old tree; do git -c core.autocrlf=false archive ${NANO_VHEAD_BASE:-6e75323} src bench tools Makefile | tar -x -C $out/$t; done
cp bench/nano_vhead* $out/tree/bench/
[[ -n ${NANO_VHEAD_METAL:-} ]] && cp $NANO_VHEAD_METAL $out/tree/bench/nano_vhead.metal
[[ -n ${NANO_VHEAD_INC:-} ]] && cp $NANO_VHEAD_INC $out/tree/bench/nano_vhead.inc
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME NANO_WIRE=1 NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_ONLY=1 NANO_MTP_AB=1 NANO_MTP_CACHE=1 NANO_MTP_FORK=957 NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 NANO_FORK_HIGH=128 NANO_DIRECT_DOWN=1
      NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
python=$HOME/.omlx-venv/bin/python
cd $out/tree
if [[ $what == dump ]]; then
    file=${1:?dump FILE}
    [[ $file == /* ]] || { echo "absolute path, please"; exit 2; }
    sed -i '' '/b.hi Ltree_check/a\
    bl _vhead_dump
' src/aarch64/nano_tree.S
    grep -c 'bl _vhead_dump' src/aarch64/nano_tree.S | grep -qx 1
    cat bench/nano_vhead_dump.inc >> src/metal/nano.m
    make -s nano-mtp-wire
    [[ -n ${NANO_VHEAD_BUILD:-} ]] && { echo $out/tree/build/nano-mtp-wire; exit; }
    env -i PATH=$PATH $base $python -B bench/nano_vhead_ab.py $out/tree/build/nano-mtp-wire $out $shards -- --dump $file
    exit
fi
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
[[ $what == check ]] || { sed -n '2,12p' $repo/bench/nano_vhead.sh; exit 2; }
# Kernels as C++. No contraction: the emulator checks the order of operations.
sed '/^\/\/ Metal as C++\./,$d' bench/nano_opt_down_cpu.cpp | sed 's/nano_opt_down: /nano_vhead: /' > $out/emulator.h
sed -e 's/^kernel /static /' -e 's/auto a=tensor(/auto a=makeTensor(/' -e 's/tensor<device int4b_format/tensor4<int4b_format/' bench/nano_vhead.metal > $out/kernels.h
{ sed -n '/^\/\/ Keep the BF16 trunk/,/^kernel void bf_mv/p' src/metal/nano.metal | sed '$d'; sed -n '/^\/\/ Track one promising/,$p' src/metal/nano_head6.metal; } | sed 's/^kernel /static /' > $out/screen.h
clang++ -std=c++20 -O2 -ffp-contract=off -Wno-unknown-attributes -Wno-unused -I$out bench/nano_vhead_cpu.cpp -o $out/cpu
offsets=($($python -I bench/nano_vhead_offset.py $shards[2]))
jobs=()
for seed in 1 2 3; do $out/cpu $seed & jobs+=$!; done
for seed in 4 5 6 7; do $out/cpu $seed $shards[2] $offsets & jobs+=$!; done
# Whole graph on the full head, for inputs saved by dump.
inputs=${NANO_VHEAD_INPUTS:-$HOME/models/dual-23/vhead.bin}
[[ -f $inputs ]] && for part in 0 1; do $out/cpu $part $shards[2] $offsets $inputs & jobs+=$!; done
if [[ -z ${NANO_VHEAD_KERNELS:-} ]]; then
    builds=()
    for t in old tree; do
        ( cd $out/$t
        sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
            -e 's/^        bootMark("plan");/        fakeReady();&/' -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);\
/' src/metal/nano.m
        grep -c 'fakeDevice()\|(void)reserveModel;\|fakeReady();' src/metal/nano.m | grep -qx 3
        clang -O2 -Wall -Wextra -DNANO_VHEAD_FAKE $flags $libs bench/nano_mtp_only_test.m $(make -s nano-mtp-sources) -o $out/$t.test ) & builds+=$!
    done
    for j in $builds; do wait $j; done
    python3 - $out/input <<'P'
import struct,sys
f=open(sys.argv[1],'wb')
for ids,n,temp in ((range(4000,4040),40,1),(range(20000,20610),30,1),(range(7000,7050),20,0)):
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,temp,.005,1,1,0,64))
    for i in ids: f.write(struct.pack('<I',i|0x80000000))
P
    runs=()
    env -i $base TRACE=$out/old.trace $out/old.test $shards < $out/input > $out/old.out 2> $out/old.err & runs+=$!
    for m in 0 1; do env -i $base NANO_VHEAD=$m TRACE=$out/$m.trace $out/tree.test $shards < $out/input > $out/$m.out 2> $out/$m.err & runs+=$!; done
    for j in $runs; do wait $j || { tail -n 3 $out/{old,0,1}.err; exit 1; }; done
    cmp $out/old.out $out/0.out; cmp $out/old.out $out/1.out; cmp $out/old.trace $out/0.trace
    python3 bench/nano_vhead_trace.py $out/old.trace $out/1.trace
    grep '^vhead:' $out/1.err
fi
failed=0; for j in $jobs; do wait $j || failed=1; done
exit $failed
