#!/bin/zsh
# NANO_LONG: sparse attention index of long prompts by matmul, same positions.
#   check    CPU: kernels on the emulator, whole NAS1 worker on a fake Metal
#            device with the real shards; takes the GPU lock while it runs
#   compile  Metal pipelines, no GPU commands
#   build    patched production worker, prints its path
#   bench    GPU: old and new kernels, 512 rows at 2.5k..64k, positions compared;
#            takes the lock; about 1 GB of memory
# Base: 7c08df1 (NANO_LONG41_BASE). Works in a copy.
# Worker A/B: NANO_LONG=1 NANO_LONG_AB=1, ABBA BAAB per request.
set -eu -o pipefail
repo=${0:A:h:h}
cd $repo
what=${1:-check}
[[ $what == (check|compile|build|bench) ]] || { sed -n '2,12p' $repo/bench/nano_long41.sh; exit 2; }
out=${NANO_LONG41_OUT:-$(mktemp -d /tmp/nano-long41.XXXXXX)}
mkdir -p $out/{old,tree}
for t in old tree; do git -c core.autocrlf=false archive ${NANO_LONG41_BASE:-7c08df1} src bench tools Makefile | tar -x -C $out/$t; done
cp bench/nano_long41* $out/tree/bench/
( cd $out/tree; GIT_CEILING_DIRECTORIES=$out git apply $repo/bench/nano_long41.patch )
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME NANO_WIRE=1 NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_ONLY=1 NANO_MTP_AB=1 NANO_MTP_CACHE=1 NANO_MTP_FORK=957 NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 NANO_FORK_HIGH=128 NANO_DIRECT_DOWN=1
      NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
native=(-DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP -framework Foundation -framework Metal)
cd $out/tree
if [[ $what == build ]]; then make -s nano-mtp-wire; echo $out/tree/build/nano-mtp-wire; exit; fi
lock=/tmp/qwen4-gpu.lock
hold(){ mkdir $lock || { echo "GPU lock is taken"; exit 1; }; trap 'rmdir $lock' EXIT; }
if [[ $what == compile || $what == bench ]]; then
    # Broken kernels that the startup check has to reject; only in this copy.
    python3 bench/nano_long41_broken.py bench/nano_long41.metal
    sed -i '' -e 's/#40,lsl #12/#56,lsl #12/' -e 's/Lmetal_out,163840/Lmetal_out,229376/' src/aarch64/nano_shaders.S # room for them
    clang -O2 -Wall -Wextra -Wno-unused-function $native bench/nano_long41_bench.m $(make -s nano-mtp-sources) -o $out/bench
    if [[ $what == compile ]]; then env -i $base $out/bench $shards --compile; exit; fi
    hold
    pmset -g batt | grep -q 'AC Power' || { echo "not on AC power"; exit 1; }
    [[ $(sysctl -n kern.memorystatus_vm_pressure_level) == 1 ]] || { echo "memory pressure"; exit 1; }
    [[ -z $(lsof -nP -iTCP:8097 -sTCP:ESTABLISHED) ]] || { echo "clients on :8097"; exit 1; }
    env -i $base $out/bench $shards
    exit
fi
[[ -n ${NANO_LONG41_LOCKED:-} ]] || hold
sed '/^\/\/ Metal as C++\./,$d' bench/nano_opt_down_cpu.cpp > $out/emulator.h
{ sed -n '/^kernel void index_weights/,/^}/p;/^inline uint causalEnd/,/^}/p;/^inline uint physicalKey/,/^}/p;/^kernel void index_score/,/^}/p;/^kernel void index_top/,/^}/p' src/metal/nano.metal
  # No matmul on the CPU; threadgroup is `static` there, which no parameter can be.
  sed -e '/^\/\/ CTX\/64 x ceil/,/^}/d' -e '/^inline void long_radix/,/{$/s/threadgroup //g' bench/nano_long41.metal; } > $out/kernels.h
clang++ -std=c++20 -O2 -Wno-unknown-pragmas -Wno-unknown-attributes -Wno-unused -Wno-deprecated-anon-enum-enum-conversion -I$out bench/nano_long41_cpu.cpp -o $out/cpu
jobs=();wait_all(){ local bad=0 j; for j in $jobs; do wait $j || bad=1; done; jobs=(); (( ! bad )) || exit 1; }
for k in {1..4}; do ( for (( s=k; s<=${NANO_LONG41_SEEDS:-24}; s+=4 )); do $out/cpu $s || exit 1; done ) & jobs+=$!; done
for t in old tree; do
    cp -R $out/$t $out/$t.fake
    ( cd $out/$t.fake
    sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
        -e 's/^        bootMark("plan");/        fakeReady();&/' -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);\
/' src/metal/nano.m
    grep -c 'fakeDevice()\|(void)reserveModel;\|fakeReady();' src/metal/nano.m | grep -qx 3
    clang -O2 -Wall -Wextra -DNANO_VHEAD_FAKE $native bench/nano_mtp_only_test.m $(make -s nano-mtp-sources) -o $out/$t.test ) & jobs+=$!
done
make -s nano-mtp-wire & jobs+=$!
( make -s nano-mtpbench && make -s nano ) & jobs+=$!
wait_all
python3 - $out/input <<'P'
import struct,sys
f=open(sys.argv[1],'wb')
for ids,n in ((range(4000,4040),20),(range(20000,25300),12),(range(4000,4040),12),(range(30000,33100),12)):
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,1,.005,1,1,0,64))
    for i in ids: f.write(struct.pack('<I',i|0x80000000))
P
run(){ local name=$1 test=$2; shift 2; env -i $base NANO_YIELD=3 "$@" TRACE=$out/$name.trace $out/$test.test $shards < $out/input > $out/$name.out 2> $out/$name.err & jobs+=$!; }
run old old
run off tree
run on tree NANO_LONG=1
run ab tree NANO_LONG=1 NANO_LONG_AB=1
failed=0; for j in $jobs; do wait $j || failed=1; done
(( failed )) && { tail -n 3 $out/*.err; exit 1; }
for n in off on ab; do cmp $out/old.out $out/$n.out; done
cmp $out/old.trace $out/off.trace
python3 bench/nano_long41_trace.py $out/old.trace $out/on.trace $out/ab.trace
[[ $(grep '^long mode' $out/ab.err | cut -d' ' -f3 | tr -d '\n') == 1011 ]] || { echo "A/B order"; exit 1; }
