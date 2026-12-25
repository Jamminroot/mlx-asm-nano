#!/bin/zsh
# NANO_YIELD: wide, forked or deep four-row MTP tree, chosen in every cycle.
#   check    CPU: kernels on the emulator, ARM64 encoder against C, whole NAS1
#            requests on a fake Metal device; takes the GPU lock while it runs
#   compile  Metal pipelines, no GPU commands
#   build    patched production worker, prints its path
#   ab       GPU: stop service first; NAS1 ABBA/BAAB [--limit 513]
# Works on an archive of the base commit, never on the work tree.
set -eu -o pipefail
repo=${0:A:h}/..
cd $repo
what=${1:-check}; shift || true
[[ $what == (check|compile|build|ab) ]] || { sed -n '2,10p' $repo/bench/nano_yield957.sh; exit 2; }
out=${NANO_YIELD_OUT:-$(mktemp -d /tmp/nano-yield957.XXXXXX)}
mkdir -p $out/{old,tree}
for t in old tree; do git -c core.autocrlf=false archive ${NANO_YIELD_BASE:-ffbfb61} src bench tools Makefile | tar -x -C $out/$t; done
cp bench/nano_yield957* $out/tree/bench/
[[ -n ${NANO_YIELD_METAL:-} ]] && cp $NANO_YIELD_METAL $out/tree/bench/nano_yield957.metal
[[ -n ${NANO_YIELD_INC:-} ]] && cp $NANO_YIELD_INC $out/tree/bench/nano_yield957.inc
patch -s -p1 -d $out/tree < bench/nano_yield957.patch
[[ -n ${NANO_YIELD_ASM:-} ]] && cp $NANO_YIELD_ASM $out/tree/src/aarch64/nano_mtp_rows.S
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_SHORT_HEAD=1 NANO_CTX8=1 NANO_BODY8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_ONLY=1 NANO_MTP_AB=1 NANO_MTP_CACHE=1 NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 NANO_FORK_HIGH=128
      NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
wire=(NANO_WIRE=1 NANO_MTP_FORK=957)
python=$HOME/.omlx-venv/bin/python
libs=(-framework Foundation -framework Metal)
warn=(-Wall -Wextra)
native=(-DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP)
cd $out/tree
if [[ $what == compile ]]; then
    clang -O1 $warn -Wno-unused-function $native $libs bench/nano_yield957_compile.m $(make -s nano-mtp-sources) -o $out/compile
    env -i $base $out/compile mtp_tile_stats mtp_yield1 mtp_yield2 mtp_yield3
    exit
fi
if [[ $what == (build|ab) ]]; then
    make -s nano-mtp-wire
    if [[ $what == ab ]]; then
        exec env -i PATH=$PATH $base $wire NANO_DIRECT_DOWN=1 NANO_VHEAD=1 \
            $python -B bench/nano_yield957_ab.py $out/tree/build/nano-mtp-wire $out $shards -- "$@"
    fi
    echo $out/tree/build/nano-mtp-wire
    exit
fi
lock=/tmp/qwen4-gpu.lock
if [[ -z ${NANO_YIELD_LOCKED:-} ]]; then
    mkdir $lock || { echo "GPU lock is taken"; exit 1; }
    trap 'rmdir $lock' EXIT
fi
# 1. Kernels. No contraction: decisions are compared with the same rounding.
sed '/^\/\/ Metal as C++\./,$d' bench/nano_opt_down_cpu.cpp > $out/emulator.h
{ cat bench/nano_fork_select.metal; sed -n '/^inline void mtp_high_top3/,/^\/\/ Pass 1 (root/p' bench/nano_fork_high.metal
  sed -n '/^kernel void tree_accept/,/^}/p' src/metal/nano_draft.metal
  sed -e 's/all(t!=id.xyz)/distinct(t,id)/' -e 's/float4 m=-INFINITY/float4 m=float4(-INFINITY)/' -e 's/id=262144u;/id=uint4(262144u);/' \
      -e 's/float4 cdf=0.f,p=0.f/float4 cdf=float4(0.f),p=float4(0.f)/' bench/nano_yield957.metal; } > $out/kernels.h
clang++ -std=c++20 -O2 -ffp-contract=off -Wno-unknown-attributes -Wno-unused -I$out bench/nano_yield957_cpu.cpp -o $out/cpu
jobs=()
for seed in {1..${NANO_YIELD_SEEDS:-6}}; do $out/cpu $seed & jobs+=$!; done
wait_all(){ local bad=0 j; for j in $jobs; do wait $j || bad=1; done; jobs=(); (( ! bad )) || exit 1; }
[[ -n ${NANO_YIELD_KERNELS:-} ]] && { wait_all; exit; }
# 2. ARM64 row encoder against C: every message, register, count and word.
cp -R $out/tree $out/rows
( cd $out/rows
sed -i '' -e 's|^#include "../../bench/nano_mtp.inc"|&\
#include "nano_mtp_rows.inc"|' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
    -e 's/^        char \*line=NULL; size_t cap=0; ssize_t len;/        fakeReady();rowsStart();&/' \
    -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);void rowsStart(void);void rowsCall(id<MTLComputeCommandEncoder>,unsigned,int);\
/' src/metal/nano.m
grep -c 'fakeDevice()\|(void)reserveModel;\|fakeReady();rowsStart();' src/metal/nano.m | grep -qx 3
sed -i '' -e '/^static void mtpEncodeRows/!s/mtpEncodeRows(enc,/rowsCall(enc,/' bench/nano_mtp.inc
clang -O2 $warn -Wno-unused-variable -DNANO_MTP_BENCH $libs bench/nano_mtp_rows_test.m $(make -s nano-asm-sources) src/aarch64/nano_mtp_rows.S -o $out/rowtest ) & jobs+=$!
# 3. The production request loop on a fake device; NANO_MTP_ORACLE is the C loop.
for t in old tree; do
    cp -R $out/$t $out/$t.fake
    ( cd $out/$t.fake
    sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
        -e 's/^        bootMark("plan");/        fakeReady();&/' -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);\
/' src/metal/nano.m
    grep -c 'fakeDevice()\|(void)reserveModel;\|fakeReady();' src/metal/nano.m | grep -qx 3
    clang -O2 $warn -DNANO_VHEAD_FAKE $native $libs bench/nano_mtp_only_test.m $(make -s nano-mtp-sources) -o $out/$t.test ) & jobs+=$!
done
# The other build modes must still link.
make -s nano-mtp-wire & jobs+=$!
( make -s nano-mtpbench && make -s nano ) & jobs+=$!
wait_all
for i in 0 1 2 3; do env -i $base NANO_YIELD=3 PART=$i/4 $out/rowtest $shards > $out/part-$i.out 2> $out/part-$i.err & jobs+=$!; done
$python - $out/input <<'P'
import struct,sys
f=open(sys.argv[1],'wb')
def request(ids,n,temp=1,k=0):
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,temp,.005,1,1,k,64))
    for i in ids: f.write(struct.pack('<I',i|0x80000000))
def oracle(p):
    if p%160<70: return 2000+p%5
    h=p*2654435761&0xffffffff
    return 2000+(h^h>>15)%60000
p=list(range(4000,4040))
request(p,150)
request(p+[oracle(i) for i in range(41,191)]+[72234,150902],70)
request(list(range(20000,20610)),60,0)
request(list(range(30000,32040)),40,0.7,5)
request([42,43,44],3)
P
run(){ local name=$1 test=$2; shift 2; env -i $base $wire "$@" TRACE=$out/$name.trace $out/$test.test $shards < $out/input > $out/$name.out 2> $out/$name.err & jobs+=$!; }
run old old
run off tree
run zero tree NANO_YIELD=0
run on tree NANO_YIELD=3 NANO_YIELD_LOG=1
run oracle tree NANO_YIELD=3 NANO_YIELD_LOG=1 NANO_MTP_ORACLE=1
run ab tree NANO_YIELD=3 NANO_YIELD_AB=1
failed=0; for j in $jobs; do wait $j || failed=1; done
cat $out/part-*.out
(( failed )) && { tail -n 3 $out/*.err; exit 1; }
cmp $out/old.trace $out/off.trace; cmp $out/old.trace $out/zero.trace; cmp $out/oracle.trace $out/on.trace
for n in off zero on oracle ab; do cmp $out/old.out $out/$n.out; done
cmp <(grep '^yield mode' $out/on.err) <(grep '^yield mode' $out/oracle.err)
[[ $(grep '^yield mode' $out/ab.err | cut -d' ' -f3 | tr -d '\n') == 30330 ]]
grep -q '^third mtp_yield3 ' $out/on.trace
print "off: $(wc -l < $out/old.trace | tr -d ' ') trace lines as before; on: $(wc -l < $out/on.trace | tr -d ' ') lines, ARM64 = C, $(grep -c '^third mtp_yield3 ' $out/on.trace) shaped cycles; replies equal"
grep '^yield mode' $out/ab.err
