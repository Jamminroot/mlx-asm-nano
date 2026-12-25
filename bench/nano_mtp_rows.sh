#!/bin/zsh
# nativeMtpRows (ARM64) against mtpEncodeRows. CPU only: a copy of the base
# commit with a fake Metal device, no GPU work and no model output.
# Every run works in a new directory under /tmp/nano-mtp-rows and keeps it.
set -eu -o pipefail
repo=${0:A:h}/..
mkdir -p /tmp/nano-mtp-rows
out=$(mktemp -d /tmp/nano-mtp-rows/run.XXXXXX)
print "work directory: $out"
mkdir $out/tree
cd $repo
git -c core.autocrlf=false archive ${NANO_MTP_ROWS_BASE:-5690813} src bench Makefile | tar -x -C $out/tree
cp src/aarch64/nano_mtp_rows.S $out/tree/src/aarch64/
cp src/metal/nano_mtp_rows.inc $out/tree/src/metal/
cp bench/nano_mtp_rows* $out/tree/bench/
[[ -n ${NANO_MTP_ROWS_ASM:-} ]] && cp $NANO_MTP_ROWS_ASM $out/tree/src/aarch64/nano_mtp_rows.S
[[ -n ${NANO_MTP_ROWS_INC:-} ]] && cp $NANO_MTP_ROWS_INC $out/tree/src/metal/nano_mtp_rows.inc
cd $out/tree
# The integration under test: include after nano_mtp.inc.
sed -i '' -e 's|^#include "../../bench/nano_mtp.inc"|&\
#include "nano_mtp_rows.inc"|' src/metal/nano.m
grep -c '^#include "nano_mtp_rows.inc"' src/metal/nano.m | grep -qx 1
asm=(${(f)"$(make -s nano-asm-sources | tr ' ' '\n')"} src/aarch64/nano_mtp_rows.S)
cp -R $out/tree $out/fake
warn=(-Wall -Wextra -Wno-unused-function)
libs=(-framework Foundation -framework Metal)
jobs=()
if [[ -z ${NANO_MTP_ROWS_QUICK:-} ]]; then # the real worker in each build mode
    clang -O3 $warn -DNANO_MTP_BENCH -DNANO_MTP_EMBED $libs src/metal/nano.m $asm -o $out/worker-wire & jobs+=$!
    clang -O3 $warn -DNANO_MTP_BENCH $libs src/metal/nano.m $asm -o $out/worker-bench & jobs+=$!
    clang -O1 $warn -DNANO_MTP_BENCH -DNANO_DISPATCH_REFERENCE -c src/metal/nano.m -o $out/reference.o & jobs+=$!
fi
# Test copy: fake device, no worker lock or free-memory wait, switchable callers,
# target tokens that also use the high IDs.
cd $out/fake
sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' -e 's/^        reserveModel();/        (void)reserveModel;/' \
    -e 's/^        char \*line=NULL; size_t cap=0; ssize_t len;/        fakeReady();rowsStart();&/' \
    -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);void rowsStart(void);void rowsCall(id<MTLComputeCommandEncoder>,unsigned,int);\
/' src/metal/nano.m
grep -c 'fakeDevice()\|(void)reserveModel;\|fakeReady();rowsStart();' src/metal/nano.m | grep -qx 3
sed -i '' -e '/^static void mtpEncodeRows/!s/mtpEncodeRows(enc,/rowsCall(enc,/' bench/nano_mtp.inc
grep -c 'rowsCall(enc,' bench/nano_mtp.inc | grep -qx 3
sed -i '' -e 's/h%60000/h%200000/' bench/nano_mtp_only_test.m
grep -q 'h%200000' bench/nano_mtp_only_test.m
clang -O2 $warn -Wno-unused-variable -DNANO_MTP_BENCH $libs bench/nano_mtp_rows_test.m $asm -o $out/test & jobs+=$!
for job in $jobs; do wait $job; done
model=$HOME/models/nemochonk-nano
shards=($model/unsloth-230bd63/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-0000{1,2}-of-00002.gguf)
base=(HOME=$HOME NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
      NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2 NANO_TAIL=1 NANO_SPARSE=1
      NANO_SCHEDULE=23 NANO_EARLY=1 NANO_CTX8=1 NANO_GQA=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
      NANO_MTP_AB=1 NANO_MTP_ONLY=1 NANO_MTP_CACHE=1 NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf)
$HOME/.omlx-venv/bin/python - $out <<'P'
import json,sys
def ids(n,s): return [2000+(i*7919+s*104729)%200000 for i in range(n)]
# plain fork, CDF, CDF with 128 and 256 recent IDs
for mode in (957,4029,12221,20413):
    rows=[]
    def req(parts,limit,**k):
        rows.append(dict(dict(parts=parts,limit=limit,experiment=mode,temperature=1,min_p=.005,top_p=1,repeat_penalty=1,top_k=0,repeat_last_n=64,seed=7),**k))
    req(ids(40,1),200)
    req(ids(700,2),120,temperature=0)
    req(ids(300,3),60,top_k=5)
    req(ids(2030,4),90)           # crosses the sparse index boundary
    req(ids(2030,4)+ids(50,5),40) # the same prefix again
    open(f'{sys.argv[1]}/{mode}.requests','w').write(''.join(json.dumps(r)+'\n' for r in rows))
P
jobs=()
parts=${NANO_MTP_ROWS_PARTS:-4}
for i in {0..$((parts-1))}; do env -i $base PART=$i/$parts nice $out/test $shards > $out/part-$i.out 2> $out/part-$i.err & jobs+=$!; done
if [[ -z ${NANO_MTP_ROWS_QUICK:-} ]]; then
    for mode in 957 4029 12221 20413; do for kind in c native; do
        env -i $base MTP_ROWS=$kind TRACE=$out/$mode-$kind.trace nice $out/test $shards < $out/$mode.requests > $out/$mode-$kind.out 2> $out/$mode-$kind.err & jobs+=$!
    done; done
fi
failed=0
for job in $jobs; do wait $job || failed=1; done
cat $out/part-*.out
(( failed )) && { tail -n 3 $out/*.err; exit 1; }
[[ -n ${NANO_MTP_ROWS_QUICK:-} ]] && exit
for mode in 957 4029 12221 20413; do
    cmp $out/$mode-c.trace $out/$mode-native.trace; cmp $out/$mode-c.out $out/$mode-native.out
    print "mode $mode: $(wc -l < $out/$mode-c.trace | tr -d ' ') trace lines identical, $(grep -c 'mtp_fork_high1' $out/$mode-c.trace || true) forks with high IDs; $(grep -h 'row encoder' $out/$mode-native.err)"
done
env -i $base PART=time $out/test $shards 2> /dev/null
