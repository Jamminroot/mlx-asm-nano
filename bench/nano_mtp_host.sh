#!/bin/zsh
# Compare production NAS1 and its ObjC oracle on the same fake Metal device.
# No GPU commands or service changes. Requires the two target GGUFs and Preview.
set -eu -o pipefail
cd ${0:A:h}/..
out=$(mktemp -d "${TMPDIR:-/tmp}/nano-host.XXXXXX")
trap 'rm -rf "$out"' EXIT
mkdir -p "$out"/{src,bench}
cp -R src/metal "$out/src/"
cp src/*.h src/*.c "$out/src/"
cp bench/*.inc bench/nano_mtp_only_test.m "$out/bench/"
# Instrument only the assembly calls, not Foundation's own allocations.
cp -R src/aarch64 "$out/src/"
python3 - "$out" <<'PY'
import re,sys
from pathlib import Path
p=Path(sys.argv[1])
for f in (p/'src/aarch64').glob('nano_*.S'):
    f.write_text(re.sub(r'(\b(?:bl|b)\s+_)(objc_autoreleasePoolPush|objc_autoreleasePoolPop|objc_retain|objc_autorelease|objc_release|pread|read)\b',r'\1count_\2',f.read_text()))
f=p/'bench/nano_mtp_only_test.m'
s=f.read_text().replace('static FILE *trace;',r'''
static unsigned binds, pushes, pops, retains, autos, releases, reads;
#include <stdatomic.h>
static atomic_uint preads;
ssize_t count_pread(int fd,void *p,size_t n,off_t off){
    unsigned k=atomic_fetch_add(&preads,1);
    if(getenv("FAULT")){
        if(k==401){errno=EIO;return -1;}
        if(k==802)return 0;
        if(k%29==6){errno=EINTR;return -1;}
        if(k%7==2 && n>4096)n/=2;
    }
    return pread(fd,p,n,off);
}
extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *);
void *count_objc_autoreleasePoolPush(void){pushes++;return objc_autoreleasePoolPush();}
void count_objc_autoreleasePoolPop(void *p){pops++;objc_autoreleasePoolPop(p);}
id count_objc_retain(id x){retains++;return [x retain];}
id count_objc_autorelease(id x){autos++;return [x autorelease];}
void count_objc_release(id x){releases++;[x release];}
ssize_t count_read(int fd,void *p,size_t n){reads++;return read(fd,p,n);}
static FILE *trace;''')
s=s.replace('kernel=p;', 'binds++;kernel=p;').replace('if(trace) fclose(trace);',r'''
    require(pushes==pops,"unbalanced pools");
    fprintf(stderr,"pipeline=%u pools=%u/%u retain=%u autorelease=%u release=%u reads=%u\n",
            binds,pushes,pops,retains,autos,releases,reads);
    if(trace) fclose(trace);''')
s=s.replace('@implementation FakeEncoder\n',r'''
static unsigned layers;
static FakeBuffer *current,*pending;
static char *wanted,*nextInput;
static size_t bytes,nextBytes;
static const char *sourceName(FakeBuffer *b,NSUInteger off){
    FakeBuffer *orig=(id)sparsePack.steps[layers++].args[0].b;
    require(orig && orig->mapped && b!=current,"invalid staging slot");
    pending=b; nextInput=orig->contents;
    nextBytes=off+4096ul*768*512/32*17;
    return where(orig,off);
}
@implementation FakeEncoder
''').replace('i,where(bound[i],offsets[i])]','i,!i && [kernel->name isEqual:@"sp_tile_pack"]?sourceName(bound[i],offsets[i]):where(bound[i],offsets[i])]')
s=s.replace('    commands++;',r'''
    if(pending){
        require(!current,"overlapping sparse submissions");
        current=pending;pending=nil;wanted=nextInput;bytes=nextBytes;
        require(!memcmp(current->contents,wanted,bytes),"bad sparse payload");
    }
    commands++;''').replace('- (void)waitUntilCompleted { ','''- (void)waitUntilCompleted {
    if(current){require(!memcmp(current->contents,wanted,bytes),"early staging overwrite");current=nil;}
    ''')
f.write_text(s)
PY
sed -i '' -e 's/MTLCreateSystemDefaultDevice()/fakeDevice()/' \
    -e 's/^        reserveModel();/        (void)reserveModel;/' \
    -e 's/^        bootMark("plan");/        fakeReady();&/' \
    -e '1s/^/#import <Metal\/Metal.h>\
id<MTLDevice> fakeDevice(void);void fakeReady(void);\
/' "$out/src/metal/nano.m"
clang -O2 -Wall -Wextra -DNANO_MTP_BENCH -DNANO_MTP_EMBED -DNANO_NATIVE_MTP \
    -framework Foundation -framework Metal "$out/bench/nano_mtp_only_test.m" \
    $(make -s nano-mtp-sources | sed "s@src/aarch64@$out/src/aarch64@g") -o "$out/test"
python3 - "$out/input" <<'PY'
import struct,sys
f=open(sys.argv[1],'wb')
def request(ids,n,temp=1,k=0):
    f.write(struct.pack('<4sIIQffffII',b'NAS1',4*len(ids),n,7,temp,.005,1,1,k,64))
    for i in ids: f.write(struct.pack('<I', i|0x80000000))
def oracle(p):
    if p%160<70: return 2000+p%5
    h=p*2654435761&0xffffffff
    return 2000+(h^h>>15)%60000
p=list(range(4000,4040))
request(p,200)
request(p+[oracle(i) for i in range(41,241)]+[72234,150902],70)
request(list(range(70000,72048)),60,0)
request(list(range(20000,20610)),540,0.7,5)
request([42,43,44],3)
request(list(range(30000,38191)),33)
PY
model=$HOME/models/nemochonk-nano
export NANO_MTP_PATH=$model/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
export NANO_WIRE=1 NANO_MTP_ONLY=1 NANO_MTP_FORK=957 NANO_MTP_CACHE=1 NANO_MTP_AB=1
export NANO_ESC12=1 NANO_HISTORY_EXACT=1 NANO_SHORT_EXACT=1 NANO_UP2=1 NANO_TAP_NORM=1 NANO_PACK_AUTO=1 NANO_GATE12=1
export NANO_ROUTER16=1 NANO_MASKED=1 NANO_BYTE_UP=3 NANO_DOWN2=1 NANO_HEAD6=1 NANO_EXACT_CUT=1 NANO_LEAD=2
export NANO_TAIL=1 NANO_SPARSE=1 NANO_SCHEDULE=23 NANO_EARLY=1 NANO_TREE=1 NANO_SCREEN=1 NANO_PACK=1 NANO_AHEAD=1
export NANO_OPT_MISSES=2 NANO_FORK_SELECT=3 NANO_FORK_HIGH=128
unset NANO_DIRECT_DOWN FAULT
for mode in oracle asm ${=NANO_STAGE_TESTS:-}; do
    unset NANO_MTP_ORACLE
    if [[ $mode == oracle ]]; then export NANO_MTP_ORACLE=1; fi
    if [[ $mode == direct || $mode == fault ]]; then export NANO_DIRECT_DOWN=1; fi
    if [[ $mode == fault ]]; then export FAULT=1; fi
    TRACE="$out/$mode.trace" "$out/test" "$model"/unsloth-230bd63/*.gguf < "$out/input" > "$out/$mode.out" 2>"$out/$mode.err" || { cat "$out/$mode.err";exit 1; }
    cat "$out/$mode.err"
    if [[ $mode == direct || $mode == fault ]]; then
        want=28
        if [[ $mode == fault ]]; then want=26; fi
        grep -q "direct sparse reads $want/28" "$out/$mode.err"
        cmp "$out/oracle.trace" "$out/$mode.trace"
        cmp "$out/oracle.out" "$out/$mode.out"
    fi
done
cmp "$out"/{oracle,asm}.out
grep -q ' sp_tile_pack ' "$out/asm.trace"
grep -q ' mtp_fork_high2 ' "$out/asm.trace"
grep -q ' mtp_linear_hc ' "$out/asm.trace"
cmp "$out"/{oracle,asm}.trace || {
    python3 - "$out" <<'PY'
import sys
p=sys.argv[1]
for i,(a,b) in enumerate(zip(open(p+'/oracle.trace'),open(p+'/asm.trace'))):
    if a!=b:
        print(i,a,b)
        break
PY
    exit 1
}
wc -l "$out/asm.trace"
