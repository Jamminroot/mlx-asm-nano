#!/bin/zsh
# Build a private, per-request A/B worker with both verifier screens.
set -eu -o pipefail
cd ${0:A:h}/..
out=$(mktemp -d "$TMPDIR/nano-vpair.XXXXXX")
trap 'rm -rf "$out"' EXIT
git -c core.autocrlf=false archive 6e75323 src bench Makefile | tar -xf - -C "$out"
cp bench/nano_vhead.{patch,inc,metal} "$out/bench/"
(
cd "$out"
patch -s -p1 < bench/nano_vhead.patch
sed -i '' '/bl _nano_generate/i\
    bl _vpSelect\
    mov x0,x19
' src/aarch64/nano_serve.S
sed -i '' '/#include "..\/..\/bench\/nano_vhead.inc"/i\
static Graph vpOriginal;
/        initVhead();/a\
        require(screen4.steps[0].pipeline!=vpOriginal.steps[0].pipeline,"vhead not enabled");
/        initVhead();/i\
        vpOriginal=screen4;
' src/metal/nano.m
cat >> src/metal/nano.m <<'EOF'

static unsigned vpPhase,vpIndex,vpMode;
static void vpBind(unsigned mode){
    Graph *g=mode?&screen4:&vpOriginal;
    treeRanges[2].filter=g->steps;
    treeRanges[2].filterEnd=g->steps+g->n;
}
void vpStart(void){
    vpMode=vpPhase^((0x96u>>(vpIndex++&7))&1);
    vpBind(vpMode);
}
void vpTime(id<MTLCommandBuffer> cmd){
    fprintf(stderr,"gpu %u %.9f %.9f\n",vpMode,cmd.GPUStartTime,cmd.GPUEndTime);
}
void vpSelect(void){
    FILE *f=fopen("vp.mode","r");
    require(f!=NULL,"vp.mode");
    unsigned m=fgetc(f)-'0';
    fclose(f);
    require(m<2,"bad mode");
    vpPhase=m;vpIndex=0;
    Graph *g=m?&screen4:&vpOriginal;
    vpBind(m);
    nano_runtime.plans[3].range.filter=g->steps;
    nano_runtime.plans[3].range.filterEnd=g->steps+g->n;
    fprintf(stderr,"vp %u %u\n",m,g->n);
}
EOF
if [[ ${VP_TIMES:-0} == 1 ]]; then
    sed -i '' '/Ltree_cycle:/a\
    bl _vpStart
/b.hi Ltree_check/a\
    mov x0,x26\
    bl _vpTime
' src/aarch64/nano_tree.S
fi
make -s nano-mtp-wire
)
tag=vp40arith
if [[ ${VP_TIMES:-0} == 1 ]]; then tag=vp40times; fi
mkdir -p "build/$tag/bench"
cp "$out/bench/nano_vhead.metal" "build/$tag/bench/"
cp "$out/build/nano-mtp-wire" "build/$tag/worker"
