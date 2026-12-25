#!/bin/zsh
# Build a private native MTP worker with per-request CPU scheduling controls.
set -eu -o pipefail
cd ${0:A:h}/..
out=$(mktemp -d "$TMPDIR/nano-pu.XXXXXX")
trap 'rm -rf "$out"' EXIT
git -c core.autocrlf=false archive HEAD src bench Makefile | tar -xf - -C "$out"
(
cd "$out"
sed -i '' '/bl _nano_generate/i\
    bl _pu_select\
    mov x0,x19
' src/aarch64/nano_serve.S
if [[ ${PU_PROFILE:-0} == 1 ]]; then
    sed -i '' '/add x20,sp,#96/a\
    mov x25,x28
/b.hi Ltree_check/a\
    mov x0,x20\
    mov x1,x25\
    bl _pu_times
' src/aarch64/nano_tree.S
fi
cat >> src/metal/nano.m <<'EOF'

#include <pthread/qos.h>
void pu_times(id<MTLCommandBuffer> *p,id<MTLCommandBuffer> *end){
    require(end-p==2,"expected one split cycle");
    double a=p[0].GPUStartTime,b=p[0].GPUEndTime,c=p[1].GPUStartTime,d=p[1].GPUEndTime;
    require(a>0 && b>a && d>c,"invalid Metal timestamp");
    fprintf(stderr,"cycle %.9f %.9f %.9f %.9f\n",a,b,c,d);
}
void pu_select(void *state){
    static qos_class_t normal;
    static int priority;
    if(!normal) normal=qos_class_self();
    FILE *f=fopen("pu.mode","r");
    require(f!=NULL,"pu.mode");
    int mode=fgetc(f)-'0';
    fclose(f);
    require((unsigned)mode<4,"bad PU mode");
    if(priority!=(mode>>1)){
        priority=mode>>1;
        require(!pthread_set_qos_class_self_np(priority?QOS_CLASS_USER_INITIATED:normal,0),"CPU QoS");
    }
    unsigned *flags=(unsigned *)((char *)state+136);
    *flags=(*flags&~1u)|(mode&1);
    fprintf(stderr,"PU %d flags %u qos %u\n",mode,*flags,qos_class_self());
}
EOF
make -s nano-mtp-wire
)
if [[ ${PU_PROFILE:-0} == 1 ]]; then
    cp "$out/build/nano-mtp-wire" build/nano-pu-profile
else
    cp "$out/build/nano-mtp-wire" build/nano-pu
fi
