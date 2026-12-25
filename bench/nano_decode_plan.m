// nano_decode_plan.S vs the C planDecode of nano.m, on the worker's real
// graphs built on a fake Metal device. CPU only. nano.m is compiled with
// NANO_DISPATCH_REFERENCE, which keeps the C version after the ASM is wired in.
// Both write scheduled[]; steps, errors and lazily created pipelines and
// buffers must match, also for damaged graphs and spans.
// See nano_decode_plan.sh.
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#import <Foundation/Foundation.h>
static jmp_buf trap;
static int armed;
static char message[256];
static int report(FILE *f,const char *format,...) __attribute__((format(printf,2,3)));
static int report(FILE *f,const char *format,...){
    va_list a;va_start(a,format);
    int n=armed?vsnprintf(message,sizeof message,format,a):vfprintf(f,format,a);
    va_end(a);
    return n;
}
__attribute__((noreturn)) static void leave(int code){
    if(armed) longjmp(trap,1);
    exit(code);
}
#define main unusedMain
#define fprintf report
#define exit leave
#include "../src/metal/nano.m"
#undef main
#undef fprintf
#undef exit

static uint64_t rng=88172645463325252ULL;
static unsigned rnd(unsigned n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (unsigned)(rng>>32)%n; }
#define CLOBBER() __asm__ volatile( \
    ".irp r,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17\nmov x\\r,#-1\n.endr\n" \
    ".irp r,0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\nfmov d\\r,x1\n.endr\n" \
    :::"x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17", \
    "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26", \
    "v27","v28","v29","v30","v31","cc")
static id clobberPipeline(NSString *name){ id p=resolvePipeline(name);CLOBBER();return p; }
static Ref clobberBuf(size_t n){ Ref r=buf(n);CLOBBER();__asm__ volatile("mov x0,#-1":::"x0");return r; }
#define NANO_PLAN_NAME planASM
#undef pipelineFor
#define pipelineFor clobberPipeline
#define buf clobberBuf
#define nano_decode_plan planObserved
#include NANO_PLAN_INC
#undef nano_decode_plan
#undef buf

// Dirty upper halves, known callee-saved registers and a stale stack.
int planRegisters(const void *,const Graph *,unsigned,unsigned,uint64_t *changed);
__asm__(".text\n.p2align 2\n_planRegisters:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x4,[sp,#160]\n"
    "orr x2,x2,#0xffffffff00000000\norr x3,x3,#0xffffffff00000000\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "sub x9,sp,#4,lsl #12\nmov x10,#16\nmov x11,#-1\n1:\nstp x10,x11,[x9],#16\ncmp sp,x9\nb.hi 1b\n"
    "bl _nano_decode_plan\nmov x1,#0\nmov x2,sp\ncmp x2,x29\ncinc x1,x1,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x1,x1,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x1,x1,ne\n.endr\n"
    "mov sp,x29\nldr x3,[sp,#160]\nstr x1,[x3]\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");
static uint64_t changed;
int planObserved(const NanoDecodePlanner *p,const Graph *g,unsigned verifier,unsigned flags){
    return planRegisters(p,g,verifier,flags,&changed);
}

// Everything created while planning, in order.
static struct { uint64_t what[64];unsigned n; } made;
static NSMutableDictionary *functions;
static id lastBuffer;
static void note(uint64_t x){ if(made.n<64) made.what[made.n++]=x; }
@interface FakeObject : NSObject { @public NSUInteger length;void *contents; } @end
@implementation FakeObject // device, library, function, pipeline and buffer
- (FakeObject *)buffer:(NSUInteger)n at:(void *)p { FakeObject *b=[FakeObject new];b->length=n;b->contents=p;lastBuffer=b;note(n);return b; }
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    (void)o; // tens of GiB, touched only where nano.m writes
    void *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
    require(p!=MAP_FAILED,"mmap");
    return [self buffer:n at:p];
}
- (id)newBufferWithBytes:(const void *)p length:(NSUInteger)n options:(NSUInteger)o { (void)o;return [self buffer:n at:(void *)p]; }
- (id)newBufferWithBytesNoCopy:(void *)p length:(NSUInteger)n options:(NSUInteger)o deallocator:(id)d { (void)o;(void)d;return [self buffer:n at:p]; }
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e { (void)s;(void)o;(void)e;return [self retain]; }
- (id)newFunctionWithName:(NSString *)name { // one object per name, so both planners see the same pipelines
    if(!functions[name]) functions[name]=[[FakeObject new] autorelease];
    note((uint64_t)functions[name]);
    return [functions[name] retain];
}
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(NSUInteger)o reflection:(void *)r error:(NSError **)e {
    (void)o;(void)r;(void)e;return [(id)d.computeFunction retain];
}
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)length { return length; }
- (void *)contents { return contents; }
@end

static const unsigned shapes[]={3072,1536,1536,3072,24,24,3072,72,72};
static NSDictionary *startup;
static Graph trial,before,result,background;
static id referenceConfig;
static const char *what="";
static unsigned verifierNow;
static unsigned long long cases,rejected[7],fused,packed,waved;
static void check(int ok,const char *msg){
    if(ok) return;
    fprintf(stderr,"nano_decode_plan: %s (%s, verifier %u, schedule %u, last message %s)\n",msg,what,verifierNow,schedule,message);
    exit(1);
}
// A failed check leaves its text in message.
static void attempt(void (*plan)(Graph *,unsigned),unsigned v,size_t bytes){
    memcpy(scheduled[v].steps,background.steps,bytes);
    scheduled[v].n=12345;
    [pipelines setDictionary:startup];
    made.n=0;message[0]=0;
    armed=1;
    if(!setjmp(trap)) plan(&trial,v);
    armed=0;
}
static void compare(unsigned v,int whole){
    verifierNow=v;
    size_t bytes=whole?sizeof trial.steps:MIN((size_t)trial.n+64,2048)*sizeof(Step);
    char wanted[sizeof message];
    __typeof__(made) created;
    NSDictionary *resolved;
    @autoreleasepool {
        attempt(planDecode,v,bytes);
        memcpy(wanted,message,sizeof wanted);
        created=made;
        // C keeps its shape table in a function static: seen only once.
        int first=0;
        for(unsigned i=0;i<made.n;i++) first|=made.what[i]==36;
        if(first){ check(!referenceConfig,"C allocated twice");referenceConfig=lastBuffer; }
        resolved=[[pipelines copy] autorelease];
        memcpy(&result,&scheduled[v],bytes);result.n=scheduled[v].n;
        LayerSpan kept[2][40];memcpy(kept,spans,sizeof kept);
        memcpy(before.steps,trial.steps,bytes);
        if(first) fusedGateConfig=(Ref){0};
        Graph *other=&scheduled[!v];unsigned otherN=other->n;
        attempt(planASM,v,bytes);
        check(!changed,"callee-saved register changed");
        check(!strcmp(wanted,message),"different error");
        check(created.n==made.n && !memcmp(created.what,made.what,made.n*8),"different objects created");
        check([resolved isEqual:pipelines],"different pipelines");
        check(!memcmp(kept,spans,sizeof kept) && !memcmp(before.steps,trial.steps,bytes) && other->n==otherN,"input changed");
    }
    cases++;
    if(*wanted){
        const char *names[]={"","nano: QKV schedule\n","nano: index schedule\n","nano: gate schedule\n","nano: MoE input schedule\n",
            "nano: decode branch sizes\n","nano: router schedule\n"};
        unsigned e=1;
        while(e<7 && strcmp(wanted,names[e])) e++;
        check(e<7,"unknown error");
        rejected[e]++;
        return;
    }
    if(fusedGateConfig.b) check(!memcmp([fusedGateConfig.b contents],shapes,36) && fusedGateConfig.b!=(Buffer)referenceConfig,"shape table");
    for(unsigned i=0;i<trial.n;i++){
        Step *s=result.steps+i;
        if(referenceConfig && s->args[0].b==(Buffer)referenceConfig){ s->args[0].b=fusedGateConfig.b;fused++; }
        else if(s->pipeline && s->pipeline==pipelines[@"packed_gates4"]) packed++;
        waved+=s->parallel;
    }
    const Step *a=result.steps,*b=scheduled[v].steps;
    if(memcmp(a,b,bytes) || result.n!=scheduled[v].n){
        unsigned i=0;
        while(!memcmp(a+i,b+i,sizeof(Step))) i++;
        fprintf(stderr,"first difference at step %u: threads %u/%u, parallel %u/%u\n",i,a[i].threads,b[i].threads,a[i].parallel,b[i].parallel);
        check(0,"schedules differ");
    }
}
static void damage(unsigned v,const Graph *g){
    LayerSpan *h=&spans[v][rnd(40)];
    const unsigned starts[]={h->qkv,h->qkv+3,h->route,h->qkv-2};
    unsigned at=starts[rnd(4)]+rnd(6);
    if(!at || at>=g->n) at=1+rnd(g->n-1);
    Step *s=&trial.steps[at],*o=&trial.steps[rnd(3)?at-1+rnd(3):rnd(g->n)];
    unsigned *field=&((unsigned *)h)[rnd(4)];
    switch(rnd(14)){
    case 0: s->pipeline=o->pipeline;break;
    case 1: s->pipeline=nil;break;
    case 2: s->n=rnd(9);break;
    case 3: s->args[2+rnd(2)].b=o->args[rnd(4)].b;break;
    case 4: s->args[3].off=rnd(2)?o->args[3].off:((size_t)rnd(3)<<32)+rnd(3);break;
    case 5: s->threads=rnd(3)?o->threads:s->threads+32;break;
    case 6: s->args[1].b=o->args[rnd(3)].b;break;
    case 7: s->parallel=1;s->skipShort=rnd(2);break;
    case 8: s->threads=0;break;
    case 9: h->rec=h->rec?0:1+rnd(9);break;
    case 10: h->moe=h->moe?0:1+rnd(9);break;
    case 12: s->pipeline=pipelines[decodePlanner.known[rnd(13)]];break;
    case 13: s->group=64;break;
    case 11: *field+=rnd(5)-2;break;
    }
    if(rnd(4)==0){ // branch sizes around their limits
        const int sizes[]={3,4,24,25};
        if(rnd(2)){ h->shared=h->route+sizes[rnd(4)];if(rnd(2)) h->finish=MAX(h->finish,h->shared); }
        else if(rnd(3)==0){ h->route=h->qkv-rnd(2);h->shared=h->route+10; }
        else if(rnd(2)) h->finish=h->qkv+46+rnd(4);
        else h->finish=h->shared-rnd(2);
    }
    for(unsigned l=0;l<40;l++){ // C itself does not check these
        LayerSpan *q=&spans[v][l];
        q->qkv=MIN(MAX(q->qkv,2u),g->n);
        q->route=MIN(q->route,g->n);q->shared=MIN(q->shared,g->n+40);q->finish=MIN(q->finish,g->n+60);
    }
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==5,"usage: test shard1 shard2 label rounds");
        // As main(), up to the planning, without the device checks.
        functions=[NSMutableDictionary new];
        openNano(argv);
        gpu=(id)[FakeObject new];
        compile(0);
        dualSpan=getenv("NANO_DOWN2")!=NULL;
        if(getenv("NANO_BYTE_UP")) byteUp=atoi(getenv("NANO_BYTE_UP"));
        draftPath=getenv("NANO_DFLASH");
        treeEnabled=draftPath && getenv("NANO_TREE");
        build();
        startup=[pipelines copy];
        rng^=strlen(argv[3])*0x9e3779b97f4a7c15ULL;
        for(size_t i=0;i<sizeof background.steps/8;i++) ((uint64_t *)background.steps)[i]=((uint64_t)rnd(~0u)<<32)|rnd(~0u);
        LayerSpan original[2][40];memcpy(original,spans,sizeof spans);
        for(unsigned round=0;round<2;round++) for(unsigned v=0;v<(draftPath?2u:1u);v++){
            const Graph *g=v?&verify:&single;
            memcpy(&trial,g,sizeof trial);
            what="intact";
            for(schedule=0;schedule<32;schedule++){ // a refused fusion must not allocate
                if(v && !round && (schedule&FUSE_GATES) && !referenceConfig){
                    for(unsigned l=0;l<40;l++) if(spans[1][l].rec){ trial.steps[spans[1][l].qkv+3].threads++;compare(v,1);trial.steps[spans[1][l].qkv+3].threads--;break; }
                    check(!referenceConfig && !fusedGateConfig.b,"allocation before the gate check");
                }
                compare(v,1);
                check(!message[0],"intact graph refused");
            }
        }
        unsigned long long clean=cases;
        what="damaged";
        const unsigned rounds=atoi(argv[4]);
        for(unsigned v=0;v<(draftPath?2u:1u);v++){
            const Graph *g=v?&verify:&single;
            for(unsigned i=0;i<rounds;i++){
                memcpy(trial.steps,g->steps,(g->n+64)*sizeof(Step));trial.n=g->n;
                memcpy(spans,original,sizeof spans);
                schedule=rnd(32);
                for(unsigned k=1+rnd(2);k;k--) damage(v,g);
                compare(v,0);
            }
        }
        memcpy(spans,original,sizeof spans);
        // C would index step -1 here; the ASM refuses.
        for(unsigned l=0;l<40;l++) if(spans[0][l].moe){
            memcpy(&trial,&single,sizeof trial);
            memcpy(trial.steps+1,trial.steps+spans[0][l].qkv,3*sizeof(Step));
            schedule=WAVES;spans[0][0]=spans[0][l];spans[0][0].qkv=1;
            attempt(planASM,0,sizeof trial.steps);
            check(!strcmp(message,"nano: MoE input schedule\n"),"layer without inputs accepted");
            break;
        }
        memcpy(spans,original,sizeof spans);
        for(unsigned e=1;e<7;e++) check(rejected[e] || (e==3 && !draftPath),"an error was never reached");
        check(waved && (!draftPath || fused || packed),"a branch was never reached");
        printf("%-8s steps %u/%u: %llu intact and %llu damaged plans identical (refused %llu %llu %llu %llu %llu %llu; fused %llu, packed %llu)\n",
               argv[3],single.n,verify.n,clean,cases-clean,rejected[1],rejected[2],rejected[3],rejected[4],rejected[5],rejected[6],fused,packed);
    }
    return 0;
}
