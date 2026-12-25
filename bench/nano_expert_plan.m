// nano_expert_plan.S vs the C buildExperts of nano.m: real GGUF tensors, fake
// Metal device, CPU only. nano.m is compiled with NANO_DISPATCH_REFERENCE,
// which keeps the C version. Both append to the same random graphs with random
// bindings and startup flags; steps, exact ranges, errors and everything
// created (order, sizes, contents) must match, also with failing allocations.
// See nano_expert_plan.sh.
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
// Callees may overwrite caller-saved registers and by-value arguments.
#define SPOIL(r) (*(volatile Ref *)&(r)=(Ref){(Buffer)(uintptr_t)-1,~0ull,~0ull})
static id clobberPipeline(NSString *name){ id p=resolvePipeline(name);CLOBBER();return p; }
static void clobberRoute(Ref x,Ref y){ routeProjection(x,y);SPOIL(x);SPOIL(y);CLOBBER(); }
static void clobberMatrix(const char *name,Ref x,Ref y,unsigned k,unsigned n){ mv(name,x,y,k,n);SPOIL(x);SPOIL(y);CLOBBER();__asm__ volatile("mov x0,#-1":::"x0"); }
static Ref clobberWeight(const char *name,unsigned type,size_t k,size_t n,size_t e){ Ref r=weight(name,type,k,n,e);CLOBBER();return r; }
static Ref clobberBuf(size_t n){ Ref r=buf(n);CLOBBER();return r; }
static void clobberFanout(NSString *name,unsigned threads,unsigned group,Ref *args,unsigned n,unsigned kind,unsigned mode){
    const char *names[]={"reduce10","","expert_up","expert_down","","","select10"};
    require(kind<7 && [name isEqual:@(names[kind])],"wrong fan-out kind"); // the reference ignores it
    fanout(name,threads,group,args,n,kind,mode);CLOBBER();
}
#undef pipelineFor
#define pipelineFor clobberPipeline
#define routeProjection clobberRoute
#define mv clobberMatrix
#define weight clobberWeight
#define buf clobberBuf
#define fanout clobberFanout
#define NANO_EXPERT_NAME expertsASM
#define nano_expert_plan expertsObserved
#include NANO_PLAN_INC
#undef nano_expert_plan
#undef fanout
#undef buf
#undef weight
#undef mv
#undef routeProjection

// Dirty upper halves, known callee-saved registers and a stale stack.
int planRegisters(const void *,const void *,const void *,const void *,uint64_t flags,uint64_t *changed);
__asm__(".text\n.p2align 2\n_planRegisters:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x5,[sp,#160]\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "sub x9,sp,#2048\nmov x10,#1\nmov x11,#1\n1:\nstp x10,x11,[x9],#16\ncmp sp,x9\nb.hi 1b\n"
    "bl _nano_expert_plan\nmov x1,#0\nmov x2,sp\ncmp x2,x29\ncinc x1,x1,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x1,x1,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x1,x1,ne\n.endr\n"
    "mov sp,x29\nldr x3,[sp,#160]\nstr x1,[x3]\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");
static uint64_t changed;
int expertsObserved(const NanoExpertPlan *p,const ExpertRefs *e,const Ref *r,const Ref *extra,unsigned flags){
    return planRegisters(p,e,r,extra,flags|0xffffffff00000000ull,&changed);
}

// Everything created by one builder, in order. key: length, mapped address or
// function; made: nil for pipelines and refusals.
typedef struct { id made[128];uint64_t key[128],size[128];unsigned n; } Log;
static Log logs[2],*current;
static unsigned refuse; // fail the n-th allocation
static NSMutableDictionary *functions;
@interface FakeObject : NSObject { @public NSUInteger length;void *contents;Log *owner;unsigned serial;int mapped;uint64_t small[8]; } @end
@implementation FakeObject // device, library, function, pipeline and buffer
- (id)add:(uint64_t)key size:(NSUInteger)n contents:(void *)p {
    require(current && current->n<128,"runaway builder");
    unsigned i=current->n++;
    current->key[i]=key;current->size[i]=n;current->made[i]=nil;
    if(refuse && !--refuse) return nil;
    FakeObject *b=[FakeObject new];
    b->length=n;b->contents=p;b->owner=current;b->serial=i;
    if(!p){
        b->contents=b->small;
        if(n>sizeof small){
            b->contents=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
            b->mapped=1;
            if(b->contents==MAP_FAILED) abort();
        }
    }
    return [current->made[i]=b retain]; // the log keeps it past a release by nano.m
}
- (void)dealloc { if(mapped) munmap(contents,length);[super dealloc]; }
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o { require(!o,"options");return [self add:n size:n contents:NULL]; }
- (id)newBufferWithBytesNoCopy:(void *)p length:(NSUInteger)n options:(NSUInteger)o deallocator:(id)d {
    require(!o && !d,"options");return [self add:(uint64_t)p size:n contents:p];
}
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e { (void)s;(void)o;(void)e;return [self retain]; }
- (id)newFunctionWithName:(NSString *)name { // one object per name, so both builders see the same pipelines
    if(!functions[name]) functions[name]=[[FakeObject new] autorelease];
    if(current){ unsigned i=current->n++;current->made[i]=nil;current->key[i]=(uint64_t)functions[name];current->size[i]=0; }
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

enum { GRAPHS=8,WINDOW=24 };
static Graph *const outputs[GRAPHS]={&block,&shortBlock,&verify,&copyBlock,&single,&denseExperts,&sparsePack,&packGraph};
static unsigned starts[GRAPHS]; // steps already in each graph
typedef struct { Step steps[GRAPHS][WINDOW];unsigned n[GRAPHS],start[2048],count[2048]; } Result;
static Result results[2];
static Step dirt[WINDOW];
static unsigned ranges[2048];
static ExpertRefs refs,keptRefs;
static Ref input,extraOut;
static NSDictionary *startup;
static unsigned long long cases,accepted,failed[5],exact,split,spans2;
static void check(int ok,const char *msg){
    if(ok) return;
    fprintf(stderr,"nano_expert_plan: %s (layer %d, limit %u, pair %u, dual %u, draft %u, sparse %d, SP_DUAL %u, profile %d/%d, byteUp %u; %s)\n",msg,
            layer,expertLimit,pairedPrompt,dualSpan,!!draftPath,refs.sparse,!!getenv("NANO_SP_DUAL"),profile,profileDecode,byteUp,message);
    exit(1);
}
// One step before the start as well: it may be replaced or read.
static unsigned from(unsigned i){ return starts[i]-1; }
static size_t bytes(unsigned i){ return MIN(WINDOW,2048-from(i))*sizeof(Step); }
static void attempt(void (*build)(const ExpertRefs *,Ref,Ref),unsigned side,unsigned fail){
    for(unsigned i=0;i<GRAPHS;i++){ memcpy(outputs[i]->steps+from(i),dirt,bytes(i));outputs[i]->n=starts[i]; }
    memcpy(denseStart,ranges,sizeof ranges);memcpy(denseSteps,ranges,sizeof ranges);
    [pipelines setDictionary:startup];
    current=&logs[side];current->n=0;refuse=fail;
    message[0]=0;armed=1;
    if(!setjmp(trap)) build(&refs,input,extraOut);
    armed=0;current=NULL;
    Result *r=&results[side];
    for(unsigned i=0;i<GRAPHS;i++){ memcpy(r->steps[i],outputs[i]->steps+from(i),bytes(i));r->n[i]=outputs[i]->n; }
    memcpy(r->start,denseStart,sizeof ranges);memcpy(r->count,denseSteps,sizeof ranges);
}
static unsigned compare(unsigned fail){
    char wanted[sizeof message];
    int full;
    keptRefs=refs;
    @autoreleasepool {
        attempt(buildExperts,0,fail);
        memcpy(wanted,message,sizeof wanted);
        NSDictionary *resolved=[[pipelines copy] autorelease];
        attempt(expertsASM,1,fail);
        check(!changed,"callee-saved register changed");
        check(!memcmp(&keptRefs,&refs,sizeof refs),"input changed");
        if(strcmp(wanted,message)){ fprintf(stderr,"wanted: %s",wanted);check(0,"different error"); }
        // On a full graph the reference fails before creating the pipeline.
        full=!strcmp(wanted,"nano: invalid dispatch\n");
        check(full || [resolved isEqual:pipelines],"different pipelines");
    }
    Log *a=&logs[0],*b=&logs[1];
    unsigned common=MIN(a->n,b->n);
    check((full || a->n==b->n) && !memcmp(a->key,b->key,common*8) && !memcmp(a->size,b->size,common*8),"different objects created");
    for(unsigned i=0;i<common;i++){
        FakeObject *p=a->made[i],*q=b->made[i];
        check(!p==!q,"different refusal");
        if(p && p->contents==p->small) check(!memcmp(p->small,q->small,p->length),"different configuration");
    }
    cases++;
    const char *errors[]={"","nano: invalid dispatch\n","nano: allocation failed\n","nano: Metal GGUF mapping failed\n","nano: paired input stride\n"};
    unsigned e=0;
    while(e<5 && strcmp(wanted,errors[e])) e++;
    if(e<5) failed[e]++;else check(layer==99,"unknown error");
    if(!e){
        accepted++;
        for(unsigned i=0;i<GRAPHS;i++) for(unsigned j=0;j<WINDOW && from(i)+j<results[0].n[i];j++){
            Step *s=&results[0].steps[i][j];
            if(j) for(unsigned k=0;k<MIN(s->n,8);k++){ // the dirt before the start has no real buffers
                for(unsigned m=0;m<a->n;m++) if(a->made[m] && (id)s->args[k].b==a->made[m]){ s->args[k].b=(Buffer)b->made[m];break; }
            }
        }
        for(unsigned i=0;i<GRAPHS;i++){
            check(results[0].n[i]==results[1].n[i] && results[0].n[i]<starts[i]+WINDOW-1,"different length");
            if(!memcmp(results[0].steps[i],results[1].steps[i],bytes(i))) continue;
            unsigned j=0;
            while(!memcmp(&results[0].steps[i][j],&results[1].steps[i][j],sizeof(Step))) j++;
            const Step *x=&results[0].steps[i][j],*y=&results[1].steps[i][j];
            fprintf(stderr,"graph %u step %d: threads %u/%u n %u/%u grid %u/%u category %u/%u\n",i,(int)j-1,x->threads,y->threads,x->n,y->n,x->grid,y->grid,x->category,y->category);
            for(unsigned k=0;k<8;k++) if(memcmp(&x->args[k],&y->args[k],24)) fprintf(stderr,"binding %u: %p+%zu/%zu, %p+%zu/%zu\n",k,x->args[k].b,x->args[k].off,x->args[k].stride,y->args[k].b,y->args[k].off,y->args[k].stride);
            check(0,"graphs differ");
        }
        check(!memcmp(results[0].start,results[1].start,sizeof ranges) && !memcmp(results[0].count,results[1].count,sizeof ranges),"exact ranges differ");
        exact+=results[0].n[5]-starts[5];split+=results[0].n[6]-starts[6];spans2+=dualSpan && refs.sparse;
    }
    unsigned made=a->n;
    for(unsigned s=0;s<2;s++) for(unsigned i=0;i<logs[s].n;i++) [logs[s].made[i] release];
    return made;
}
static uint64_t noise(void){ return ((uint64_t)rnd(~0u)<<32)|rnd(~0u); }
static void scramble(void){
    static FakeObject *spare[20];
    Ref *all=(Ref *)&refs;
    for(unsigned i=0;i<20;i++) if(!spare[i]) spare[i]=[FakeObject new];
    for(unsigned i=0;i<10;i++) all[i]=(Ref){(Buffer)spare[i],noise(),noise()};
    map=(Ref){(Buffer)spare[10],noise(),noise()};order=(Ref){(Buffer)spare[11],noise(),noise()};
    input=(Ref){(Buffer)spare[12],noise(),12288};extraOut=(Ref){(Buffer)spare[13],noise(),noise()};
    refs.latent.stride=3072;
    for(size_t i=0;i<sizeof dirt/8;i++) ((uint64_t *)dirt)[i]=noise();
    for(unsigned i=0;i<2048;i++) ranges[i]=rnd(~0u);
    for(unsigned i=0;i<GRAPHS;i++) starts[i]=1+rnd(2000);
}
static void setFlags(unsigned v){
    static const unsigned limits[]={48,128};
    expertLimit=v&1?limits[rnd(2)]:0;pairedPrompt=!!(v&2);
    if(v&4) setenv("NANO_SP_DUAL","0",1);else unsetenv("NANO_SP_DUAL"); // presence counts
    dualSpan=!!(v&8);draftPath=v&16?"draft":NULL;
    refs.sparse=v&32?1<<rnd(31):0;
    profile=v&64?1:0;profileDecode=v&128?1:0;
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==5,"usage: test shard1 shard2 label rounds");
        functions=[NSMutableDictionary new];
        openNano(argv);
        gpu=(id)[FakeObject new];
        compile(0);
        startup=[pipelines copy]; // empty: every kernel is created on demand
        for(const char *c=argv[3];*c;c++) rng=(rng^(unsigned char)*c)*1099511628211ULL;
        const unsigned rounds=atoi(argv[4]);
        int routed[40];unsigned n=0;
        for(layer=0;layer<40;layer++) if(find("ffn_up_exps")) routed[n++]=layer;
        require(n==28,"routed layers");
        for(unsigned v=0;v<256;v++){
            byteUp=v/3%4;layer=routed[v%n];
            scramble();setFlags(v);
            unsigned made=compare(0);
            check(!message[0],"valid layer refused");
            if(v%8==7 || rounds>5000) for(unsigned k=1;k<=made;k++) compare(k);
        }
        for(unsigned i=0;i<rounds;i++){
            byteUp=rnd(4);layer=rnd(50)?routed[rnd(n)]:99;
            scramble();setFlags(rnd(rnd(4)?64:256));
            if(rnd(4)==0) starts[rnd(5)]=2036+rnd(13);
            if(rnd(16)==0) starts[6]=2048;
            if(rnd(32)==0) input.stride=rnd(2)?3072:0;
            if(rnd(32)==0) refs.latent.stride=768;
            compare(rnd(4)?0:1+rnd(30));
        }
        for(unsigned e=0;e<5;e++) check(failed[e],"an error was never reached");
        check(exact && split && spans2,"a branch was never reached");
        printf("%-7s %llu layers identical (accepted %llu, full graph %llu, buffer %llu, mapping %llu, stride %llu)\n",
               argv[3],cases,accepted,failed[1],failed[2],failed[3],failed[4]);
    }
    return 0;
}
