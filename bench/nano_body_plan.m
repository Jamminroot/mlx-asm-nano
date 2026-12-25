// nano_body_plan.S vs the C initShortDraft and initBodyDraft of nano.m, on the
// real draft graph built on a fake Metal device. CPU only. nano.m is compiled
// with NANO_DISPATCH_REFERENCE, which keeps the C versions. Graphs, errors and
// everything created (order, sizes, contents) must match, also for damaged
// graphs and failing allocations. See nano_body_plan.sh.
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
#undef pipelineFor
#define pipelineFor clobberPipeline
#define NANO_SHORT_NAME shortASM
#define NANO_BODY_NAME bodyASM
#define nano_short_draft shortObserved
#define nano_body_draft bodyObserved
#include NANO_PLAN_INC
#undef nano_short_draft
#undef nano_body_draft

// Dirty upper halves, known callee-saved registers and a stale stack.
int planRegisters(const void *,uint64_t flags,void *function,uint64_t *changed);
__asm__(".text\n.p2align 2\n_planRegisters:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x3,[sp,#160]\n"
    "mov x16,x2\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "sub x9,sp,#2048\nmov x10,#1\nmov x11,#1\n1:\nstp x10,x11,[x9],#16\ncmp sp,x9\nb.hi 1b\n"
    "blr x16\nmov x1,#0\nmov x2,sp\ncmp x2,x29\ncinc x1,x1,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x1,x1,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x1,x1,ne\n.endr\n"
    "mov sp,x29\nldr x3,[sp,#160]\nstr x1,[x3]\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");
static uint64_t changed;
extern int nano_short_draft(const NanoBodyPlanner *),nano_body_draft(const NanoBodyPlanner *,unsigned);
int shortObserved(const NanoBodyPlanner *p){ return planRegisters(p,~0ull,nano_short_draft,&changed); }
int bodyObserved(const NanoBodyPlanner *p,unsigned flags){ return planRegisters(p,flags|0xffffffff00000000ull,nano_body_draft,&changed); }

// Everything created by one planner, in order: buffers (kept) and pipelines.
typedef struct { id made[256];uint64_t size[256];unsigned n; } Log;
static Log logs[2],*current;
static unsigned refuse; // fail the n-th allocation
static NSMutableDictionary *functions;
@interface FakeObject : NSObject { @public NSUInteger length;void *contents;Log *owner;unsigned serial;uint64_t small[8]; } @end
@implementation FakeObject // device, library, function, pipeline and buffer
- (FakeObject *)buffer:(NSUInteger)n at:(void *)p { FakeObject *b=[FakeObject new];b->length=n;b->contents=p;return b; }
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    if(current){
        require(!o && current->n<256,"runaway planner");
        unsigned i=current->n++;
        current->size[i]=n;current->made[i]=nil;
        if(refuse && !--refuse) return nil;
        FakeObject *b=[self buffer:n at:NULL];
        b->contents=n<=sizeof small?b->small:NULL; // matrices must not be touched
        memset(b->small,0xa5,sizeof small);
        b->owner=current;b->serial=i;
        return current->made[i]=b;
    }
    void *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
    require(p!=MAP_FAILED,"mmap");
    return [self buffer:n at:p];
}
- (id)newBufferWithBytes:(const void *)p length:(NSUInteger)n options:(NSUInteger)o { (void)o;return [self buffer:n at:(void *)p]; }
- (id)newBufferWithBytesNoCopy:(void *)p length:(NSUInteger)n options:(NSUInteger)o deallocator:(id)d { (void)o;(void)d;return [self buffer:n at:p]; }
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e { (void)s;(void)o;(void)e;return [self retain]; }
- (id)newFunctionWithName:(NSString *)name { // one object per name, so both planners see the same pipelines
    if(!functions[name]) functions[name]=[[FakeObject new] autorelease];
    if(current){ current->made[current->n]=nil;current->size[current->n++]=(uint64_t)functions[name]; }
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

static NSDictionary *startup;
static Graph input,backup,dirt,results[2][4];
static Graph *const outputs[]={&shortDraft,&mlpDraft,&bodyDraft,&bodyPack};
static unsigned starts[4]; // steps already in each output
static const char *what="";
static unsigned variant;
static unsigned long long cases[2],rejected[6],shared,narrowed;
static void check(int ok,const char *msg){
    if(ok) return;
    fprintf(stderr,"nano_body_plan: %s (%s, flags %u, starts %u %u %u, last message %s)\n",msg,what,variant,starts[1],starts[2],starts[3],message);
    exit(1);
}
#define LIMIT 160 // steps compared; the graphs have about 100
static size_t window(unsigned i,unsigned *from){
    *from=starts[i];
    return MIN((size_t)LIMIT,2048-starts[i])*sizeof(Step);
}
static void attempt(void (*plan)(void),unsigned side,int body,unsigned fail){
    for(unsigned i=0;i<4;i++) if(i || !body){
        unsigned from;size_t bytes=window(i,&from);
        memcpy(outputs[i]->steps+from,dirt.steps,bytes);outputs[i]->n=starts[i];
    }
    if(body){ memcpy(shortDraft.steps,input.steps,LIMIT*sizeof(Step));shortDraft.n=input.n; }
    [pipelines setDictionary:startup];
    current=&logs[side];current->n=0;refuse=fail;
    message[0]=0;armed=1;
    if(!setjmp(trap)) plan();
    armed=0;current=NULL;
    for(unsigned i=0;i<4;i++){
        unsigned from;size_t bytes=window(i,&from);
        memcpy(results[side][i].steps,outputs[i]->steps+from,bytes);results[side][i].n=outputs[i]->n;
    }
}
static void compare(int body,unsigned fail){
    char wanted[sizeof message];
    int full;
    @autoreleasepool {
        attempt(body?initBodyDraft:initShortDraft,0,body,fail);
        memcpy(wanted,message,sizeof wanted);
        if(!strcmp(wanted,"nano: allocation failed\n")) strcpy(wanted,"nano: buffer allocation or recurrent state limit\n");
        NSDictionary *resolved=[[pipelines copy] autorelease];
        attempt(body?bodyASM:shortASM,1,body,fail);
        check(!changed,"callee-saved register changed");
        check(!strcmp(wanted,message),"different error");
        // The worker's push resolves the pipeline before its checks, the
        // reference after them. Either way the process ends there.
        full=!strcmp(wanted,"nano: invalid dispatch\n");
        check(full || [resolved isEqual:pipelines],"different pipelines");
    }
    Log *a=&logs[0],*b=&logs[1];
    check((full || a->n==b->n) && !memcmp(a->size,b->size,MIN(a->n,b->n)*8),"different objects created");
    for(unsigned i=0;i<MIN(a->n,b->n);i++) if(a->made[i] && a->size[i]==8)
        check(!memcmp([(FakeObject *)a->made[i] contents],[(FakeObject *)b->made[i] contents],8),"different configuration");
    cases[body]++;
    const char *names[]={"","nano: unexpected draft projection\n","nano: draft QKV layout\n","nano: draft matrix layout\n",
        "nano: invalid dispatch\n","nano: buffer allocation or recurrent state limit\n"};
    unsigned e=0;
    while(e<6 && strcmp(wanted,names[e])) e++;
    check(e<6,"unknown error");
    rejected[e]++;
    if(!e || e==3) for(unsigned i=0;i<4;i++){
        Graph *g=&results[0][i],*h=&results[1][i];
        unsigned from;size_t bytes=window(i,&from);
        for(unsigned j=0;j<bytes/sizeof(Step) && from+j<g->n;j++) for(unsigned k=0;k<g->steps[j].n;k++){
            FakeObject *o=(FakeObject *)g->steps[j].args[k].b;
            if(o && o->owner==a) g->steps[j].args[k].b=(Buffer)b->made[o->serial];
            shared+=i==2 && k==1 && g->steps[j].args[k].off;
        }
        if(i==1) for(unsigned j=0;from+j<g->n;j++) narrowed+=g->steps[j].grid==FOUR;
        if(g->n!=h->n || memcmp(g->steps,h->steps,bytes)){
            unsigned j=0;
            while(!memcmp(g->steps+j,h->steps+j,sizeof(Step))) j++;
            fprintf(stderr,"graph %u, steps %u/%u, first difference at %u: threads %u/%u, n %u/%u, grid %u/%u\n",i,g->n,h->n,j,
                    g->steps[j].threads,h->steps[j].threads,g->steps[j].n,h->steps[j].n,g->steps[j].grid,h->steps[j].grid);
            check(0,"graphs differ");
        }
    }
    for(unsigned s=0;s<2;s++) for(unsigned i=0;i<logs[s].n;i++) [logs[s].made[i] release];
}
static void setFlags(unsigned v){
    variant=v;
    if(v&4) setenv("NANO_GQA","1",1);else unsetenv("NANO_GQA");
    if(v&1) setenv("NANO_BODY8","1",1);else unsetenv("NANO_BODY8");
    if(v&2) setenv("NANO_DF_FUSE","0",1);else unsetenv("NANO_DF_FUSE"); // presence counts, not the value
}
static FakeObject *shape(FakeObject *old,unsigned slot){ // another matrix size for one step
    static FakeObject *spare[4];
    if(!spare[slot]) spare[slot]=[FakeObject new];
    FakeObject *b=spare[slot];b->contents=b->small;
    const unsigned sizes[]={1024,1536,3072,12288,256,3074,3076};
    memcpy(b->small,old->contents,8);
    ((unsigned *)b->small)[rnd(2)]=sizes[rnd(7)];
    return b;
}
static void damage(Graph *g,unsigned slot){
    unsigned at=rnd(g->n);
    if(rnd(2)) for(unsigned i=0;i<200 && g->steps[at].pipeline!=pipelines[@"df_mm"];i++) at=rnd(g->n);
    Step *s=&g->steps[at],*o=&g->steps[rnd(g->n)];
    switch(rnd(10)){
    case 0: s->pipeline=o->pipeline;break;
    case 1: s->pipeline=nil;break;
    case 2: s->threads=rnd(2)?1024:o->threads;break;
    case 3: s->grid=rnd(8);break;
    case 4: case 5: if(s->pipeline==pipelines[@"df_mm"]) s->args[0].b=(Buffer)shape((FakeObject *)s->args[0].b,slot);break;
    case 6: { Step t=*s;*s=*o;*o=t;break; }
    case 7: if(g->n>10) g->n=rnd(3)?g->n-1-rnd(4):2+rnd(g->n-2);break;
    case 8: s->args[1+rnd(3)]=(Ref){o->args[1].b,(size_t)rnd(9)<<30,rnd(99)};break;
    case 9: s->category=rnd(9);s->skipShort=rnd(2);s->parallel=rnd(2);break;
    }
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==5,"usage: test shard1 shard2 label rounds");
        // As main(), up to the draft variants, without the device checks.
        functions=[NSMutableDictionary new];
        openNano(argv);
        gpu=(id)[FakeObject new];
        compile(0);
        dualSpan=getenv("NANO_DOWN2")!=NULL;
        if(getenv("NANO_BYTE_UP")) byteUp=atoi(getenv("NANO_BYTE_UP"));
        draftPath=getenv("NANO_DFLASH");
        treeEnabled=draftPath && getenv("NANO_TREE");
        build();
        require(headPack.n && draftGraph.n>90 && draftGraph.n+8<LIMIT,"unexpected setup");
        startup=[pipelines copy];
        rng^=strlen(argv[3])*0x9e3779b97f4a7c15ULL;
        const unsigned rounds=atoi(argv[4]);
        memcpy(&backup,&draftGraph,sizeof backup);
        const unsigned heads=headPack.n;
        // The output graphs start as zeroed statics; stale steps show which
        // fields are written.
        what="short";
        for(unsigned i=0;i<rounds/2;i++){
            memcpy(draftGraph.steps,backup.steps,LIMIT*sizeof(Step));draftGraph.n=backup.n;headPack.n=heads;
            if(i==1) headPack.n=0;
            if(i==2) draftGraph.steps[draftGraph.n-2].args[3].b=taps.b;
            if(i==3){ memcpy(draftGraph.steps,backup.steps+backup.n-2,2*sizeof(Step));draftGraph.n=2; }
            if(i>3) damage(&draftGraph,0);
            compare(0,0);
            if(!i || i==3) check(!message[0],"intact graph refused");
            if(i==1 || i==2) check(message[0],"wrong head accepted");
            check(draftGraph.n>=2,"test graph");
        }
        draftGraph.n=1;
        attempt(shortASM,1,0,0);
        check(!strcmp(message,"nano: unexpected draft projection\n"),"graph without a projection accepted");
        memcpy(&draftGraph,&backup,sizeof backup);
        attempt(shortASM,1,0,0);
        memcpy(&backup,&shortDraft,sizeof backup);
        what="intact";
        for(unsigned v=0;v<8;v++) for(unsigned dirty=0;dirty<3;dirty++){
            if(dirty) for(size_t i=0;i<sizeof dirt.steps/8;i++) ((uint64_t *)dirt.steps)[i]=((uint64_t)rnd(~0u)<<32)|rnd(~0u);
            for(unsigned i=1;i<4;i++) starts[i]=dirty==2?rnd(1900):0;
            setFlags(v);memcpy(&input,&backup,sizeof input);
            compare(1,0);
            check(!message[0],"intact graph refused");
            unsigned made=logs[0].n;
            check(bodyPack.n==starts[3]+(v&1?45:15),"matrix count");
            for(unsigned k=1;k<=made;k++) compare(1,k);
        }
        what="empty";input.n=0;compare(1,0);
        what="damaged";
        for(unsigned i=0;i<rounds;i++){
            setFlags(rnd(8));
            memcpy(input.steps,backup.steps,LIMIT*sizeof(Step));input.n=backup.n;
            for(unsigned k=1;k<4;k++) starts[k]=rnd(8)?rnd(4):0;
            if(rnd(16)==0) starts[3]=2048-rnd(50);
            for(unsigned k=1+rnd(2);k;k--) damage(&input,k);
            compare(1,rnd(8)?0:1+rnd(140));
        }
        for(unsigned e=0;e<6;e++) check(rejected[e],"an error was never reached");
        check(shared && narrowed,"a branch was never reached");
        printf("%-6s draft %u steps, short %u: %llu short and %llu body plans identical (accepted %llu, refused %llu %llu %llu %llu %llu)\n",
               argv[3],draftGraph.n,backup.n,cases[0],cases[1],rejected[0],rejected[1],rejected[2],rejected[3],rejected[4],rejected[5]);
    }
    return 0;
}
