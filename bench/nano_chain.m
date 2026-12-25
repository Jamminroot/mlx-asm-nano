// nano_chain vs executeChain() from src/metal/nano.m on fake command buffers
// that check their own lifetime. CPU only, manual retain/release like nano.m.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stddef.h>
#include <sys/mman.h>
#include <unistd.h>
#define VERIFY 4
typedef struct { char steps[2048*224]; unsigned n; } Graph;
typedef struct Chain {
    id prepared,lead;
    Graph *draft,*verify,*single,*block;
    id (*encode)(Graph *,unsigned,unsigned,unsigned,unsigned,unsigned);
    unsigned prepareUntil,split;
} Chain;
_Static_assert(sizeof(Chain)==64 && offsetof(Chain,encode)==48 && offsetof(Chain,split)==60 && offsetof(Graph,n)==2048*224,"Chain ABI");
extern int nano_chain(Chain *,Graph *,unsigned,unsigned,unsigned);

static unsigned long long calls,failures;
static void check(int ok,const char *msg){ if(!ok){fprintf(stderr,"nano_chain: %s (call %llu)\n",msg,calls);exit(1);} }
#define CLOBBER() __asm__ volatile( \
    ".irp r,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17\nmov x\\r,#-1\n.endr\n" \
    :::"x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17","cc")
enum { ENCODE=1,COMMIT,WAIT,STATUS,RETAIN,RELEASE,AUTORELEASE,DEALLOC,RESULT };
typedef struct { unsigned kind,id,graph,first,steps,end,width,probe,prepared,lead; } Event;
typedef struct { Event events[512]; unsigned n,next,live; Chain *chain; } World;
static World worlds[2],*world;
static unsigned statuses[64],nilAt;          // by encode number within one call
static Graph *graphs[5];                    // draft verify single block other
static void add(Event e){ check(world->n<512,"runaway");world->events[world->n++]=e;CLOBBER(); }

@interface Command : NSObject { @public unsigned number;NSUInteger result;int committed,waited; } @end
@implementation Command
- (void)commit { check(!committed,"committed twice");committed=1;add((Event){COMMIT,.id=number}); }
- (void)waitUntilCompleted { check(committed,"wait before commit");waited=1;add((Event){WAIT,.id=number}); }
- (NSUInteger)status { check(waited,"status before wait");NSUInteger r=result;add((Event){STATUS,.id=number});return r; }
- (id)retain { add((Event){RETAIN,.id=number});return [super retain]; }
- (oneway void)release { add((Event){RELEASE,.id=number});[super release]; }
- (id)autorelease { add((Event){AUTORELEASE,.id=number});return [super autorelease]; }
- (void)dealloc { check(!committed || waited,"released while running");world->live--;add((Event){DEALLOC,.id=number});[super dealloc]; }
@end
static unsigned number(id c){ return c?((Command *)c)->number:0; }
static unsigned encodes;
static id encode(Graph *g,unsigned first,unsigned steps,unsigned end,unsigned width,unsigned probe){
    unsigned which=0;
    while(which<5 && graphs[which]!=g) which++;
    check(which<5,"unknown graph");
    unsigned slot=encodes++;
    check(slot<64,"too many encodes");
    Command *c=nil;
    if(slot+1!=nilAt){ c=[Command new];c->number=++world->next;c->result=statuses[slot];world->live++; }
    add((Event){ENCODE,number(c),which,first,steps,end,width,probe,number(world->chain->prepared),number(world->chain->lead)});
    return [c autorelease];
}

// executeChain(), lines unchanged except for the state living in Chain.
#define prepared c->prepared
#define preparedLead c->lead
#define prepareUntil c->prepareUntil
#define draftGraph (*c->draft)
#define verify (*c->verify)
#define single (*c->single)
#define block (*c->block)
#define encodeSlice c->encode
#define encodeGraph(g,steps,end,width,probe) c->encode(g,0,steps,end,width,probe)
#define checkCompleted(cmd) do{ if((cmd).status!=MTLCommandBufferStatusCompleted) return 0; }while(0)
static int reference(Chain *c,Graph *g,unsigned steps,unsigned end,unsigned width){
    unsigned probe=0;
    id<MTLCommandBuffer> lead=[preparedLead autorelease];
    preparedLead=nil;
    id<MTLCommandBuffer> cmd=prepared?[prepared autorelease]:encodeGraph(g,steps,end,width,probe);
    prepared=nil;
    if(lead) [lead commit];
    [cmd commit];
    if(g==&draftGraph){
        prepared=[encodeGraph(&verify,verify.n,end+VERIFY,VERIFY,0) retain];
    }else if(prepareUntil>end && steps==g->n && (g==&single || g==&block)){
        unsigned split=c->split;
        if(split) preparedLead=[encodeGraph(&single,split,end+1,1,0) retain];
        prepared=[encodeSlice(&single,split,single.n,end+1,1,0) retain];
    }
    [cmd waitUntilCompleted];
    if(lead){
        [lead waitUntilCompleted];
        checkCompleted(lead);
    }
    checkCompleted(cmd);
    return 1;
}
#undef prepared
#undef preparedLead
#undef prepareUntil
#undef draftGraph
#undef verify
#undef single
#undef block

// nano_chain with dirty upper halves and known callee-saved registers.
uint64_t chainABI(Chain *,Graph *,unsigned,unsigned,unsigned,int *result);
__asm__(".text\n.p2align 2\n_chainABI:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x5,[sp,#160]\n"
    ".irp r,2,3,4\norr x\\r,x\\r,#0xffffffff00000000\n.endr\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "bl _nano_chain\nldr x3,[x29,#160]\nstr w0,[x3]\nmov x0,#0\nmov x2,sp\ncmp x2,x29\ncinc x0,x0,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x0,x0,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x0,x0,ne\n.endr\n"
    "mov sp,x29\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");

static char *pages(size_t n,size_t protect,size_t at){
    char *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    check(p!=MAP_FAILED && !mprotect(p+at,protect,PROT_NONE),"mmap");
    return p;
}
static uint64_t rng=88172645463325252ULL;
static unsigned rnd(unsigned n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (unsigned)(rng>>32)%n; }
static void drop(World *w){ // dropPrepared()
    world=w;
    [w->chain->lead release];w->chain->lead=nil;
    [w->chain->prepared release];w->chain->prepared=nil;
}
static int run(unsigned which,Graph *g,unsigned steps,unsigned end,unsigned width){
    world=worlds+which;world->n=0;encodes=0;
    int r;
    Chain *c=world->chain;
    unsigned until=c->prepareUntil,split=c->split;
    @autoreleasepool {
        if(which) check(!chainABI(c,g,steps,end,width,&r),"callee-saved register changed");
        else r=reference(c,g,steps,end,width);
        add((Event){RESULT,.steps=(unsigned)r,.prepared=number(c->prepared),.lead=number(c->lead)});
    }
    check(c->prepareUntil==until && c->split==split && c->draft==graphs[0] && c->verify==graphs[1] &&
          c->single==graphs[2] && c->block==graphs[3] && c->encode==encode,"Chain changed");
    check(world->live==(unsigned)!!c->prepared+!!c->lead,"leaked command");
    return r;
}
static int compare(Graph *g,unsigned steps,unsigned end,unsigned width){
    calls++;
    int want=run(0,g,steps,end,width),got=run(1,g,steps,end,width);
    check(want==got,"result differs");
    check(worlds[0].n==worlds[1].n && !memcmp(worlds[0].events,worlds[1].events,worlds[0].n*sizeof(Event)),"events differ");
    if(!got) failures++;
    return got;
}
static unsigned count(unsigned kind){ unsigned n=0;for(unsigned i=0;i<worlds[1].n;i++) n+=worlds[1].events[i].kind==kind;return n; }
static void set(unsigned until,unsigned split){ for(int i=0;i<2;i++){worlds[i].chain->prepareUntil=until;worlds[i].chain->split=split;} }
int main(void){
    size_t page=(size_t)getpagesize();
    for(unsigned i=0;i<5;i++){ // only Graph.n may be read
        graphs[i]=(Graph *)pages(2048*224+page,2048*224,0);
        graphs[i]->n=(unsigned[]){37,1100,1043,997,1201}[i];
    }
    for(unsigned i=0;i<2;i++){
        worlds[i].chain=(Chain *)(pages(2*page,page,page)+page-sizeof(Chain));
        *worlds[i].chain=(Chain){nil,nil,graphs[0],graphs[1],graphs[2],graphs[3],encode,0,0};
    }
    for(unsigned i=0;i<64;i++) statuses[i]=4;
    // From every kind of prepared state, every graph, limit, split and failure.
    static const unsigned bad[]={4,0,1,2,3,5};
    for(unsigned before=0;before<3;before++) for(unsigned g=0;g<5;g++) for(unsigned tail=0;tail<2;tail++)
    for(unsigned limit=0;limit<5;limit++) for(unsigned split=0;split<2;split++) for(unsigned f=0;f<18;f++){
        const unsigned end=2047;
        for(unsigned i=0;i<3;i++) statuses[i]=i==f/6?bad[f%6]:4;
        // The state is prepared by a call; its commands take the bad status.
        if(before){
            set(end+1,before==2?313:0);
            unsigned keep=statuses[0];
            statuses[2]=statuses[1];statuses[1]=keep;statuses[0]=4;
            check(compare(graphs[2],graphs[2]->n,end-1,1),"preparation failed");
            statuses[0]=4;
        }
        set((unsigned[]){0,end-1,end,end+1,0xffffffff}[limit],split?313:0);
        compare(graphs[g],graphs[g]->n-2*tail,end,1+g);
        drop(worlds);drop(worlds+1);
        check(!worlds[0].live && !worlds[1].live,"leaked command");
    }
    // Long random runs, like generate() with its drops.
    for(unsigned i=0;i<300000;i++){
        for(unsigned j=0;j<3;j++) statuses[j]=rnd(200)?4:bad[1+rnd(5)];
        if(!rnd(50)) graphs[rnd(5)]->n=3+rnd(2045);
        unsigned end=rnd(100)?rnd(65536):0xffffffff-rnd(5),n;
        Graph *g=graphs[rnd(5)];
        n=g->n;
        set(rnd(4)?end+rnd(6)-2:rnd(70000),rnd(2)?0:1+rnd(graphs[2]->n-1));
        if(!compare(g,rnd(3)?n:n-1-rnd(2),end,1+rnd(512)) || !rnd(8)){ drop(worlds);drop(worlds+1); }
    }
    drop(worlds);drop(worlds+1);
    // encode returning nil: 0, nothing left running. nano.m would go on
    // messaging nil, so there is no reference here.
    World *w=worlds+1;
    for(unsigned i=0;i<64;i++) statuses[i]=4;
    set(100,313);
    nilAt=1;check(!run(1,graphs[2],graphs[2]->n,50,1) && !count(COMMIT) && !w->chain->prepared && !w->chain->lead,"nil command");
    nilAt=2;check(!run(1,graphs[2],graphs[2]->n,50,1) && count(COMMIT)==1 && count(WAIT)==1 && w->chain->prepared && !w->chain->lead,"nil lead");drop(w);
    nilAt=3;check(!run(1,graphs[2],graphs[2]->n,50,1) && count(COMMIT)==1 && count(WAIT)==1 && !w->chain->prepared && w->chain->lead,"nil prepared");
    // A lead without its second half is not committed when the new encode fails too.
    nilAt=1;check(!run(1,graphs[2],graphs[2]->n,51,1) && !count(COMMIT) && !w->live,"nil after lead");
    set(0,0);
    nilAt=2;check(!run(1,graphs[0],graphs[0]->n,50,4) && count(COMMIT)==1 && count(WAIT)==1 && !w->chain->prepared,"nil verify");
    check(!w->live,"leaked command");
    printf("%llu calls identical, %llu of them failures\n",calls,failures);
    return 0;
}
