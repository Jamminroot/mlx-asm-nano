// nano_prompt (src/aarch64/nano_prompt.S) vs the C encodeRange of nano.m.
// CPU only: nano.m builds its real graphs from the GGUF tables on a fake Metal
// device, and both sides encode into a recorder. This file is compiled twice:
// with NANO_DISPATCH_REFERENCE nano.m has no ASM dispatch at all, otherwise it
// fills NanoPrompt exactly as the worker does. See nano_prompt_test.sh.
#ifdef NANO_DISPATCH_REFERENCE
#define SIDE(name) reference_##name
#else
#define SIDE(name) native_##name
#define nano_prompt observedPrompt
#endif
#define main SIDE(main)
#include "../src/metal/nano.m"
#undef main
#undef nano_prompt
#include <sys/mman.h>

typedef struct { unsigned graph,skipHead,end,width,screen,mask,tile; } Case; // graph: 0 block, 1 shortBlock, 2 copyBlock tail
typedef struct { unsigned steps[3],experts,denseLimit,expertLimit,historyTile,screen,mask; } Info;
@interface FakeObject : NSObject { @public uint64_t tag;NSUInteger length;void *contents;unsigned objects; } @end

Info SIDE(setup)(char **argv,id device){
    // As main(), without the memory reservation, the driver checks (assumed to
    // pass) and the commands that pack weights.
    openNano(argv);
    gpu=device;
    compile(0);
    dualSpan=getenv("NANO_DOWN2")!=NULL;
    if(getenv("NANO_BYTE_UP")) byteUp=atoi(getenv("NANO_BYTE_UP"));
    draftPath=getenv("NANO_DFLASH");
    treeEnabled=draftPath && getenv("NANO_TREE");
    int compatible=draftPath && getenv("NANO_SPARSE") && dualSpan && (byteUp&2);
    if(getenv("NANO_SHORT_EXACT")){
        if(compatible) expertLimit=pairedPrompt && getenv("NANO_HISTORY_EXACT")?128:48;
        else denseLimit=0;
    }
    build();
    if(getenv("NANO_MQA_EXACT") || getenv("NANO_SHORT_EXACT")) initPromptMQA();
    if(expertLimit && !promptMQA) expertLimit=denseLimit=0;
    historyTile=expertLimit && pairedPrompt?expertLimit:8;
    if(expertLimit>48) expertLimit=48;
    if(denseLimit){
        tensorPrompt=pipelineFor(@"bf_prefill");
        denseTile=pipelineFor(@"dense_exact4x8");
    }
    if(getenv("NANO_SCHEDULE")) schedule=atoi(getenv("NANO_SCHEDULE"));
    scorePipeline=pipelines[@"index_score"];
    paramWords=params.b.contents;
    tapPipeline=pipelines[getenv("NANO_TAP_NORM")?@"df_tap_norm":@"df_tap"];
#ifndef NANO_DISPATCH_REFERENCE
    binaryWire=1;
#endif
    return (Info){{block.n,shortBlock.n,copyBlock.n},denseExperts.n,denseLimit,expertLimit,historyTile,screen.n,maskScreen.n};
}
void SIDE(encode)(id encoder,const Case *c){
    Graph *g=(Graph *[]){&block,&shortBlock,&copyBlock}[c->graph];
    paramWords[0]=7;paramWords[1]=c->end-c->width;paramWords[2*BATCH]=c->width;paramWords[2*BATCH+1]=0;
    screenActive=c->screen;useMasks=c->mask;activeHistoryTile=c->tile;
    encodeSteps(encoder,g,g->n-2*c->skipHead,c->end,c->width,0);
}
// Everything the encoder is allowed to read but not to change.
uint64_t SIDE(digest)(void){
    uint64_t h=14695981039346656037ULL;
    const Graph *all[]={&block,&shortBlock,&copyBlock,&single,&denseExperts,&screen,&maskScreen};
    for(unsigned i=0;i<7;i++) for(size_t j=0;j<all[i]->n*sizeof(Step)/8;j++) h=(h^((const uint64_t *)all[i]->steps)[j])*1099511628211ULL;
    for(unsigned i=0;i<2048;i++) h=(h^(((uint64_t)denseStart[i]<<32)|denseSteps[i]))*1099511628211ULL;
    return h;
}
// Elided steps, which only scheduled graphs contain today.
void SIDE(elide)(void){
    Graph *all[]={&block,&shortBlock,&copyBlock,&denseExperts,&screen};
    for(unsigned i=0;i<5;i++) for(unsigned j=i;j<all[i]->n;j+=5+j%7) all[i]->steps[j].threads=0;
}

#ifndef NANO_DISPATCH_REFERENCE
extern void reference_elide(void);
extern Info reference_setup(char **,id);
extern void reference_encode(id,const Case *);
extern uint64_t reference_digest(void);
extern int nano_prompt(id,const NanoPrompt *);
static Case current;
static unsigned long long cases,prompts;
static void check(int ok,const char *msg){
    if(!ok){
        fprintf(stderr,"nano_prompt: %s (graph %u, without head %u, end %u, width %u, screen %u, mask %u, tile %u)\n",msg,
                current.graph,current.skipHead,current.end,current.width,current.screen,current.mask,current.tile);
        exit(1);
    }
}
#define CLOBBER() __asm__ volatile( \
    ".irp r,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17\nmov x\\r,#-1\n.endr\n" \
    ".irp r,0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\nfmov d\\r,x1\n.endr\n" \
    :::"x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17", \
    "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26", \
    "v27","v28","v29","v30","v31","cc")

@implementation FakeObject // device, library, function, pipeline and buffer
- (FakeObject *)buffer:(NSUInteger)n at:(void *)p {
    FakeObject *b=[FakeObject new];b->tag=++objects;b->length=n;b->contents=p;return b;
}
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    (void)o; // tens of GiB, touched only where nano.m writes
    void *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
    require(p!=MAP_FAILED,"mmap");
    return [self buffer:n at:p];
}
- (id)newBufferWithBytes:(const void *)p length:(NSUInteger)n options:(NSUInteger)o { (void)o;return [self buffer:n at:(void *)p]; }
- (id)newBufferWithBytesNoCopy:(void *)p length:(NSUInteger)n options:(NSUInteger)o deallocator:(id)d { (void)o;(void)d;return [self buffer:n at:p]; }
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e { (void)s;(void)o;(void)e;return [self retain]; }
- (id)newFunctionWithName:(NSString *)name {
    FakeObject *f=[FakeObject new];f->tag=14695981039346656037ULL;
    for(const char *s=name.UTF8String;*s;s++) f->tag=(f->tag^(unsigned char)*s)*1099511628211ULL;
    return f;
}
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(NSUInteger)o reflection:(void *)r error:(NSError **)e {
    (void)o;(void)r;(void)e;return [(id)d.computeFunction retain];
}
- (NSUInteger)functionType { return MTLFunctionTypeKernel; } // asked by the real descriptor
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)length { return length; }
- (void *)contents { return contents; }
@end

typedef struct { uint64_t kind,a,b,c,d,e,f; } Event;
@interface Recorder : NSObject { @public Event events[32768];unsigned n; } @end
@implementation Recorder
static uint64_t tagOf(id o){ return o?((FakeObject *)o)->tag:0; }
- (void)add:(Event)e { check(n<32768,"runaway encoder");events[n++]=e; }
- (void)setComputePipelineState:(id)p { [self add:(Event){.kind=1,.a=tagOf(p)}];CLOBBER(); }
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i { [self add:(Event){.kind=2,.a=tagOf(b),.b=off,.c=i}]; }
- (void)setBuffers:(const id *)b offsets:(const NSUInteger *)off withRange:(NSRange)r {
    for(NSUInteger i=0;i<r.length;i++) [self add:(Event){.kind=2,.a=tagOf(b[i]),.b=off[i],.c=r.location+i}];
    CLOBBER();
}
- (void)memoryBarrierWithScope:(NSUInteger)s { [self add:(Event){.kind=3,.a=s}];CLOBBER(); }
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    [self add:(Event){4,g.width,g.height,g.depth,t.width,t.height,t.depth}];
    *(volatile MTLSize *)&g=MTLSizeMake(91,92,93);*(volatile MTLSize *)&t=MTLSizeMake(94,95,96);
    CLOBBER();
}
@end

// nano_prompt with known callee-saved registers; returns how many changed.
uint64_t promptABI(id,const NanoPrompt *,int *result);
__asm__(".text\n.p2align 2\n_promptABI:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x2,[sp,#160]\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "sub x9,sp,#1024\nmov x10,#16\nmov x11,#-1\n1:\nstp x10,x11,[x9],#16\ncmp sp,x9\nb.hi 1b\n" // a stale range (16,-1) all over the stack
    "bl _nano_prompt\nldr x3,[x29,#160]\nstr w0,[x3]\nmov x0,#0\nmov x2,sp\ncmp x2,x29\ncinc x0,x0,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x0,x0,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x0,x0,ne\n.endr\n"
    "mov sp,x29\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");
// The worker's call lands here. NanoPrompt goes against an unreadable page.
int observedPrompt(id encoder,const NanoPrompt *p){
    static NanoPrompt *edge;
    if(!edge){
        size_t page=(size_t)getpagesize();
        char *m=mmap(NULL,2*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        check(m!=MAP_FAILED && !mprotect(m+page,page,PROT_NONE),"mmap");
        edge=(NanoPrompt *)(m+page-sizeof *p);
    }
    int result;
    prompts++;
    *edge=*p;
    check(!promptABI(encoder,edge,&result),"callee-saved register changed");
    check(!memcmp(edge,p,sizeof *p),"NanoPrompt changed");
    return result;
}
static Recorder *want,*got;
static void compare(Case c){
    current=c;
    want->n=got->n=0;
    reference_encode(want,&c);
    unsigned long long before=prompts;
    native_encode(got,&c);
    check(prompts==before+1,"the worker did not take this path");
    if(want->n!=got->n || memcmp(want->events,got->events,got->n*sizeof(Event))){
        unsigned i=0;
        while(i<want->n && i<got->n && !memcmp(want->events+i,got->events+i,sizeof(Event))) i++;
        fprintf(stderr,"event %u of %u/%u: kind %llu/%llu, %llx %llx / %llx %llx\n",i,want->n,got->n,want->events[i].kind,
                got->events[i].kind,want->events[i].a,want->events[i].b,got->events[i].a,got->events[i].b);
        check(0,"command streams differ");
    }
    cases++;
}
static uint64_t rng=88172645463325252ULL;
static unsigned rnd(unsigned n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (unsigned)(rng>>32)%n; }
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==4,"usage: test shard1 shard2 label");
        Info a=native_setup(argv,[FakeObject new]),b=reference_setup(argv,[FakeObject new]);
        require(!memcmp(&a,&b,sizeof a) && a.steps[0]>900 && a.steps[1]>900,"graphs differ");
        want=[Recorder new];got=[Recorder new];
        uint64_t digests[]={native_digest(),reference_digest()};
        const unsigned tiles[]={0,8,48,64,96,128,a.historyTile},ends[]={2046,2047,2048,2049,2050,2051,2052};
        unsigned graphs=a.steps[2]?3:2,screens=!a.screen?1:a.mask?3:2;
        for(unsigned g=0;g<graphs;g++) for(unsigned width=1;width<=(g?8u:512u);width++)
        for(unsigned skip=0;skip<2;skip++) for(unsigned s=0;s<screens;s++){
            Case c={g,skip,0,width,s>0,s>1,tiles[rnd(7)]};
            if(!g && s && rnd(8)) continue; // block has no screened head, sample it
            c.end=width;compare(c);
            c.end=width+rnd(2048);compare(c);
            c.end=width+rnd(CTX+1-width);compare(c);
            c.end=2048+width/2;compare(c);
            c.end=CTX;compare(c);
            for(unsigned i=0;i<7;i++) if(g || i==width%7){ c.end=ends[i];c.tile=tiles[g?0:rnd(7)];compare(c); }
        }
        // Every tile limit at every width around it, short and long context.
        for(unsigned t=0;t<7;t++) for(unsigned width=1;width<=136;width++) for(unsigned i=0;i<2;i++)
            compare((Case){0,rnd(2),i?2048:2049,width,0,0,tiles[t]});
        require(digests[0]==native_digest() && digests[1]==reference_digest(),"a graph changed");
        native_elide();reference_elide();
        for(unsigned i=0;i<1500;i++){
            unsigned g=rnd(graphs),width=1+rnd(g?8:rnd(2)?512:64),v=rnd(screens);
            compare((Case){g,rnd(2),rnd(2)?width+rnd(2049-width):2049+width+rnd(60000),width,v>0,v>1,tiles[rnd(7)]});
        }
        printf("%-12s steps %u/%u/%u experts %u limits %u/%u/%u head %u/%u: %llu cases identical\n",argv[3],a.steps[0],a.steps[1],
               a.steps[2],a.experts,a.denseLimit,a.expertLimit,a.historyTile,a.screen,a.mask,cases);
    }
    return 0;
}
#endif
