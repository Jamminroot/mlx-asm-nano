// nano_slice vs the C encodeSlice of nano.m: command, encoder types, steps,
// split graphs and replacement heads, without GPU draws. CPU only. As in nano_prompt_test.m, nano.m
// is compiled twice and builds its real graphs on a fake Metal device; with
// NANO_DISPATCH_REFERENCE it has no ASM dispatch at all. NANO_SLICE_C calls
// encodeSlice on both sides, to test the test. See nano_slice_test.sh.
#ifdef NANO_DISPATCH_REFERENCE
#define SIDE(name) reference_##name
#else
#define SIDE(name) native_##name
#endif
#define main SIDE(main)
#include "../src/metal/nano.m"
#undef main
#include <sys/mman.h>

#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_SLICE_C)
static id observedSlice(Graph *,unsigned,unsigned,unsigned,unsigned,unsigned);
#endif
typedef struct { unsigned graph,first,steps,end,width,screen,mask,tile,spec; } Case;
enum { SINGLE,VERIFY4,BLOCK,SHORT,COPY,DRAFT,CONTEXT,GRAPHS };
typedef struct { unsigned steps[GRAPHS],lead[40],schedule,historyTile,screen,mask,pack; uint64_t packed; } Info;
#define GRAPH(i) ((Graph *[]){&single,&verify,&block,&shortBlock,&copyBlock,&draftGraph,&contextGraph}[i])
@interface FakeObject : NSObject { @public uint64_t tag;NSUInteger length;void *contents;unsigned objects; } @end

Info SIDE(setup)(char **argv,id device,id commands){
    // As main(), without the memory reservation, the driver checks (assumed to
    // pass) and the commands that pack weights.
    openNano(argv);
    gpu=device;queue=commands;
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
    if(schedule){ planDecode(&single,0);if(draftPath) planDecode(&verify,1); }
    scorePipeline=pipelines[@"index_score"];
    paramWords=params.b.contents;
    tapPipeline=pipelines[getenv("NANO_TAP_NORM")?@"df_tap_norm":@"df_tap"];
#ifndef NANO_DISPATCH_REFERENCE
    binaryWire=1;
#endif
    Info info={.schedule=schedule,.historyTile=historyTile,.screen=screen.n,.mask=maskScreen.n};
    for(unsigned i=0;i<GRAPHS;i++) info.steps[i]=GRAPH(i)->n;
    for(unsigned i=1;i<40;i++) info.lead[i]=spans[0][i].qkv;
    // Packing commands are startup-only, so the regular slice stream
    // cannot detect a wrong plane, offset or projection grid here.
    info.pack=packGraph.n;
    uint64_t h=14695981039346656037ULL;
#define MIX(value) h=(h^(uint64_t)(value))*1099511628211ULL
    for(unsigned i=0;i<packGraph.n;i++){
        Step *s=packGraph.steps+i;
        MIX(((FakeObject *)s->pipeline)->tag);
        MIX(s->threads);MIX(s->group);MIX(s->n);MIX(s->grid);
        for(unsigned j=0;j<s->n;j++){
            FakeObject *b=(FakeObject *)s->args[j].b;
            MIX(b->tag);MIX(b->length);MIX(s->args[j].off);MIX(s->args[j].stride);
        }
    }
#undef MIX
    info.packed=h;
    return info;
}
id SIDE(encode)(const Case *c){
    paramWords[0]=7;paramWords[1]=c->end-c->width;paramWords[2*BATCH]=c->width;paramWords[2*BATCH+1]=c->spec;
    screenActive=c->screen;useMasks=c->mask;activeHistoryTile=c->tile;
#if defined(NANO_DISPATCH_REFERENCE) || defined(NANO_SLICE_C)
    return encodeSlice(GRAPH(c->graph),c->first,c->steps,c->end,c->width,0);
#else
    // initRuntime runs once per request, nano_target sets the tile per step.
    initRuntime();
    nano_runtime.tile=c->tile;
    activeHistoryTile=0;
    return observedSlice(GRAPH(c->graph),c->first,c->steps,c->end,c->width,0);
#endif
}
// Everything the encoder is allowed to read but not to change.
uint64_t SIDE(digest)(void){
    uint64_t h=14695981039346656037ULL;
    const Graph *all[]={&block,&shortBlock,&copyBlock,&single,&verify,&denseExperts,&screen,&screen4,&maskScreen,
        &scheduled[0],&scheduled[1],&drawSingle,&drawCopy,&drawTree,&draftGraph,&contextGraph};
    for(unsigned i=0;i<16;i++) for(size_t j=0;j<all[i]->n*sizeof(Step)/8;j++) h=(h^((const uint64_t *)all[i]->steps)[j])*1099511628211ULL;
    for(unsigned i=0;i<2048;i++) h=(h^(((uint64_t)denseStart[i]<<32)|denseSteps[i]))*1099511628211ULL;
    return h;
}
#ifndef NANO_DISPATCH_REFERENCE
extern Info reference_setup(char **,id,id);
extern id reference_encode(const Case *);
extern uint64_t reference_digest(void);
static Case current;
static unsigned long long cases;
static void check(int ok,const char *msg){
    if(!ok){
        fprintf(stderr,"nano_slice: %s (graph %u, steps %u..%u, end %u, width %u, screen %u, mask %u, tile %u, spec %u)\n",msg,
                current.graph,current.first,current.steps,current.end,current.width,current.screen,current.mask,current.tile,current.spec);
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
enum { PIPELINE=1,BIND,BARRIER,DISPATCH,COMMAND,ENCODER,END };
typedef struct { Event events[32768];unsigned n,commands,encoders,live;int open; } Log;
static uint64_t tagOf(id o){ return o?((FakeObject *)o)->tag:0; }
static void add(Log *l,Event e){ check(l->n<32768,"runaway encoder");l->events[l->n++]=e; }
@interface Encoder : NSObject { @public Log *log;unsigned number;int ended; } @end
@implementation Encoder
- (Log *)live { check(!ended && log->open==(int)number,"command on a closed encoder");return log; }
- (void)setComputePipelineState:(id)p { add([self live],(Event){.kind=PIPELINE,.a=tagOf(p)});CLOBBER(); }
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i { add([self live],(Event){.kind=BIND,.a=tagOf(b),.b=off,.c=i}); }
- (void)setBuffers:(const id *)b offsets:(const NSUInteger *)off withRange:(NSRange)r {
    for(NSUInteger i=0;i<r.length;i++) add([self live],(Event){.kind=BIND,.a=tagOf(b[i]),.b=off[i],.c=r.location+i});
    CLOBBER();
}
- (void)memoryBarrierWithScope:(NSUInteger)s { add([self live],(Event){.kind=BARRIER,.a=s});CLOBBER(); }
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    add([self live],(Event){DISPATCH,g.width,g.height,g.depth,t.width,t.height,t.depth});
    *(volatile MTLSize *)&g=MTLSizeMake(91,92,93);*(volatile MTLSize *)&t=MTLSizeMake(94,95,96);
    CLOBBER();
}
- (void)endEncoding { add([self live],(Event){.kind=END,.a=number});ended=1;log->open=0;CLOBBER(); }
- (void)dealloc { check(ended,"encoder released open");log->live--;[super dealloc]; }
@end
@interface Command : NSObject { @public Log *log;int refuse; } @end
@implementation Command
- (id)encoder:(NSUInteger)type {
    check(!log->open,"two open encoders");
    if(refuse){ CLOBBER();return nil; }
    Encoder *e=[Encoder new];e->log=log;e->number=++log->encoders;log->open=(int)e->number;log->live++;
    add(log,(Event){.kind=ENCODER,.a=type,.b=e->number});
    CLOBBER();
    return [e autorelease];
}
- (id)computeCommandEncoder { return [self encoder:MTLDispatchTypeSerial]; }
- (id)computeCommandEncoderWithDispatchType:(NSUInteger)t { return [self encoder:t]; }
- (void)commit { check(0,"slice committed"); }
- (void)dealloc { log->live--;[super dealloc]; }
@end
@interface Queue : NSObject { @public Log log;int refuse; } @end // refuse: 1 command, 2 encoder
@implementation Queue
- (id)commandBufferWithUnretainedReferences {
    if(refuse==1){ CLOBBER();return nil; }
    Command *c=[Command new];c->log=&log;c->refuse=refuse;log.commands++;log.live++;
    add(&log,(Event){.kind=COMMAND});
    return [c autorelease];
}
@end
#ifndef NANO_SLICE_C
// nano_slice with dirty upper halves, known callee-saved registers and a stale
// stack; *changed counts altered registers.
id sliceABI(Graph *,unsigned,unsigned,unsigned,unsigned,unsigned,uint64_t *changed);
__asm__(".text\n.p2align 2\n_sliceABI:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x6,[sp,#160]\n"
    ".irp r,1,2,3,4,5\norr x\\r,x\\r,#0xffffffff00000000\n.endr\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "sub x9,sp,#2048\nmov x10,#16\nmov x11,#-1\n1:\nstp x10,x11,[x9],#16\ncmp sp,x9\nb.hi 1b\n"
    "bl _nano_slice\nmov x1,#0\nmov x2,sp\ncmp x2,x29\ncinc x1,x1,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x1,x1,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x1,x1,ne\n.endr\n"
    "mov sp,x29\nldr x3,[sp,#160]\nstr x1,[x3]\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");
static id observedSlice(Graph *g,unsigned first,unsigned steps,unsigned end,unsigned width,unsigned probe){
    uint64_t changed;
    static NanoRuntime before;
    before=nano_runtime;
    id cmd=sliceABI(g,first,steps,end,width,probe,&changed);
    check(!memcmp(&before,&nano_runtime,sizeof before),"nano_runtime changed");
    check(!changed,"callee-saved register changed");
    return cmd;
}
#endif
static Queue *want,*got;
static unsigned long long concurrent,filters;
static void compare(Case c){
    current=c;
    for(int k=0;k<2;k++){
        Log *l=&(k?got:want)->log;
        l->n=l->commands=l->encoders=0;
        @autoreleasepool {
            Command *cmd=k?native_encode(&c):reference_encode(&c);
            check(cmd!=nil && cmd->log==l && l->commands==1,"wrong command returned");
            check(!l->open,"encoder left open");
            check([cmd retainCount]==1,"command must be returned at +0");
        }
        check(!l->live,"leaked command or encoder");
    }
    Log *a=&want->log,*b=&got->log;
    if(a->n!=b->n || memcmp(a->events,b->events,a->n*sizeof(Event))){
        unsigned i=0;
        while(i<a->n && i<b->n && !memcmp(a->events+i,b->events+i,sizeof(Event))) i++;
        fprintf(stderr,"event %u of %u/%u: kind %llu/%llu, %llx %llx / %llx %llx\n",i,a->n,b->n,a->events[i].kind,
                b->events[i].kind,a->events[i].a,a->events[i].b,b->events[i].a,b->events[i].b);
        check(0,"command streams differ");
    }
    check(a->encoders==1,"one encoder expected");
    cases++;concurrent+=a->events[1].a==MTLDispatchTypeConcurrent;
    filters+=c.screen && c.steps==GRAPH(c.graph)->n && (c.graph<=VERIFY4 || (c.graph==COPY && !c.spec));
}
#ifndef NANO_SLICE_C
// nil without a command, or with everything released and the encoder ended.
static void refused(const char *what,Graph *g,unsigned first,unsigned steps,unsigned width,unsigned commands){
    Log *l=&got->log;
    l->n=l->commands=l->encoders=0;
    @autoreleasepool { check(!observedSlice(g,first,steps,3000,width,0),what); }
    check(!l->live && !l->open && l->commands==commands,what);
}
static void failures(void){
    static Graph stranger;
    paramWords[2*BATCH+1]=0;screenActive=useMasks=0;initRuntime();
    refused("unknown graph",&stranger,0,0,1,0);
    refused("too many steps",&single,0,single.n+1,1,0);
    refused("reversed range",&single,11,10,1,0);
    for(got->refuse=1;got->refuse<3;got->refuse++) for(unsigned g=0;g<GRAPHS;g++) if(GRAPH(g)->n)
        refused("nil command or encoder",GRAPH(g),0,GRAPH(g)->n,g==SINGLE?1:4,got->refuse-1);
    got->refuse=0;
    // The only way nano_range can fail; the worker never slices while paused.
    if(!draftPath) return;
    nano_runtime.plans[0].range.paused=3001;
    refused("failed range",&single,0,single.n,1,1);
    initRuntime();
}
#endif
static uint64_t rng=88172645463325252ULL;
static unsigned rnd(unsigned n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (unsigned)(rng>>32)%n; }
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==4,"usage: test shard1 shard2 label");
        want=[Queue new];got=[Queue new];
        Info a=native_setup(argv,[FakeObject new],got),b=reference_setup(argv,[FakeObject new],want);
        require(!memcmp(&a,&b,sizeof a) && a.steps[SINGLE]>800,"graphs differ");
        uint64_t digests[]={native_digest(),reference_digest()};
        const unsigned tiles[]={0,8,48,64,96,128,a.historyTile},ends[]={2046,2047,2048,2049,2050,2051,2052,3000,CTX};
        for(unsigned g=0;g<GRAPHS;g++) if(a.steps[g]) for(unsigned round=0;round<(g==BLOCK?512u:g==SINGLE?160u:120u);round++){
            const unsigned n=a.steps[g];
            Case c={.graph=g,.steps=n};
            c.width=g==SINGLE?1:g==VERIFY4 || g==CONTEXT?1+round%4:g==BLOCK?round+1:g==DRAFT?16:1+round%8;
            c.end=(round/8)%3==2?c.width+rnd(CTX+1-c.width):MAX(c.width,ends[(round/8+round)%9]);
            for(unsigned v=0;v<6;v++){ // screen off/on/masked, speculation
                c.screen=v>=2 && a.screen;c.mask=v>=4 && a.mask;c.spec=g==COPY && (v&1);
                c.tile=g==BLOCK?tiles[rnd(7)]:0;
                c.first=0;c.steps=n;compare(c);
                if(g<=COPY){ c.steps=n-2;compare(c); }           // prompt without its head
                if(g==SINGLE){                                    // the two halves of NANO_LEAD
                    unsigned split=a.lead[1+(round+v)%39];
                    c.first=0;c.steps=split;compare(c);
                    c.first=split;c.steps=n;compare(c);
                }
            }
        }
        require(digests[0]==native_digest() && digests[1]==reference_digest(),"a graph changed");
#ifndef NANO_SLICE_C
        failures();
#endif
        printf("%-12s schedule %u, screen %u/%u: %llu cases identical (%llu concurrent, %llu with a replacement head)\n",
               argv[3],a.schedule,a.screen,a.mask,cases,concurrent,filters);
    }
    return 0;
}
#endif
