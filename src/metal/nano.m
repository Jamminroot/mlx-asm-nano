// Single-sequence NemoChonk Nano BF16 / MXFP4. Run from repository root.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../gguf.h"
#include <math.h>
#include <errno.h>
#include <unistd.h>
#include <sys/file.h>
#include <sys/sysctl.h>
#include <mach/mach.h>

typedef id<MTLBuffer> Buffer;
typedef struct { Buffer b; size_t off,stride; } Ref;
typedef enum { ONE, ROWS, DENSE_TILES, EXPERT_TILES, DRAFT_TILES, FOUR, ROUTE_ROWS, EXPERT_ROWS } Grid;
typedef struct {
    id<MTLComputePipelineState> pipeline;
    unsigned category;
    unsigned threads,group,n;
    Grid grid;
    unsigned char skipShort,parallel;
    Ref args[8];
} Step;
_Static_assert(sizeof(Ref)==24 && offsetof(Step,args)==32 && offsetof(Step,threads)==12 &&
               offsetof(Step,n)==20 && offsetof(Step,grid)==24 && sizeof(Step)==224 &&
               ONE==0 && ROWS==1 && DENSE_TILES==2 && EXPERT_TILES==3 &&
               DRAFT_TILES==4 && FOUR==5 && ROUTE_ROWS==6 && EXPERT_ROWS==7,"ASM Metal ABI");
extern void nano_dispatch(id<MTLComputeCommandEncoder>,const Step *,unsigned,unsigned,unsigned,size_t,size_t,unsigned);
extern void nano_waves(Step *,const Step *,unsigned,unsigned,unsigned,unsigned,unsigned);
_Static_assert(offsetof(Step,parallel)==29,"ASM wave layout");
typedef struct {
    Step steps[2048];
    unsigned n;
} Graph;
static void require(int ok,const char *msg);
static Graph single,block,shortBlock,copyBlock;
// Decode-order MoE for small prompts. Reuse the copy kernels with
// the full prompt's sorted slot list, not its eight-row route workspace.
static Graph denseExperts;
static unsigned denseStart[2048],denseSteps[2048];
static unsigned expertLimit,pairedPrompt,historyTile,activeHistoryTile;
enum { SHORT_INDEX=1, FUSE_GATES=2, WAVES=4, PAIR_UP=8, INDEX_WAVES=16 };
static unsigned schedule;
static int binaryWire;
static unsigned byteUp,dualSpan;
typedef struct { unsigned qkv,route,shared,finish; int rec,moe; } LayerSpan;
static LayerSpan spans[2][40];
static Graph scheduled[2];
static Graph headPack,screen,screen4,packGraph;
#ifdef NANO_HEAD6_COMPARE
static Graph hybridScreen[2],originalScreen[2];
#endif
static Ref margin,oracle;
static Ref ballots;
static Graph maskScreen;
static int maskedDraw,useMasks;
static int screenActive;
#define BATCH 512
static Ref order,hidden,map;
#define CTX 65536
static NSMutableDictionary *pipelines;
static Buffer states[80];
static unsigned nstates;
static Ref params,logits;
#ifdef NANO_ANE_BENCH
static Ref zeroStats;
#endif
#ifdef NANO_TRACE_MOE
static Ref traceUp[40],traceRoutes[40];
static FILE *traceFile;
static unsigned traceCycles;
#endif
static int profile,profileDecode;
static unsigned blockBody;
static int layer;
static id<MTLDevice> gpu;
static id<MTLLibrary> lib;
static gguf_file_t file,second;
_Static_assert(sizeof(gguf_file_t)==200 && offsetof(gguf_file_t,tensors)==192 &&
               offsetof(gguf_file_t,token_ptrs)==96 && offsetof(gguf_file_t,merge_ptrs)==128 &&
               sizeof(gguf_tensor_t)==64 && offsetof(gguf_tensor_t,offset)==56,"ASM GGUF ABI");
static void require(int ok,const char *msg) {
    if(!ok){ fprintf(stderr,"nano: %s\n",msg); exit(1); }
}
static inline void checkCompleted(id<MTLCommandBuffer> cmd){
    if(cmd.status!=MTLCommandBufferStatusCompleted)
        require(0,cmd.error.description.UTF8String ?: "command buffer did not complete");
}
static void reserveModel(void) {
    // Keep the lock across requests; the kernel releases it even after a crash.
    NSString *path=[NSHomeDirectory() stringByAppendingPathComponent:@".nano-native.lock"];
    int fd=open(path.fileSystemRepresentation,O_CREAT|O_RDWR|O_NOFOLLOW,0600);
    require(fd>=0 && !flock(fd,LOCK_EX|LOCK_NB),"Nano worker locked or lock unavailable");
    // Metal can release wired pages after the previous process has exited.
    mach_port_t host=mach_host_self();
    uint64_t reserve=(16ULL+(getenv("NANO_PACK")?5:0)+(getenv("NANO_SCREEN")?1:0)
                      +(getenv("NANO_DFLASH")?4:0))<<30;
#ifdef NANO_SPARSE_COMPARE
    if(getenv("NANO_SPARSE")) reserve+=28ULL*512*768*128*17;
#else
    if(getenv("NANO_SPARSE")) reserve+=getenv("NANO_SP_DUAL")?28ULL*512*768*128*17:1ULL<<30;
#endif
    for(unsigned waited=0;;){
        int level=0;
        size_t len=sizeof level;
        require(!sysctlbyname("kern.memorystatus_vm_pressure_level",&level,&len,NULL,0)
                && level==DISPATCH_MEMORYPRESSURE_NORMAL,"memory pressure not normal");
        vm_statistics64_data_t vm;
        mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
        require(host_statistics64(host,HOST_VM_INFO64,(host_info64_t)&vm,&count)==KERN_SUCCESS,
                "cannot read memory statistics");
        uint64_t available=((uint64_t)vm.free_count+MIN(vm.inactive_count,vm.external_page_count))*vm_page_size;
        if(available>=file.mmap_size+second.mmap_size+reserve) break;
        require(waited<15000,"insufficient memory for model, acceleration buffers and 16 GiB reserve");
        // Metal often returns the previous worker's pages in the first second.
        unsigned delay=waited<1000?50:250;
        usleep(delay*1000);
        waited+=delay;
    }
    static dispatch_source_t pressure;
    pressure=dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,0,
        DISPATCH_MEMORYPRESSURE_WARN|DISPATCH_MEMORYPRESSURE_CRITICAL,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0));
    require(pressure!=NULL,"memory monitor unavailable");
    dispatch_source_set_event_handler(pressure,^{
        const char msg[]="nano: memory pressure, stopping worker\n";
        write(STDERR_FILENO,msg,sizeof msg-1);
        _exit(75);
    });
    dispatch_resume(pressure);
}
static __attribute__((unused)) NSString *source(NSString *path) {
    NSString *s=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:NULL];
    require(s!=nil,path.UTF8String);
    return [s stringByReplacingOccurrencesOfString:@"\r\n" withString:@"\n"];
}
#if defined(NANO_DISPATCH_REFERENCE) || (defined(NANO_MTP_BENCH) && !defined(NANO_MTP_EMBED)) || defined(NANO_ANE_BENCH)
#define NANO_EXTERNAL_SHADERS
#else
extern const char *nano_shaders(unsigned flags);
_Static_assert(BATCH==512,"embedded shader batch");
#endif
static unsigned denseLimit;
#ifndef NANO_DISPATCH_REFERENCE
static void resetKernelCache(void);
#endif
static void compile(int testTree) {
#ifndef NANO_DISPATCH_REFERENCE
    if(pipelines) resetKernelCache();
#endif
#ifdef NANO_EXTERNAL_SHADERS
    NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
        @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
    s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@",BATCH,s];
    if(getenv("NANO_MQA_EXACT") || getenv("NANO_SHORT_EXACT"))
        s=[s stringByAppendingFormat:@"\n%@",source(@"src/metal/nano_mqa.metal")];
#endif
#ifdef NANO_DENSE_COMPARE
    denseLimit=BATCH;
    pairedPrompt=1;
#else
    denseLimit=getenv("NANO_SHORT_EXACT")?48:getenv("NANO_DENSE_SHORT")?40:0;
    pairedPrompt=getenv("NANO_SHORT_EXACT") && getenv("NANO_UP2");
#endif
#ifndef NANO_EXTERNAL_SHADERS
    unsigned mask=(getenv("NANO_MQA_EXACT") || getenv("NANO_SHORT_EXACT")) |
        (!!pairedPrompt<<1) | (!!denseLimit<<2) | (!!getenv("NANO_ESC12")<<3) |
        ((getenv("NANO_DFLASH") || testTree)<<4) | (!!getenv("NANO_SPARSE")<<5) |
        (!!getenv("NANO_HEAD6")<<6);
    const char *text=nano_shaders(mask);
    require(text!=NULL,"invalid embedded shader layout");
    NSString *s=[NSString stringWithUTF8String:text];
#else
    if(pairedPrompt) s=[s stringByAppendingFormat:@"\n%@",source(@"src/metal/nano_expert.metal")];
    if(denseLimit) s=[s stringByAppendingFormat:@"\n%@",source(@"src/metal/nano_dense.metal")];
    if(getenv("NANO_ESC12")) s=[s stringByAppendingFormat:@"\n%@",source(@"src/metal/nano_escape.metal")];
    if(getenv("NANO_DFLASH") || testTree)
        s=[s stringByAppendingFormat:@"\n%@\n%@",source(@"src/metal/nano_draft.metal"),source(@"src/metal/nano_gqa.metal")];
#ifdef NANO_MTP_BENCH
    s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_mtp.metal")];
    s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_mtp_sync.metal")];
#endif
    if(getenv("NANO_SPARSE")) s=[s stringByAppendingFormat:@"\n%@",source(@"src/metal/nano_sparse.metal")];
    if(getenv("NANO_HEAD6")) s=[s stringByAppendingFormat:@"\n%@",source(@"src/metal/nano_head6.metal")];
#ifdef NANO_ANE_BENCH
    s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_ane.metal")];
#endif
#endif
    NSError *err=nil;
    MTLCompileOptions *opts=[MTLCompileOptions new];
    opts.languageVersion=MTLLanguageVersion4_0;
#ifdef NANO_FRONTIER
    s=[@"#define NANO_FRONTIER 1\n" stringByAppendingString:s];
#endif
#ifdef NANO_LEX_COMPARE
    s=[@"#define NANO_LEX_COMPARE 1\n" stringByAppendingString:s];
#endif
#ifdef NANO_BRANCH_COMPARE
    s=[@"#define NANO_BRANCH_COMPARE 1\n" stringByAppendingString:s];
#endif
#if defined(NANO_MTP_BENCH) && defined(NANO_EXTERNAL_SHADERS)
    s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_fork_select.metal")];
    s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_fork_high.metal")];
    s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_yield957.metal")];
    s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_long41.metal")];
#ifdef NANO_NATIVE_MTP
    s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_fast43.metal")];
    if(getenv("NANO_QUANT")) s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_quant43.metal")];
    if(getenv("NANO_HEAD6")) s=[s stringByAppendingFormat:@"\n%@",source(@"bench/nano_vhead.metal")];
#endif
#endif
    lib=[gpu newLibraryWithSource:s options:opts error:&err];
    require(lib!=nil,err.description.UTF8String);
    pipelines=[NSMutableDictionary new];
}
#ifdef NANO_DISPATCH_REFERENCE
static Ref buf(size_t n) {
    Buffer b=[gpu newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
    require(b!=nil,"allocation failed");
    return (Ref){b,0,0};
}
static Ref scratch(size_t n) {
    Ref r=buf(BATCH*n); r.stride=n*4; return r;
}
static Ref state(size_t n) {
    Ref r=buf(8*n);
    require(nstates<80,"too many recurrent layers");
    states[nstates++]=r.b;
    return r;
}
#else
_Static_assert(MTLResourceStorageModeShared==0 && BATCH==512,"buffer allocation ABI");
extern Ref nano_buffer(id,size_t,unsigned,Buffer *,unsigned *);
static Ref allocate(size_t n,unsigned mode){
    Ref r=nano_buffer(gpu,n,mode,states,&nstates);
    require(r.b!=nil,"buffer allocation or recurrent state limit");
    return r;
}
static Ref buf(size_t n){return allocate(n,0);}
static Ref scratch(size_t n){return allocate(n,1);}
static Ref state(size_t n){return allocate(n,2);}
#endif
extern size_t nano_tensor_name(const char *,int,char *,size_t);
extern void *nano_copy(void *,const void *,size_t);
#ifndef NANO_DISPATCH_REFERENCE
#include "nano_weight.inc"
#else
static const gguf_tensor_t *lookup(const char *name,gguf_file_t **owner) {
    char key[128];
    require(nano_tensor_name(name,layer,key,sizeof key)<sizeof key,"tensor name overflow");
    const gguf_tensor_t *t=gguf_find_tensor(&file,key);
    if(owner) *owner=t?&file:&second;
    return t?:gguf_find_tensor(&second,key);
}
#define find(name) lookup(name,NULL)
static Ref weight(const char *name,unsigned type,size_t k,size_t n,size_t e) {
    gguf_file_t *g;
    const gguf_tensor_t *t=lookup(name,&g);
    require(t && t->ggml_type==type && t->dims[0]==k && (t->dims[1]?:1)==n &&
            (t->dims[2]?:1)==e && t->dims[3]<=1 && t->ndims<=4,name);
    size_t bytes=k*n*e;
    bytes=type==39?bytes/32*17:bytes*(type==0?4:2);
    size_t page=getpagesize(),off=g->data_offset+t->offset;
    require(off>=g->data_offset && off<=g->mmap_size && bytes<=g->mmap_size-off,name);
    size_t delta=off%page,len=(bytes+delta+page-1)/page*page;
    Buffer b=[gpu newBufferWithBytesNoCopy:(char *)g->mmap_base+off-delta length:len
                                options:MTLResourceStorageModeShared deallocator:nil];
    require(b!=nil,"Metal GGUF mapping failed");
    return (Ref){b,delta,0};
}
#endif
static id<MTLComputePipelineState> resolvePipeline(NSString *name){
    if(!pipelines[name]){
        NSError *err=nil;
        id<MTLFunction> f=[lib newFunctionWithName:name];
        require(f!=nil,name.UTF8String);
        MTLComputePipelineDescriptor *d=[MTLComputePipelineDescriptor new];
        d.computeFunction=f;
        pipelines[name]=[gpu newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&err];
        require(pipelines[name]!=nil,err.description.UTF8String);
    }
    return pipelines[name];
}
#ifdef NANO_DISPATCH_REFERENCE
#define pipelineFor resolvePipeline
#else
// Cache immutable name objects by identity. A miss still uses the Metal
// library's string-keyed dictionary, including for dynamically named tiles.
typedef struct { NSString *key; id<MTLComputePipelineState> pipeline; } NanoKernel;
static NanoKernel kernelCache[512];
static void resetKernelCache(void){
    for(unsigned i=0;i<512;i++) if(kernelCache[i].key){
        [kernelCache[i].key release];
        kernelCache[i]=(NanoKernel){nil,nil};
    }
}
extern id nano_kernel(NanoKernel *,NSString *,__typeof__(&resolvePipeline));
static id<MTLComputePipelineState> pipelineFor(NSString *name){
    return nano_kernel(kernelCache,name,resolvePipeline);
}
extern Step *nano_push(Graph *,id,unsigned,unsigned,const Ref *,unsigned,unsigned);
#endif
static void push(Graph *g,NSString *name,unsigned threads,unsigned group,Ref *args,unsigned n) {
#ifndef NANO_DISPATCH_REFERENCE
    if(!profile && !profileDecode){
        require(nano_push(g,pipelineFor(name),threads,group,args,n,ONE)!=NULL,"invalid dispatch");
        return;
    }
#endif
    require(g->n<2048 && n<=8 && threads%group==0,"invalid dispatch");
    Step *s=&g->steps[g->n++];
    s->skipShort=s->parallel=0;
    if(profile || profileDecode){
        if([name hasPrefix:@"grouped_"] || [name hasPrefix:@"tiled_"] || [name hasPrefix:@"expert_"]) s->category=1;
        else if([name hasPrefix:@"bf_"] || [name hasPrefix:@"packed_"] || [name isEqual:@"ssm_gates"]) s->category=2;
        else if([name hasPrefix:@"mqa"] || [name hasPrefix:@"index_"]) s->category=3;
        if(profileDecode && ((g==&single && [name isEqual:@"bf_mv"] && threads==262144*32) ||
                             [name hasPrefix:@"head_"] || [name hasPrefix:@"h6_"])) s->category=4;
    }
    s->pipeline=pipelineFor(name); s->threads=threads; s->group=group; s->n=n; s->grid=ONE;
    nano_copy(s->args,args,n*sizeof(Ref));
}
#include "nano_draft.inc"
static Graph expandTree,drawTree,commitTree,advanceTree,drawSingle,drawCopy;
static Ref treeCtl;
extern void nano_draw(uint64_t *states,unsigned *ctl,unsigned width,float radius);
extern void nano_init_draw(uint64_t *,unsigned *,unsigned,unsigned,unsigned,float,float,float);
static float proposalRadius;
extern int nano_credit(int balance,unsigned emitted,unsigned cycles,unsigned cost);
extern unsigned nano_window(unsigned window[2],unsigned cycles,unsigned hits,unsigned threshold);
extern unsigned nano_probe(const float *mass,float threshold,unsigned observations,unsigned misses);
static float probeThreshold,peakMass;
static unsigned pausedAt;
static id<MTLComputePipelineState> tapPipeline;
#ifdef NANO_MTP_BENCH
static unsigned mtpSkipTaps,mtpGather;
static Step mtpGatherStep,mtpLinearStep;
static unsigned mtpLinear,mtpPromptEnd;
#endif
extern float nano_peak(const float *z);
extern float nano_logf(float);
extern unsigned nano_candidates(const float *z,unsigned *out,float cutoff);
extern unsigned nano_suffix(const int32_t *ids,unsigned pos,unsigned *path,unsigned budget);
extern unsigned nano_prefix(const int32_t *a,const int32_t *b,unsigned n);
static unsigned drawCost;
static int treeEnabled,treeQueue,treeOverlap,gpuDraw;
static void treeCache(Ref data,unsigned words,int global){
    push(&commitTree,@"tree_cache",words,MIN(words,256u),
         (Ref[]){data,params,treeCtl,dfConfig(words,global)},4);
}
static void compactDraw(Graph *g,Ref live,int on){
    Step *s=g->steps;
    s[0].pipeline=pipelineFor(on?@"tree_live":@"tree_peaks");
    s[1].pipeline=pipelineFor(on?@"tree_compact":@"tree_sample");
    s[0].n=on?3:2;s[1].n=on?6:5;
    s[0].args[2]=s[1].args[5]=live;
}
#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_TREE_REFERENCE)
#include "nano_tree_plan.inc"
#endif
static void buildTree(void){
#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_TREE_REFERENCE)
    if(!profile && !profileDecode){buildTreeNative();return;}
#endif
    Ref lists=buf(3*256*32),top=buf(3*32),peaks=buf(2*2048),picks=buf(8*262144);
    push(&expandTree,@"tree_ranges",3*256*32,128,(Ref[]){proposals,lists},2);
    push(&expandTree,@"tree_merge",3*256,256,(Ref[]){proposals,lists,top},3);
    push(&expandTree,@"tree_expand",32,32,(Ref[]){proposals,selector,predBook,succBook,top,params,treeCtl},7);
    push(&drawTree,@"tree_peaks",262144,256,(Ref[]){logits,peaks},2);
    push(&drawTree,@"tree_sample",4*256,256,(Ref[]){logits,peaks,params,treeCtl,picks},5);
    push(&drawTree,@"tree_accept",1,1,(Ref[]){params,treeCtl},2);
    drawSingle.n=drawCopy.n=drawTree.n;
    nano_copy(drawSingle.steps,drawTree.steps,drawTree.n*sizeof(Step));
    nano_copy(drawCopy.steps,drawTree.steps,drawTree.n*sizeof(Step));
    if(getenv("NANO_LIVE")) compactDraw(&drawTree,buf(4*2048),1);
    drawSingle.steps[0].threads=65536;drawSingle.steps[1].threads=256;
    drawCopy.steps[0].threads=8*65536;drawCopy.steps[1].threads=8*256;
    treeCache(taps,15360/2,0);
    for(unsigned i=0;i<nstates;i++){
        unsigned size=states[i].length/8/16;
        push(&commitTree,@"tree_state",size,96,(Ref[]){{states[i],0,0},params,treeCtl,dfConfig(size,0)},4);
    }
    if(getenv("NANO_PREFETCH")){
        // Touch the leading context projection tiles while the independent
        // recurrent-state and KV relocations are in flight.
        unsigned threads=4*1024*1024/16;
        push(&commitTree,@"tree_prefetch",threads,128,
             (Ref[]){contextGraph.steps[0].args[1],buf(threads/32)},2);
    }
    push(&advanceTree,@"tree_advance",1,1,(Ref[]){params,treeCtl},2);
}
static void buildBlock(Graph *g,unsigned width,NSString *name,unsigned threads,unsigned group,Ref *args,unsigned n) {
    if([name isEqual:@"bf_mv"]){
        unsigned rows=threads/32;
        if(width==BATCH){
            if(rows%32==0) push(g,@"bf_prefill",rows,32,args,n);
            else push(g,@"bf_small",threads,group,args,n);
            g->steps[g->n-1].grid=DENSE_TILES;
        } else {
            push(g,width==VERIFY?@"bf_verify":@"bf_block",threads,group,args,n);
        }
    } else if([name hasPrefix:@"expert_"]){
        if(width==BATCH){
            int up=[name hasSuffix:@"up"];
            push(g,up?@"tiled_up":@"tiled_down",up?4096:768,32,
                 (Ref[]){args[0],args[1],args[2],map},4);
            g->steps[g->n-1].grid=EXPERT_TILES;
            return;
        }
        Ref a[]={args[0],args[1],args[2],args[3],order};
        NSString *kernel=[name hasSuffix:@"up"]?((byteUp&2)?@"byte_up_group":@"grouped_up"):@"grouped_down";
        push(g,kernel,threads*width,group,a,5);
        if(g==&copyBlock) g->steps[g->n-1].grid=EXPERT_ROWS;
    } else if([name isEqual:@"conv"] || [name isEqual:@"gdp"]){
        push(g,[name isEqual:@"conv"]?@"conv_block":@"gdp_block",threads,group,args,n);
    } else {
        push(g,name,threads,group,args,n);
        g->steps[g->n-1].grid=ROWS;
        if([name isEqual:@"select10"]){
            if(width==BATCH) push(g,@"route_map",512,512,(Ref[]){args[2],map,params},3);
            else push(g,@"group_routes",10*width,10*width,(Ref[]){args[2],order},2);
            if(g==&copyBlock) g->steps[g->n-1].grid=ROUTE_ROWS;
        }
    }
}
static void append(NSString *name,unsigned threads,unsigned group,Ref *args,unsigned n) {
    buildBlock(&block,BATCH,name,threads,group,args,n);
    buildBlock(&shortBlock,8,name,threads,group,args,n);
    if(draftPath){
        buildBlock(&verify,VERIFY,name,threads,group,args,n);
        buildBlock(&copyBlock,8,name,threads,group,args,n);
    }
    push(&single,(byteUp&1) && [name isEqual:@"expert_up"]?@"byte_up_single":name,threads,group,args,n);
}
#ifndef NANO_DISPATCH_REFERENCE
typedef struct {
    Graph *graphs[5];
    Ref *map,*order,*params;
    __typeof__(&pipelineFor) resolve;
    NSString *names[14];
} NanoBuilder;
static const NanoBuilder builder={
    {&block,&shortBlock,&verify,&copyBlock,&single},&map,&order,&params,pipelineFor,
    {@"bf_prefill",@"bf_small",@"bf_verify",@"bf_block",@"tiled_up",@"tiled_down",
     @"byte_up_group",@"grouped_up",@"grouped_down",@"conv_block",@"gdp_block",
     @"route_map",@"group_routes",@"byte_up_single"}
};
_Static_assert(offsetof(NanoBuilder,names)==72 && VERIFY==4,"builder ABI");
extern int nano_append(const NanoBuilder *,NSString *,unsigned,unsigned,Ref *,unsigned,unsigned,unsigned);
#endif
enum { ALL_GRAPHS=0,BLOCKS_ONLY=1,PROMPT_ONLY=2 };
static void fanout(NSString *name,unsigned threads,unsigned group,Ref *args,unsigned n,unsigned kind,unsigned mode){
#ifndef NANO_DISPATCH_REFERENCE
    if(!profile && !profileDecode){
        unsigned flags=byteUp | (!!draftPath<<2) | (mode<<3);
        require(nano_append(&builder,name,threads,group,args,n,kind,flags),"invalid graph fanout");
        return;
    }
#else
    (void)kind;
#endif
    if(mode==ALL_GRAPHS){append(name,threads,group,args,n);return;}
    buildBlock(&block,BATCH,name,threads,group,args,n);
    buildBlock(&shortBlock,8,name,threads,group,args,n);
    if(mode==BLOCKS_ONLY && draftPath){
        buildBlock(&verify,VERIFY,name,threads,group,args,n);
        buildBlock(&copyBlock,8,name,threads,group,args,n);
    }
}
static void decodeAttention(Ref q,Ref kv,Ref partial,Ref idx,Ref y){
    push(&single,@"mqa_part",16*32*32,128,(Ref[]){q,kv,partial,params,idx},5);
    push(&single,@"mqa_join",16*256,128,(Ref[]){partial,y},2);
    if(draftPath){
        for(unsigned j=0;j<2;j++){
            Graph *g=j?&copyBlock:&verify;
            push(g,@"mqa_part",16*32*32,128,(Ref[]){q,kv,partial,params,idx},5);
            g->steps[g->n-1].grid=ROWS;
            push(g,@"mqa_join",16*256,128,(Ref[]){partial,y},2);
            g->steps[g->n-1].grid=ROWS;
        }
    }
}
#define RUN_KIND(s) (!__builtin_strcmp(s,"bf_mv")?1:!__builtin_strcmp(s,"expert_up")?2: \
    !__builtin_strcmp(s,"expert_down")?3:!__builtin_strcmp(s,"conv")?4: \
    !__builtin_strcmp(s,"gdp")?5:!__builtin_strcmp(s,"select10")?6:0)
#define RUN(name,t,g,...) fanout(@#name,t,g,(Ref[]){__VA_ARGS__},sizeof((Ref[]){__VA_ARGS__})/sizeof(Ref),RUN_KIND(#name),ALL_GRAPHS)
#define W(name,k) weight(name,0,k,1,1)
extern int nano_router_pack(const void *,void *);
static void routeWidth(Step *s,unsigned width){
    require(width==1 || width==2 || width==4,"router batch width");
    s->pipeline=pipelineFor(width==4?@"router16_quad":width==2?@"router16_pair":@"router16");
    s->grid=width==1?ROWS:ONE;
    s->threads=512*32*(width==2?2:1);
}
#ifdef NANO_ROUTER_COMPARE
static Ref routerRefs[40][2];
static unsigned routerCount;
#endif
#ifndef NANO_DISPATCH_REFERENCE
typedef struct {
    const NanoBuilder *builder;
    Graph *pack;
    __typeof__(&buf) alloc;
    __typeof__(&weight) weight;
    unsigned flags,router,gate;
    NSString *names[6];
} NanoGates;
static NanoGates gatesPlan={&builder,&packGraph,buf,weight,0,0,0,
    {@"router",@"router16",@"bf_mv",@"pack_bf",@"packed_gates",@"ssm_gates"}};
_Static_assert(offsetof(NanoGates,names)==48,"gate plan ABI");
extern int nano_route_plan(const NanoGates *,Ref *);
extern int nano_gate_plan(const NanoGates *,Ref *,Ref *);
#endif
static void routeProjection(Ref x,Ref prob){
    Ref w=weight("ffn_gate_inp",0,3072,512,1);
#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_ROUTER_COMPARE)
    if(!profile && !profileDecode){
        int result=nano_route_plan(&gatesPlan,(Ref[]){w,x,prob});
        require(result,"invalid router graph");
        if(result==2 && draftPath && getenv("NANO_ROUTE_WIDTH"))
            routeWidth(&verify.steps[verify.n-1],atoi(getenv("NANO_ROUTE_WIDTH")));
        return;
    }
#endif
    if(getenv("NANO_ROUTER16")){
        Ref packed=buf(3072*512/2);
        if(nano_router_pack((const char *)w.b.contents+w.off,packed.b.contents)){
#ifdef NANO_ROUTER_COMPARE
            routerRefs[routerCount][0]=w;
            routerRefs[routerCount++][1]=packed;
#else
            [w.b release];
#endif
            RUN(router16,512*32,128,packed,x,prob);
            if(draftPath && getenv("NANO_ROUTE_WIDTH"))
                routeWidth(&verify.steps[verify.n-1],atoi(getenv("NANO_ROUTE_WIDTH")));
            return;
        }
        [packed.b release];
    }
    RUN(router,512*32,128,w,x,prob);
}
extern unsigned nano_pack_misses(const void *,unsigned);
extern unsigned nano_opt_misses_cfg;
// Frozen at build time. Keep compare/profile binaries on the old builder
// so they can still annotate and replace individual steps.
#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_PACK_AUTO_COMPARE)
typedef struct {
    const NanoBuilder *builder;
    Graph *pack;
    id device;
    unsigned flags,packing;
    NSString *names[12];
} NanoMatrix;
static NanoMatrix matrixPlan={&builder,&packGraph,nil,0,0,
    {@"bf_mv",@"pack_bf",@"packed_mv",@"packed_verify",@"packed_pair_mv",@"packed_pair_verify",
     @"row12_mv2",@"row12_verify2",@"esc12_columns",@"esc12_pack",@"esc12_mv",@"esc12_verify"}};
_Static_assert(offsetof(NanoMatrix,names)==32,"matrix ABI");
extern int nano_matrix(const NanoMatrix *,const Ref *,unsigned,unsigned);
static void initMatrix(void){
    matrixPlan.device=gpu;
    matrixPlan.flags=byteUp | (!!draftPath<<2);
    matrixPlan.packing=!!getenv("NANO_PACK") | (!!getenv("NANO_PACK_AUTO")<<1) |
        (!!getenv("NANO_ESC12")<<2) | (!!getenv("NANO_PACK2")<<3) | (!!getenv("NANO_ROW12")<<4);
}
#endif
static void mv(const char *name,Ref x,Ref y,unsigned k,unsigned n) {
    Ref cfg=buf(3);
    require(x.stride==4*k,"paired input stride");
    memcpy(cfg.b.contents,(unsigned[]){k,n,(unsigned)y.stride/4},12);
    Ref w=weight(name,30,k,n,1);
#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_PACK_AUTO_COMPARE)
    if(matrixPlan.device && !profile && !profileDecode){
        require(nano_matrix(&matrixPlan,(Ref[]){cfg,w,x,y},k,n),"matrix graph");
        return;
    }
#endif
    RUN(bf_mv,n*32,128,cfg,w,x,y);
    if(getenv("NANO_PACK") && n>=768){
        // The packed decoder also reads the 2-byte original on outliers.
        // Above ~25% fallback, reading plain BF16 costs less.
        unsigned misses=0;
        if(getenv("NANO_PACK_AUTO")){
            misses=nano_pack_misses((const char *)w.b.contents+w.off,k*n/128);
#ifdef NANO_PACK_AUTO_COMPARE
            fprintf(stderr,"pack_miss %d %s %u %u\n",layer,name,k*n,misses);
#else
            if(misses>=256){
                if(getenv("NANO_ESC12") && k%16==0 && n%8==0 && k*n%512==0){
                    Ref low=buf(k*n/4),high=buf(k*n/8),col=buf(k/4);
                    push(&packGraph,@"esc12_columns",k/16*256,256,(Ref[]){cfg,w,col},3);
                    push(&packGraph,@"esc12_pack",k*n/4,128,(Ref[]){cfg,w,low,high,col},5);
                    single.n--;
                    push(&single,@"esc12_mv",n*16,128,(Ref[]){cfg,w,x,y,low,high,col},7);
                    if(draftPath){
                        verify.n--;
                        push(&verify,@"esc12_verify",n*16,128,(Ref[]){cfg,w,x,y,low,high,col},7);
                    }
                }
                return;
            }
#endif
        }
        int pair=getenv("NANO_PACK2") && k%256==0;
        int twin=getenv("NANO_ROW12") && n%8==0;
        Ref low=buf(k*n/4),high=buf(k*n/8),base=buf(k*n/512);
        push(&packGraph,@"pack_bf",k*n/4,128,(Ref[]){w,low,high,base},4);
        single.n--;
        push(&single,twin?@"row12_mv2":pair?@"packed_pair_mv":@"packed_mv",n*(twin?16:32),128,(Ref[]){cfg,w,x,y,low,high,base},7);
#ifdef NANO_PACK_AUTO_COMPARE
        single.steps[single.n-1].category=2048+misses;
#endif
        if(draftPath){
            verify.n--;
            push(&verify,twin?@"row12_verify2":pair?@"packed_pair_verify":@"packed_verify",n*(twin?16:32),128,(Ref[]){cfg,w,x,y,low,high,base},7);
#ifdef NANO_PACK_AUTO_COMPARE
            verify.steps[verify.n-1].category=2048+misses;
#endif
        }
    }
}
static Ref gatePlanes[40];
static void recurrentGates(Ref x,Ref gate,Ref alpha,Ref beta){
#ifndef NANO_DISPATCH_REFERENCE
    if(!profile && !profileDecode && gatesPlan.gate){
        require(nano_gate_plan(&gatesPlan,(Ref[]){x,gate,alpha,beta},gatePlanes+layer),"invalid recurrent graph");
        return;
    }
#endif
    const unsigned n[]={1536,24,72};
    const char *names[]={"attn_gate","ssm_alpha","ssm_beta"};
    Ref y[]={gate,alpha,beta},cfg[3],w[3];
    for(unsigned i=0;i<3;i++){
        cfg[i]=buf(3);
        memcpy(cfg[i].b.contents,(unsigned[]){3072,n[i],n[i]},12);
        w[i]=weight(names[i],30,3072,n[i],1);
        Ref args[]={cfg[i],w[i],x,y[i]};
        fanout(@"bf_mv",n[i]*32,128,args,4,1,BLOCKS_ONLY);
    }
    if(getenv("NANO_GATE12")){
        enum { N=1536*3072 };
        Ref q=gatePlanes[layer]=buf((N+N/2+N/128)/4);
        push(&packGraph,@"pack_bf",N/4,128,(Ref[]){w[0],q,{q.b,N,0},{q.b,N+N/2,0}},4);
    }
    Ref q=gatePlanes[layer];
    push(&single,q.b?@"packed_gates":@"ssm_gates",1632*32,128,
         (Ref[]){q.b?q:cfg[0],w[0],x,gate,w[1],alpha,w[2],beta},8);
}
static Graph sparsePack;
#ifdef NANO_SPARSE_COMPARE
static int originalDown;
#endif
#if defined(NANO_DISPATCH_REFERENCE) || defined(NANO_SPARSE_COMPARE) || defined(NANO_TRACE_MOE) || defined(NANO_ANE_BENCH)
#define NANO_EXPERT_REFERENCE
static void sparseDown(Graph *g,unsigned width,Ref w,Ref ex,Ref up,Ref ids,Ref ord,Ref masks,Ref tmp,Ref down){
    unsigned nr=width*10;
#ifdef NANO_SPARSE_COMPARE
    g->steps[g->n-1].category=100;
#else
    g->n--; // Replace only the original down projection in this graph.
#endif
    push(g,@"sp_masks",nr*4096,256,(Ref[]){up,masks},2);
    push(g,dualSpan?@"sp_dual_span":@"sp_scalar",nr*768*(dualSpan?4:8),128,(Ref[]){w,ex,up,masks,ids,ord,tmp},7);
    push(g,@"sp_join",nr*768*32,128,(Ref[]){tmp,down},2);
    if(g==&copyBlock) for(unsigned i=g->n-3;i<g->n;i++) g->steps[i].grid=EXPERT_ROWS;
#ifdef NANO_SPARSE_COMPARE
    for(unsigned i=g->n-3;i<g->n;i++) g->steps[i].category=101;
#endif
}
#endif
// Compile two decode schedules from the real dispatch ranges. Within a
// wave Q/K/V write disjoint slices; routed experts use r and private
// scratch, while attention + shared FFN use x. Only write_hc joins them.
#ifndef NANO_DISPATCH_REFERENCE
#include "nano_decode_plan.inc"
#else
static void planDecode(Graph *src,unsigned verifier){
    Graph *dst=&scheduled[verifier];
    dst->n=src->n;
    nano_copy(dst->steps,src->steps,src->n*sizeof(Step));
    for(unsigned l=0;l<40;l++){
        LayerSpan h=spans[verifier][l];
        Step *s=src->steps,*d=dst->steps;
        unsigned gates=h.qkv+3;
        for(unsigned i=h.qkv;i<gates;i++){
            require(s[i].n>=4 && s[i].args[2].b==s[h.qkv].args[2].b &&
                    s[i].args[3].b==s[h.qkv].args[3].b &&
                    (i==h.qkv || s[i].args[3].off>s[i-1].args[3].off),"QKV schedule");
        }
        int indexWaves=!h.rec && (schedule&WAVES) && (schedule&INDEX_WAVES);
        if(indexWaves){
            // Independent key projection, query normalization and weights
            // read x alongside QKV. Their consumers form a second wave.
            Step *idx=s+gates;
            require(idx[0].pipeline==pipelines[@"cache_kv"] &&
                    idx[2].pipeline==pipelines[@"index_key"] &&
                    idx[3].pipeline==pipelines[@"index_query"] &&
                    idx[5].pipeline==pipelines[@"index_weights"],"index schedule");
            unsigned perm[]={1,3,5,0,2,4};
            for(unsigned i=0;i<6;i++){
                d[gates+i]=idx[perm[i]];
                d[gates+i].parallel=i!=3;
            }
        }
        if(verifier && h.rec && (schedule&FUSE_GATES)){
            Step *a=&s[gates];
            for(unsigned j=0;j<3;j++)
                require(a[j].pipeline==pipelines[@"bf_verify"] &&
                        a[j].threads==(unsigned[]){1536,24,72}[j]*32,"gate schedule");
            static Ref cfg;
            if(!cfg.b){
                cfg=buf(9);
                memcpy(cfg.b.contents,(unsigned[]){3072,1536,1536,3072,24,24,3072,72,72},36);
            }
            static Graph fusion;
            fusion.n=0;
            Ref q=gatePlanes[l];
            push(&fusion,q.b?@"packed_gates4":@"ssm_verify",1632*32,128,(Ref[]){q.b?q:cfg,a[0].args[1],a[0].args[2],a[0].args[3],
                a[1].args[1],a[1].args[3],a[2].args[1],a[2].args[3]},8);
            d[gates]=fusion.steps[0];
            d[gates+1].threads=d[gates+2].threads=0;
        }
        if(!h.moe){
            if(schedule&WAVES) for(unsigned j=h.qkv+1;j<gates+(h.rec?(verifier?3:1):0);j++) d[j].parallel=1;
            continue;
        }
        if(verifier && (schedule&PAIR_UP)){
            for(unsigned j=h.route;j<h.shared;j++){
                if(d[j].pipeline==pipelines[@"group_routes"]) d[j].pipeline=pipelineFor(@"pair_routes");
                if(d[j].pipeline==pipelines[@"grouped_up"]) d[j].pipeline=pipelineFor(@"paired_up");
            }
        }
        if(!(schedule&WAVES)) continue;
        require(d[h.qkv-1].pipeline==pipelines[@"read_hc"] &&
                d[h.qkv-2].pipeline==pipelines[@"read_hc"],"MoE input schedule");
        if(schedule&INDEX_WAVES) d[h.qkv-1].parallel=1;
        Step snapshot[48],*expert=d+h.route;
        unsigned n=h.shared-h.route;
        require(h.qkv<=h.route && h.shared<=h.finish && h.finish-h.qkv<48 && n>=4 && n<=24,"decode branch sizes");
        // The latent projection needs only r, not the top-10 selection.
        unsigned latent=verifier?3:2;
        require((expert[0].pipeline==pipelines[@"router"] || expert[0].pipeline==pipelines[@"router16"] ||
                 expert[0].pipeline==pipelines[@"router16_pair"] || expert[0].pipeline==pipelines[@"router16_quad"]) &&
                expert[1].pipeline==pipelines[@"select10"] &&
                expert[latent].args[2].b==expert[0].args[1].b,"router schedule");
        unsigned count=h.finish-h.qkv;
        nano_copy(snapshot,d+h.qkv,count*sizeof(Step));
        nano_waves(d+h.qkv,snapshot,count,h.route-h.qkv,h.shared-h.qkv,latent,
                   3+(h.rec?(verifier && !(schedule&FUSE_GATES)?3:1):0));
    }
}
#endif
static void draftTap(Ref s,unsigned tap){
    Ref read=tap==4?W("hc_head_read",3):W("hc_attn_read",3);
    if(getenv("NANO_TAP_NORM")){
        Ref norm=tap==4?W("output_norm",3072):W("attn_norm",3072);
        RUN(df_tap_norm,256,256,s,read,taps,dfConfig(tap,0),norm);
    }else RUN(df_tap,3072,256,s,read,taps,dfConfig(tap,0));
}
// The expert chain shares the decode route workspace but not the prompt
// scratch. Keep these references together across all 28 routed layers.
typedef struct { Ref prob,ids,latent,up,down,masks,partials,identity,promptMasks,scores; int sparse; } ExpertRefs;
static void buildExperts(const ExpertRefs *e,Ref r,Ref extra);
static void buildScreen(Ref output,Ref cfg);
#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_PACK_AUTO_COMPARE)
#define NANO_LAYER_PLAN
#include "nano_layers.inc"
#endif
static void build(void) {
#ifndef NANO_DISPATCH_REFERENCE
    gatesPlan.flags=byteUp | (!!draftPath<<2);
    gatesPlan.router=!!getenv("NANO_ROUTER16");
    gatesPlan.gate=getenv("NANO_GATE12")?2:1;
#endif
#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_PACK_AUTO_COMPARE)
    initMatrix();
#endif
#ifdef NANO_ANE_BENCH
    if(getenv("NANO_ZERO_STATS")) zeroStats=buf(40*4);
#endif
#ifdef NANO_LAYER_PLAN
    if(!profile && !profileDecode){buildNativeLayers();return;}
#endif
    layer=-1;
    params=buf(2*BATCH+2); logits=buf(8*262144); order=buf(160);
    map=buf(4+10*BATCH+4*(512+10*BATCH/16));
    Ref s=scratch(9216),x=scratch(3072),r=scratch(3072),a=scratch(16896),out=scratch(3072);
    Ref gate=scratch(1536),alpha=scratch(24),beta=scratch(72),zero=buf(BATCH*3072),extra=scratch(3072);
    Ref prob=scratch(512),ids=scratch(20),latent=scratch(768),up=scratch(40960),down=scratch(7680);
    int sparse=getenv("NANO_SPARSE")!=NULL;
    Ref masks={0},partials={0},identity={0};
    if(sparse){
        masks=buf(80*128);partials=buf(80*32*768);identity=buf(10);
        for(unsigned j=0;j<10;j++) ((unsigned *)identity.b.contents)[j]=j;
    }
    Ref emb=weight("token_embd",30,3072,262144,1);
    Ref output=weight("output",30,3072,262144,1),cfg=buf(3);
    if(draftPath) buildDraft(emb,output);
    if(treeEnabled) treeCtl=buf(48);
    memcpy(cfg.b.contents,(unsigned[]){3072,262144,262144},12);
    RUN(embed,3072,256,emb,s,params);
    Ref ik=scratch(128),ix=scratch(3072),iq=scratch(512),iw=scratch(4);
    Ref scores=scratch(CTX),indices=scratch(2048);
    // The serial block graph finishes attention before dispatching MoE.
    // Borrow score scratch only in that graph, never in concurrent decode.
    Ref promptMasks=scores;
    promptMasks.off=expertLimit*10*32*768*4;
    require(promptMasks.off+expertLimit*10*128*4<=scores.b.length,"prompt MoE scratch");
    Ref recurrent=scratch(1536),attention=scratch(4096),shared=scratch(4096),dense=scratch(12288);
    ExpertRefs experts={prob,ids,latent,up,down,masks,partials,identity,promptMasks,scores,sparse};
    unsigned tap=0;
    for(layer=0;layer<40;layer++){
        if(draftPath && (layer==1 || layer==11 || layer==20 || layer==30)){
            draftTap(s,tap);
            tap++;
        }
        int moe=find("hc_moe_read")!=NULL,rec=find("ssm_a")!=NULL;
        RUN(read_hc,256,256,s,W("hc_attn_read",3),W("attn_norm",3072),x);
        if(moe) RUN(read_hc,256,256,s,W("hc_moe_read",3),W("ffn_pre_exp_norm",3072),r);
        unsigned q=rec?3072:4096,k=rec?9216:256;
        Ref y=rec?recurrent:attention;
        Ref key={a.b,q*4,a.stride},value={a.b,(q+k)*4,a.stride};
        unsigned v=rec?4608:256;
        spans[0][layer]=(LayerSpan){.qkv=single.n,.rec=rec,.moe=moe};
        spans[1][layer]=(LayerSpan){.qkv=verify.n,.rec=rec,.moe=moe};
        mv("attn_q",x,a,3072,q);
        mv("attn_k",x,key,3072,k);
        mv("attn_v",x,value,3072,v);
        if(rec){
            recurrentGates(x,gate,alpha,beta);
            RUN(conv,16896,256,a,weight("ssm_conv1d",0,4,16896,1),state(16896*3),params);
            RUN(gdp,1536*32,128,a,alpha,beta,W("ssm_dt.bias",24),W("ssm_a",24),state(1536*128),y,params);
            RUN(gate_norm,24*32,128,y,gate,W("ssm_norm",1536));
        } else {
            Ref kv=buf(CTX*256);
            RUN(cache_kv,256,256,key,value,kv,params);
            Ref keys=buf(CTX*64);
            if(treeEnabled){ treeCache(kv,256,1);treeCache(keys,64,1); }
            mv("indexer.attn_k",x,ik,3072,128);
            RUN(index_key,128,128,ik,W("indexer.k_norm",128),W("indexer.k_norm.bias",128),keys,params);
            RUN(index_query,256,256,x,W("indexer.q_norm",3072),W("indexer.q_norm.bias",3072),ix);
            mv("indexer.attn_q_b",ix,iq,3072,512);
            RUN(index_weights,128,128,x,weight("indexer.proj",0,3072,4,1),iw);
            RUN(index_score,CTX*32,128,iq,keys,iw,scores,params);
            RUN(index_top,256,256,scores,indices,params);
            Graph *graphs[]={&single,&verify,&block,&shortBlock,&copyBlock};
            for(unsigned j=0;j<5;j++){
                Graph *g=graphs[j];
                if(!g->n) continue;
                require(g->n>=5 && g->steps[g->n-5].pipeline==pipelines[@"index_query"],"index range");
                for(unsigned k=g->n-5;k<g->n;k++) g->steps[k].skipShort=1;
            }
            Ref attnArgs[]={a,kv,y,params,indices};
            fanout(@"mqa",16*256,256,attnArgs,5,0,PROMPT_ONLY);
            // Index selection has consumed scores; reuse its storage for partials.
            decodeAttention(a,kv,scores,indices,y);
        }
        mv("attn_output",y,out,rec?1536:4096,3072);
        RUN(write_hc,3072,256,s,weight("hc_attn_mix",0,3,3,1),W("hc_attn_write",3),out,zero);
        if(!find("ffn_norm")){
            continue;
        }
        RUN(read_hc,256,256,s,W("hc_ffn_read",3),W("ffn_norm",3072),x);
        if(moe){
            spans[0][layer].route=single.n;spans[1][layer].route=verify.n;
            buildExperts(&experts,r,extra);
        }
        unsigned n=moe?4096:12288;
        spans[0][layer].shared=single.n;spans[1][layer].shared=verify.n;
        Ref ff=moe?shared:dense;
        mv(moe?"ffn_up_shexp":"ffn_up",x,ff,3072,n);
        RUN(activate,n,256,ff);
        mv(moe?"ffn_down_shexp":"ffn_down",ff,out,n,3072);
        spans[0][layer].finish=single.n;spans[1][layer].finish=verify.n;
        RUN(write_hc,3072,256,s,weight("hc_ffn_mix",0,3,3,1),W("hc_ffn_write",3),out,moe?extra:zero);
    }
    layer=-1;
    if(draftPath) draftTap(s,tap);
    hidden=scratch(3072);
    blockBody=block.n;
    RUN(read_hc,256,256,s,W("hc_head_read",3),W("output_norm",3072),hidden);
    RUN(bf_mv,262144*32,128,cfg,output,hidden,logits);
    if(treeEnabled) buildTree();
    buildScreen(output,cfg);
}
#ifndef NANO_EXPERT_REFERENCE
#include "nano_expert_plan.inc"
#else
static void buildExperts(const ExpertRefs *e,Ref r,Ref extra){
            Ref prob=e->prob,ids=e->ids,latent=e->latent,up=e->up,down=e->down;
            Ref masks=e->masks,partials=e->partials,identity=e->identity,promptMasks=e->promptMasks,scores=e->scores;
            routeProjection(r,prob);
            RUN(select10,32,32,prob,W("exp_probs_b.bias",512),ids);
            mv("ffn_latent_down",r,latent,3072,768);
            Ref wu=weight("ffn_up_exps",39,768,4096,512),wd=weight("ffn_down_exps",39,4096,768,512);
            RUN(expert_up,40960*8,128,wu,latent,up,ids);
            if(expertLimit){
                denseStart[block.n-1]=denseExperts.n;
                denseSteps[block.n-1]=1;
                Step exactUp=copyBlock.steps[copyBlock.n-1];
                exactUp.args[4]=(Ref){map.b,4,0};
                denseExperts.steps[denseExperts.n++]=exactUp;
                if(pairedPrompt){
                    push(&denseExperts,@"expert_exact_up2",256*128,128,(Ref[]){wu,latent,up,map},4);
                    denseExperts.steps[denseExperts.n-1].grid=EXPERT_TILES;
                }
            }
#ifdef NANO_TRACE_MOE
            if(traceFile){
                traceUp[layer]=buf(VERIFY*40960);
                traceRoutes[layer]=buf(VERIFY*20);
                push(&verify,@"trace_up",VERIFY*40960,256,(Ref[]){up,ids,traceUp[layer],traceRoutes[layer]},4);
            }
#endif
#ifdef NANO_ANE_BENCH
            if(zeroStats.b) push(&verify,@"zero_stats",VERIFY*40960,256,
                 (Ref[]){up,zeroStats,dfConfig(layer,0)},3);
#endif
            RUN(expert_down,7680*8,128,wd,up,down,ids);
            if(e->sparse){
                unsigned blocks=512*768*128;
                Ref w=buf(blocks*4),ex=buf(blocks/4);
                push(&sparsePack,@"sp_tile_pack",blocks/4,256,(Ref[]){wd,w,ex},3);
                if(!getenv("NANO_SP_DUAL")){
#ifdef NANO_SPARSE_COMPARE
                    block.steps[block.n-1].category=100;
#else
                    block.n--;
#endif
                    push(&block,@"sp_tiled_down",384,32,(Ref[]){w,up,down,map,ex},5);
                    block.steps[block.n-1].grid=EXPERT_TILES;
#ifdef NANO_SPARSE_COMPARE
                    block.steps[block.n-1].category=101;
#endif
                }
                sparseDown(&single,1,w,ex,up,ids,identity,masks,partials,down);
                sparseDown(&shortBlock,8,w,ex,up,ids,order,masks,partials,down);
                if(draftPath){
                    sparseDown(&verify,VERIFY,w,ex,up,ids,order,masks,partials,down);
                    sparseDown(&copyBlock,8,w,ex,up,ids,order,masks,partials,down);
                    if(expertLimit){
                        denseStart[block.n-1]=denseExperts.n;
                        denseSteps[block.n-1]=3;
                        Step *d=denseExperts.steps+denseExperts.n;
                        nano_copy(d,copyBlock.steps+copyBlock.n-3,3*sizeof(Step));
                        d[0].args[1]=d[1].args[3]=promptMasks;
                        d[1].args[5]=(Ref){map.b,4,0};
                        d[1].args[6]=d[2].args[0]=scores;
                        denseExperts.n+=3;
                    }
                }
            }
            RUN(reduce10,256,256,down,ids,W("ffn_routed_norm",768),latent);
            mv("ffn_latent_up",latent,extra,768,3072);
}
#endif
#if !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_HEAD6_COMPARE) && !defined(NANO_SCREEN_REFERENCE)
#include "nano_screen_plan.inc"
#define NANO_NATIVE_SCREEN
#endif
static void buildScreen(Ref output,Ref cfg){
#ifdef NANO_NATIVE_SCREEN
    if(!profile && !profileDecode){buildScreenNative(output,cfg);return;}
#endif
    if(getenv("NANO_SCREEN")){
        unsigned qrows=getenv("NANO_HEAD6")?65536:262144;
#ifdef NANO_HEAD6_COMPARE
        require(qrows==65536,"set NANO_HEAD6=1 for paired head comparison");
        qrows=262144;
#endif
        Ref q=buf(qrows*768),bounds=buf(262144*2),cut=buf(514*VERIFY);
        margin=buf(2); // temperature and log(min_p), rounded together with the peak
        push(&headPack,@"head_pack",qrows*32,128,(Ref[]){output,q,bounds},3);
        push(&screen,@"head_screen",qrows*32,128,(Ref[]){q,bounds,hidden,logits},4);
        push(&screen4,@"head_screen4",qrows*32,128,(Ref[]){q,bounds,hidden,logits},4);
        if(qrows<262144){
            unsigned rows=262144-qrows;
            Ref six=buf(rows*576),scales=buf(rows*6);
            push(&headPack,@"h6_pack",rows*32,128,(Ref[]){output,six,bounds,scales},4);
            push(&screen,@"h6_one",rows*32,128,(Ref[]){six,scales,hidden,logits},4);
            push(&screen4,@"h6_four",rows*32,128,(Ref[]){six,scales,hidden,logits},4);
            screen.steps[1].parallel=screen4.steps[1].parallel=1;
        }
        int exactCut=qrows<262144 && getenv("NANO_EXACT_CUT");
        push(&screen,exactCut?@"h6_cut":@"head_cut",65536,256,(Ref[]){logits,bounds,hidden,margin,cut},5);
        push(&screen,exactCut?@"h6_merge":@"head_merge",256,256,(Ref[]){cut,output,hidden,margin},exactCut?4:1);
        push(&screen,@"head_exact",262144,128,(Ref[]){cfg,output,hidden,logits,bounds,cut},6);
        if(getenv("NANO_MASKED")){
            ballots=buf(8192);
            maskScreen.n=screen.n-1;
            nano_copy(maskScreen.steps,screen.steps,maskScreen.n*sizeof(Step));
            push(&maskScreen,@"head_mask",262144,128,(Ref[]){cfg,output,hidden,logits,bounds,cut,ballots},7);
        }
        for(unsigned j=screen4.n;j<screen.n;j++){
            screen4.steps[j]=screen.steps[j];
            screen4.steps[j].grid=ROWS;
        }
        screen4.n=screen.n;
        if(getenv("NANO_CHECK_HEAD")){
            oracle=buf(262144*VERIFY);
            push(&screen,@"bf_mv",262144*32,128,(Ref[]){cfg,output,hidden,oracle},4);
            push(&screen4,@"bf_verify",262144*32,128,(Ref[]){cfg,output,hidden,oracle},4);
        }
#ifdef NANO_HEAD6_COMPARE
        unsigned rows=262144-65536;
        Ref six=buf(rows*576),scales=buf(rows*6),bounds6=buf(262144*2);
        push(&headPack,@"head_pack",65536*32,128,(Ref[]){output,q,bounds6},3);
        push(&headPack,@"h6_pack",rows*32,128,(Ref[]){output,six,bounds6,scales},4);
        for(unsigned v=0;v<2;v++){
            Graph *src=v?&screen4:&screen,*g=hybridScreen+v;
            originalScreen[v]=*src;
            g->steps[0]=src->steps[0];g->steps[0].threads=65536*32;g->n=1;
            push(g,v?@"h6_four":@"h6_one",rows*32,128,(Ref[]){six,scales,hidden,logits},4);
            g->steps[1].parallel=1;
            for(unsigned i=1;i<src->n;i++){
                Step *s=&g->steps[g->n++];*s=src->steps[i];
                for(unsigned j=0;j<s->n;j++) if(s->args[j].b==bounds.b) s->args[j]=bounds6;
                if(getenv("NANO_EXACT_CUT") && i==1) s->pipeline=pipelineFor(@"h6_cut");
                if(getenv("NANO_EXACT_CUT") && i==2){
                    s->pipeline=pipelineFor(@"h6_merge");s->n=4;
                    s->args[1]=output;s->args[2]=hidden;s->args[3]=margin;
                }
            }
        }
#endif
    }
}
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> scorePipeline;
// Worker buffers are retained for the graph lifetime. Standalone tests
// replace params between cases, so they use the uncached path.
static unsigned *paramWords,*controlWords,*ballotWords;
static float *logitWords;
static inline unsigned *hostParams(void){
    return paramWords ?: (unsigned *)params.b.contents;
}
static id<MTLComputePipelineState> promptMQA,mqaTile[5];
static id<MTLComputePipelineState> denseTile,tensorPrompt;
#ifdef NANO_DENSE_COMPARE
static unsigned denseMode;
#endif
static void initPromptMQA(void){
    for(unsigned n=1;n<=4;n*=2){
        id<MTLComputePipelineState> p=pipelineFor([NSString stringWithFormat:@"mqa_exact%u",n]);
        if(p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<1024) return;
        mqaTile[n]=p;
    }
    promptMQA=pipelineFor(@"mqa");
}
// Only linear prompt rows. Sparse queries each have an independent list.
extern void nano_prompt_mqa(id,const Ref *,unsigned,unsigned,id const *);
static void promptAttention(id<MTLComputeCommandEncoder> enc,const Ref *a,unsigned rows,unsigned maxTile){
#ifndef NANO_DISPATCH_REFERENCE
    nano_prompt_mqa(enc,a,rows,maxTile,mqaTile);
#else
    const unsigned *p=(const unsigned *)((const char *)a[3].b.contents+a[3].off);
    unsigned dense=p[1]<2048?MIN(rows,2048-p[1]):0;
    const unsigned stride[]={16896*4,0,4096*4,8,2048*4};
    for(unsigned at=0;at<rows;){
        unsigned n=at>=dense?1:MIN(maxTile,dense-at);
        if(n==3) n=2;
        unsigned count=((n==1?rows:dense)-at)/n;
        [enc setComputePipelineState:mqaTile[n]];
        for(unsigned j=0;j<5;j++)
            [enc setBuffer:a[j].b offset:a[j].off+at*stride[j] atIndex:j];
        [enc dispatchThreadgroups:MTLSizeMake(16,count,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
        at+=n*count;
    }
#endif
}
#ifdef NANO_SUBMIT
typedef struct {
    id<MTLComputePipelineState> pipeline;
    unsigned n,scope,x,y,group,pad;
    Buffer buffers[8];
    NSUInteger offsets[8];
} NanoDispatch;
_Static_assert(sizeof(NanoDispatch)==160 && offsetof(NanoDispatch,buffers)==32 &&
               offsetof(NanoDispatch,offsets)==96,"ARM64 dispatch layout");
extern void nano_submit(id<MTLComputeCommandEncoder>,const NanoDispatch *,unsigned,unsigned);
typedef struct {
    Graph *g,*filter;
    unsigned first,steps,width,shortCtx,n;
    NanoDispatch records[2064];
    id<MTLIndirectCommandBuffer> icb;
    id<MTLResource> resources[2064*8];
    unsigned reads,writes;
} NanoTape;
static NanoTape tapes[12];
static unsigned tapeCount,useTape;
static id<MTLResidencySet> staticWeights;
static int isMappedWeight(Buffer b){
    uintptr_t p=(uintptr_t)b.contents;
    return p-(uintptr_t)file.mmap_base<file.mmap_size || p-(uintptr_t)second.mmap_base<second.mmap_size;
}
static void initStaticWeights(void){
    NSError *err=nil;
    MTLResidencySetDescriptor *desc=[MTLResidencySetDescriptor new];
    staticWeights=[gpu newResidencySetWithDescriptor:desc error:&err];
    [desc release];
    require(staticWeights!=nil,err.description.UTF8String);
    // Only after all packing passes have completed. Never add the released
    // sparsePack input, or make unreferenced GGUF regions resident.
    Graph *packed[]={&packGraph,&sparsePack,&headPack};
    for(unsigned i=0;i<3;i++) for(unsigned k=0;k<packed[i]->n;k++){
        Step *s=packed[i]->steps+k;
        for(unsigned j=1;j<s->n;j++) [staticWeights addAllocation:s->args[j].b];
    }
    Graph *graphs[]={scheduled,scheduled+1,&screen,&screen4};
    for(unsigned i=0;i<4;i++) for(unsigned k=0;k<graphs[i]->n;k++){
        Step *s=graphs[i]->steps+k;
        if(!s->threads) continue;
        for(unsigned j=0;j<s->n;j++){
            Buffer b=s->args[j].b;
            if(b && isMappedWeight(b)) [staticWeights addAllocation:b];
        }
    }
    [staticWeights commit];
    fprintf(stderr,"immutable residency %lu allocations %llu bytes\n",
            (unsigned long)staticWeights.allocationCount,(unsigned long long)staticWeights.allocatedSize);
}
static void buildIndirect(NanoTape *a){
    MTLIndirectCommandBufferDescriptor *d=[MTLIndirectCommandBufferDescriptor new];
    d.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
    d.inheritBuffers=NO;d.inheritPipelineState=NO;d.maxKernelBufferBindCount=8;
    a->icb=[gpu newIndirectCommandBufferWithDescriptor:d maxCommandCount:a->n options:0];
    [d release];
    require(a->icb!=nil,"indirect command allocation");
    static NSMutableDictionary *indirect;
    if(!indirect) indirect=[NSMutableDictionary new];
    NSMutableSet *seen=[NSMutableSet set];
    for(unsigned i=0;i<a->n;i++){
        NanoDispatch *r=a->records+i;
        if(!r->x) continue; // index_score uses the current context length.
        NSString *name=[pipelines allKeysForObject:r->pipeline].firstObject;
        require(name!=nil,"indirect pipeline lookup");
        if(!indirect[name]){
            NSError *err=nil;
            MTLComputePipelineDescriptor *desc=[MTLComputePipelineDescriptor new];
            desc.computeFunction=[[lib newFunctionWithName:name] autorelease];
            desc.supportIndirectCommandBuffers=YES;
            id<MTLComputePipelineState> ps=[gpu newComputePipelineStateWithDescriptor:desc
                options:0 reflection:nil error:&err];
            [desc release];
            require(ps!=nil,err.description.UTF8String);
            indirect[name]=[ps autorelease];
        }
        id<MTLIndirectComputeCommand> cmd=[a->icb indirectComputeCommandAtIndex:i];
        if(r->scope) [cmd setBarrier];else [cmd clearBarrier];
        [cmd setComputePipelineState:indirect[name]];
        for(unsigned j=0;j<r->n;j++){
            Buffer b=r->buffers[j];
            [cmd setKernelBuffer:b offset:r->offsets[j] atIndex:j];
            if([seen containsObject:b]) continue;
            [seen addObject:b];
            if([staticWeights containsAllocation:b])
                a->resources[a->reads++]=b;
            else a->resources[2064*8-1-a->writes++]=b;
        }
        [cmd concurrentDispatchThreadgroups:MTLSizeMake(r->x,r->y,1)
                    threadsPerThreadgroup:MTLSizeMake(r->group,1,1)];
    }
    fprintf(stderr,"ICB %u commands %u mapped %u scratch\n",a->n,a->reads,a->writes);
}
static void replayIndirect(id<MTLComputeCommandEncoder> enc,NanoTape *a,unsigned scoreGroups){
    if(!a->icb) buildIndirect(a);
    if(useTape==2 && a->reads) [enc useResources:a->resources count:a->reads usage:MTLResourceUsageRead];
    if(a->writes) [enc useResources:a->resources+2064*8-a->writes count:a->writes
                         usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    unsigned start=0;
    if(!a->shortCtx) for(unsigned i=0;i<a->n;i++) if(!a->records[i].x){
        if(i>start) [enc executeCommandsInBuffer:a->icb withRange:NSMakeRange(start,i-start)];
        nano_submit(enc,a->records+i,1,scoreGroups);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        start=i+1;
    }
    if(start<a->n) [enc executeCommandsInBuffer:a->icb withRange:NSMakeRange(start,a->n-start)];
}
#endif
typedef struct {
    Step *start,*stop,*filter,*filterEnd;
    id<MTLComputePipelineState> score,tap;
    unsigned end,width,scope,skipIndex,paused,probe;
} NanoRange;
_Static_assert(offsetof(NanoRange,end)==48 && offsetof(NanoRange,probe)==68 &&
               offsetof(Step,skipShort)==28 && BATCH==512,"ASM range ABI");
extern int nano_range(id<MTLComputeCommandEncoder>,const NanoRange *);
typedef struct {
    NanoRange range;
    Step *head,*experts;
    unsigned *start,*count;
    id tensor,dense,mqa;
    id const *tiles;
    unsigned paired;
} NanoPrompt;
_Static_assert(offsetof(NanoPrompt,head)==72 && offsetof(NanoPrompt,paired)==136,"prompt ABI");
extern int nano_prompt(id,const NanoPrompt *);
static void encodeRange(id<MTLComputeCommandEncoder> enc,Graph *g,unsigned first,unsigned steps,unsigned end,unsigned width,unsigned probe,Step *linearRead){
    int planned=(g==&single || g==&verify) && schedule && scheduled[g==&verify].n==g->n;
    Step *list=planned?scheduled[g==&verify].steps:g->steps;
    int barrier=0;
    // A prompt tail consumes all rows but projects only the final hidden
    // state. A speculative copy needs a head per row for verification.
    int tail=g==&copyBlock && !hostParams()[2*BATCH+1];
    Graph *filter=screenActive && steps==g->n?(g==&single || tail?&screen:g==&verify?&screen4:NULL):NULL;
    if(filter==&screen && useMasks) filter=&maskScreen;
#if !defined(NANO_SUBMIT) && !defined(NANO_SPARSE_COMPARE) && !defined(NANO_DISPATCH_REFERENCE)
#ifndef NANO_MTP_BENCH
    if(binaryWire && (g==&block || g==&shortBlock || tail) && !first && !probe && !pausedAt &&
       !linearRead && (steps==g->n || steps+2==g->n) && (g!=&block || blockBody+2==g->n)){
        int head=g!=&shortBlock && steps==g->n;
        int experts=g==&block && width<=MAX(expertLimit,activeHistoryTile);
        NanoPrompt p={{list,list+steps-2*head,filter?filter->steps:NULL,
            filter?filter->steps+filter->n:NULL,scorePipeline,tapPipeline,end,width,
            0,!!(schedule&SHORT_INDEX),0,0},head?single.steps+single.n-2:NULL,
            experts?denseExperts.steps:NULL,denseStart,denseSteps,
            g==&block && width<=MAX(denseLimit,activeHistoryTile)?tensorPrompt:nil,
            denseTile,tail?nil:promptMQA,mqaTile,pairedPrompt};
        require(nano_prompt(enc,&p),"invalid prompt dispatch");
        return;
    }
#endif
    if(g!=&block && g!=&shortBlock && !tail && !linearRead
#ifdef NANO_MTP_BENCH
       && !mtpSkipTaps && !(g==&commitTree && mtpGather)
#endif
    ){
        NanoRange range={list+first,list+steps-!!filter,filter?filter->steps:NULL,
            filter?filter->steps+filter->n:NULL,scorePipeline,tapPipeline,end,width,
            planned && (schedule&WAVES)?MTLBarrierScopeBuffers:0,
            !!(schedule&SHORT_INDEX),pausedAt,probe};
        require(nano_range(enc,&range),"invalid Metal dispatch range");
        return;
    }
#endif
#ifdef NANO_SUBMIT
    NanoTape *tape=NULL;
    // Only scheduled decode has immutable bindings. Paused taps, prompt
    // tails and changing widths outside this graph keep the normal encoder.
    if(useTape && planned && !pausedAt && !probe && !profileDecode && !profile){
        for(unsigned t=0;t<tapeCount;t++){
            NanoTape *a=tapes+t;
            if(a->g==g && a->filter==filter && a->first==first && a->steps==steps &&
               a->width==width && a->shortCtx==(end<=2048)){
                if(useTape>=2) replayIndirect(enc,a,(end+3)/4);
                else nano_submit(enc,a->records,a->n,(end+3)/4);
                return;
            }
        }
        if(tapeCount<12){
            tape=&tapes[tapeCount++];
            tape->g=g;tape->filter=filter;tape->first=first;tape->steps=steps;
            tape->width=width;tape->shortCtx=end<=2048;tape->n=0;
        }
    }
#endif
    for(unsigned j=first;j<steps+(filter?filter->n-1:0);j++){
        int head=(g==&block && blockBody && j>=blockBody) || (tail && j>=g->n-2);
        Step *s=filter && j>=steps-1?&filter->steps[j-steps+1]:
                head?&single.steps[single.n-(g->n-j)]:&list[j];
        if(linearRead && j==g->n-2) s=linearRead;
        if(!s->threads) continue;
        if(g==&block && width<=MAX(expertLimit,activeHistoryTile) && denseSteps[j]){
            unsigned at=denseStart[j]+(pairedPrompt && denseSteps[j]==1);
            encodeRange(enc,&denseExperts,at,at+denseSteps[j],end,width,0,NULL);
            continue;
        }
        // bf_prefill has one 32-thread group per 32 outputs. The exact
        // tile computes 16 outputs per 128 threads and 8 prompt rows.
        if(g==&block && width<=MAX(denseLimit,activeHistoryTile) && s->pipeline==tensorPrompt){
            [enc setComputePipelineState:denseTile];
            for(unsigned b=0;b<s->n;b++)
                [enc setBuffer:s->args[b].b offset:s->args[b].off atIndex:b];
            for(unsigned r=0;r<1+(unsigned)(probe && s->category==probe);r++)
                [enc dispatchThreadgroups:MTLSizeMake(s->threads/16,(width+7)/8,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            continue;
        }
        if(s->pipeline==promptMQA && (g==&block || g==&shortBlock)){
            for(unsigned r=0;r<1+(unsigned)(probe && s->category==probe);r++)
                promptAttention(enc,s->args,width,4);
            continue;
        }
        if(planned && (schedule&WAVES) && !s->parallel) barrier=1;
#ifdef NANO_MTP_BENCH
        if(mtpSkipTaps && s->pipeline==tapPipeline) continue;
        if(g==&commitTree && s->args[0].b==taps.b){
            if(mtpGather) s=&mtpGatherStep;
            else if(mtpSkipTaps) continue;
        }
#endif
        if(s->skipShort && (schedule&SHORT_INDEX) && end<=2048) continue;
        if(s->pipeline==scorePipeline && end<=2048) continue;
#if !defined(NANO_SUBMIT) && !defined(NANO_SPARSE_COMPARE) && !defined(NANO_DISPATCH_REFERENCE)
        size_t tapOffset=0;
        if(pausedAt && s->pipeline==tapPipeline){
            require(end>=pausedAt+width && end-pausedAt<=BATCH && s->n>=3,"paused draft range");
            tapOffset=(end-width-pausedAt)*15360*2;
        }
        size_t firstOffset=head && j==g->n-2?s->args[0].stride*(width-1):0;
        nano_dispatch(enc,s,width,s->pipeline==scorePipeline?(end+3)/4:0,
                      barrier?MTLBarrierScopeBuffers:0,firstOffset,tapOffset,
                      1+(unsigned)(probe && s->category==probe));
        barrier=0;
#else
#ifdef NANO_SUBMIT
        NanoDispatch *rec=NULL;
        if(tape){
            require(tape->n<2064 && s->n<=8,"dispatch tape bounds");
            rec=&tape->records[tape->n++];
            rec->pipeline=s->pipeline;rec->n=s->n;
            rec->scope=barrier?MTLBarrierScopeBuffers:0;
        }
#endif
        if(barrier){ [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; barrier=0; }
#ifdef NANO_SPARSE_COMPARE
        if(s->category==(originalDown?101:100)) continue;
#endif
        [enc setComputePipelineState:s->pipeline];
        for(unsigned b=0;b<s->n;b++){
            Ref r=s->args[b];
            if(pausedAt && b==2 && s->pipeline==tapPipeline){
                // A rejected copy suffix is overwritten by the next draw.
                // end is the absolute exclusive position even when encoded ahead.
                require(end>=pausedAt+width && end-pausedAt<=BATCH,"paused draft range");
                r.off+=(end-width-pausedAt)*15360*2;
            }
            if(head && j==g->n-2 && b==0) r.off+=r.stride*(width-1);
#ifdef NANO_SUBMIT
            if(rec){rec->buffers[b]=r.b;rec->offsets[b]=r.off;}
#endif
            [enc setBuffer:r.b offset:r.off atIndex:b];
        }
        unsigned group=s->group,groups=s->threads/group;
        if(s->pipeline==scorePipeline){
            groups=(end+3)/4;
        }
        unsigned batch=1;
        switch(s->grid){
            case ONE: break;
            case ROWS: batch=width; break;
            case FOUR: batch=4; break;
            case DRAFT_TILES: batch=(width+15)/16; break;
            case DENSE_TILES: batch=(width+31)/32; break;
            case EXPERT_TILES: batch=MIN(512u,10*width)+10*width/16; break;
            case ROUTE_ROWS: group=10*width; break;
            case EXPERT_ROWS: groups=groups/8*width; break;
        }
#ifdef NANO_SUBMIT
        if(rec){rec->x=s->pipeline==scorePipeline?0:groups;rec->y=batch;rec->group=group;}
#endif
        for(unsigned r=0;r<1+(unsigned)(probe && s->category==probe);r++)
            [enc dispatchThreadgroups:MTLSizeMake(groups,batch,1)
                threadsPerThreadgroup:MTLSizeMake(group,1,1)];
#endif
    }
}
static void encodeSteps(id<MTLComputeCommandEncoder> enc,Graph *g,unsigned steps,unsigned end,unsigned width,unsigned probe){
    encodeRange(enc,g,0,steps,end,width,probe,NULL);
}
static id<MTLCommandBuffer> encodeSlice(Graph *g,unsigned first,unsigned steps,unsigned end,unsigned width,unsigned probe){
    id<MTLCommandBuffer> cmd=[queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc=(schedule&WAVES) && (g==&single || g==&verify)?
        [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]:[cmd computeCommandEncoder];
    Step *linearRead=NULL;
#ifdef NANO_MTP_BENCH
    // Only linear target commands, including prepared single-token slices.
    // Tree verification enters through encodeSteps and uses mtp_gather.
    if(mtpLinear && end>mtpPromptEnd && (g==&single || g==&copyBlock || g==&verify))
        linearRead=&mtpLinearStep;
#endif
    encodeRange(enc,g,first,steps,end,width,probe,linearRead);
    if(gpuDraw && steps==g->n && (g==&single || g==&copyBlock || g==&verify || g==&block)){
        if((schedule&WAVES) && (g==&single || g==&verify)){
            [enc endEncoding];
            enc=[cmd computeCommandEncoder];
        }
        Graph *draw=g==&copyBlock?&drawCopy:g==&verify?&drawTree:&drawSingle;
        encodeSteps(enc,draw,draw->n,end,1,0);
    }
    [enc endEncoding];
    return cmd;
}
static id<MTLCommandBuffer> encodeGraph(Graph *g,unsigned steps,unsigned end,unsigned width,unsigned probe){
    return encodeSlice(g,0,steps,end,width,probe);
}
static Graph shortDraft;
static Graph mlpDraft,bodyDraft,bodyPack;
static Graph fusedDraft[7];
static unsigned draftFuse;
static unsigned bodyMode;
static int earlyDraft,shortHead;
static id<MTLCommandBuffer> earlyCmd[2];
static unsigned earlyCount;
#ifndef NANO_DISPATCH_REFERENCE
#include "nano_body_plan.inc"
#else
static void initShortDraft(void){
    shortDraft.n=draftGraph.n;
    nano_copy(shortDraft.steps,draftGraph.steps,draftGraph.n*sizeof(Step));
    unsigned at=shortDraft.n-2;
    Step *proj=&draftGraph.steps[at];
    require(proj->args[3].b==proposals.b && headPack.n,"unexpected draft projection");
    shortDraft.n=at;
    push(&shortDraft,@"df_short_head",DRAFT_VOCAB*32,128,
         (Ref[]){headPack.steps[0].args[1],headPack.steps[0].args[2],proj->args[2],proposals},4);
    shortDraft.steps[shortDraft.n++]=draftGraph.steps[at+1];
}
static void initBodyDraft(void){
    id grouped=getenv("NANO_GQA") && getenv("NANO_BODY8")?pipelineFor(@"df_gqa3"):nil;
    // Variant graphs share all buffers and packed matrices. The original
    // graph remains available for the linear and full precision controls.
    unsigned attention=0,mlps=0,matrices=0;
    Ref qkv={0},qkvScale={0};
    unsigned qkvEnd=0;
    for(unsigned j=0;j<shortDraft.n;j++){
        Step step=shortDraft.steps[j];
        if(step.pipeline==pipelines[@"df_attn"]) attention++;
        // The fifth layer needs K/V for all positions but only four query
        // outputs. Subsequent convolutions are causal. GEMMs still use a
        // full hardware tile; unused rows never feed the selected prefix.
        if(attention==5 && step.grid==ROWS) step.grid=FOUR;
        Step quantized=step;
        if(grouped && attention<5 && step.pipeline==pipelines[@"df_attn"]){
            quantized.pipeline=grouped;
            quantized.threads=8*256;
        }
        int mlp=0;
        if(step.pipeline==pipelines[@"df_mm"] && j+2<shortDraft.n){
            unsigned *cfg=step.args[0].b.contents;
            unsigned k=cfg[0],n=cfg[1];
            mlp=k==12288 || n==12288;
            mlps+=mlp;matrices++;
            if(mlp || getenv("NANO_BODY8")){
                Ref q,scale;
                // Adjacent Q/K/V use subranges of one allocation. Each
                // pack dispatch and the unfused graph bind the same slice.
                if(getenv("NANO_DF_FUSE") && n==3072 && k==3072 &&
                   shortDraft.steps[j+1].pipeline==step.pipeline && shortDraft.steps[j+1].threads==1024){
                    qkv=buf(5120*3072/4);qkvScale=buf(5120);qkvEnd=j+2;
                }
                if(qkv.b && j<=qkvEnd){
                    unsigned off=j==qkvEnd?4096:j+1==qkvEnd?3072:0;
                    require(k==3072 && n==(off?1024:3072),"draft QKV layout");
                    q=(Ref){qkv.b,off*3072,0};scale=(Ref){qkvScale.b,off*4,0};
                }else{ q=buf(k*n/4);scale=buf(n); }
                push(&bodyPack,@"ctx_pack",n*32,128,(Ref[]){step.args[1],q,scale,dfConfig(k,0)},4);
                push(&bodyDraft,@"df_mm8",n,32,(Ref[]){step.args[0],q,step.args[2],step.args[3],scale},5);
                quantized=bodyDraft.steps[--bodyDraft.n];
                quantized.grid=DRAFT_TILES;
            }
        }
        mlpDraft.steps[mlpDraft.n++]=mlp?quantized:step;
        bodyDraft.steps[bodyDraft.n++]=quantized;
    }
    require(mlps==15 && matrices==45 && attention==5,"draft matrix layout");
}
#endif
static void initFusedDraft(void){
    for(unsigned mask=1;mask<=7;mask++){
#ifndef NANO_FUSE_COMPARE
        if(mask!=draftFuse) continue;
#endif
        Graph *g=fusedDraft+mask-1;
        unsigned replaced=0;
        for(unsigned i=0;i<bodyDraft.n;i++){
            Step *s=bodyDraft.steps+i;
            if(i+2<bodyDraft.n && s->pipeline==pipelines[@"df_mm8"] &&
               s[1].pipeline==s->pipeline && s[0].args[2].b==s[1].args[2].b){
                if((mask&1) && s[0].threads==3072 && s[1].threads==1024){
                    require(s[2].threads==1024 && s[2].pipeline==s->pipeline &&
                            s[2].args[1].b==s[0].args[1].b,"draft QKV bindings");
                    push(g,@"df_qkv8",5120,32,(Ref[]){s[0].args[2],s[0].args[1],s[0].args[4],
                          s[0].args[3],s[1].args[3],s[2].args[3]},6);
                    i+=2;replaced++;continue;
                }
                if((mask&2) && s[0].threads==12288 && s[1].threads==12288){
                    require(s[2].pipeline==pipelines[@"df_gate"],"draft MLP bindings");
                    push(g,@"df_swiglu8",12288,32,(Ref[]){s[0].args[2],s[0].args[1],s[1].args[1],
                          s[0].args[4],s[1].args[4],s[0].args[3]},6);
                    i+=2;replaced++;continue;
                }
            }
            Step *dst=g->steps+g->n++;
            *dst=*s;
            if((mask&4) && s->pipeline==pipelines[@"df_mm8"]){
                unsigned *cfg=s->args[0].b.contents;
                require(cfg[0]==3072 || (cfg[0]==12288 && cfg[1]==3072),"fixed draft width");
                dst->pipeline=pipelineFor(cfg[0]==3072?@"df_fixed_small":@"df_fixed_down");
            }
        }
        require(replaced==5*((mask&1)+((mask>>1)&1)),"missing draft fusion");
    }
}
#ifdef NANO_GAPS
#include "../../bench/nano_gaps.inc"
#else
#define GAP_TIME(name)
#endif
static Graph *proposalGraph(void){
    Graph *g=bodyMode==2?&bodyDraft:bodyMode==1?&mlpDraft:shortHead?&shortDraft:&draftGraph;
#ifdef NANO_MTP_BENCH
    require(!mtpOnly,"no DFlash2 graph in NANO_MTP_ONLY");
#endif
    if(bodyMode==2 && draftFuse) g=fusedDraft+draftFuse-1;
    return g;
}
static void encodeProposals(id<MTLComputeCommandEncoder> enc,unsigned bound){
    Graph *g=proposalGraph();
    if(earlyDraft){
#ifdef NANO_GAPS
        gapEarly[earlyCount][0]=gapNow();
#endif
        // CPU builds the large verifier while the GPU runs the draft.
        // The same command queue orders reads of the shared tree metadata.
        id<MTLCommandBuffer> cmd=[queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> first=[cmd computeCommandEncoder];
        encodeSteps(first,g,g->n,bound,16,0);
        encodeSteps(first,&expandTree,expandTree.n,bound,1,0);
        [first endEncoding];
        earlyCmd[earlyCount++]=cmd;
#ifdef NANO_GAPS
        gapEarly[earlyCount-1][1]=gapNow();
#endif
        [cmd commit];
    }else{
        encodeSteps(enc,g,g->n,bound,16,0);
        encodeSteps(enc,&expandTree,expandTree.n,bound,1,0);
    }
}
#ifdef NANO_ANE_BENCH
#include "../../bench/nano_ane.inc"
#endif
#ifdef NANO_MTP_BENCH
static unsigned mtpMode;
static unsigned mtpDirect,mtpEarly,mtpCollect;
static void mtpPromptRows(id<MTLCommandBuffer> cmd,unsigned end,unsigned width);
static void mtpPropose(id<MTLComputeCommandEncoder> enc,unsigned pos);
#endif
static id<MTLCommandBuffer> treeCycle(unsigned bound){
#ifdef NANO_ANE_BENCH
    if(aneReady && aneContext) return contextCycle(bound);
#endif
    id<MTLCommandBuffer> cmd=[queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
#ifdef NANO_ANE_BENCH
    if(aneReady){
        runSplitDraft(enc,bound);
        encodeSteps(enc,&expandTree,expandTree.n,bound,1,0);
    }
    else
#endif
#ifdef NANO_MTP_BENCH
    if(mtpMode){
#ifdef NANO_GAPS
        if(mtpEarly) gapEarly[earlyCount][0]=gapNow();
#endif
        mtpPropose(enc,bound-VERIFY);
        if(mtpEarly){
            [enc endEncoding];
            earlyCmd[earlyCount++]=cmd;
#ifdef NANO_GAPS
            gapEarly[earlyCount-1][1]=gapNow();
#endif
            [cmd commit];
            cmd=[queue commandBufferWithUnretainedReferences];
            enc=[cmd computeCommandEncoder];
        }
    }
    else
#endif
        encodeProposals(enc,bound);
    if(schedule&WAVES){
        [enc endEncoding];
        enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    encodeSteps(enc,&verify,verify.n,bound,VERIFY,0);
    if(schedule&WAVES){
        [enc endEncoding];enc=[cmd computeCommandEncoder];
    }
    encodeSteps(enc,&drawTree,drawTree.n,bound,1,0);
    if(treeOverlap){
        [enc endEncoding];
        enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    encodeSteps(enc,&commitTree,commitTree.n,bound,1,0);
    if(treeOverlap){
        [enc endEncoding];
        enc=[cmd computeCommandEncoder];
    }
    Graph *context=useGpuContext?&gpuContext:&contextGraph;
#ifdef NANO_MTP_BENCH
    if(!mtpMode)
#endif
    encodeSteps(enc,context,context->n,bound,VERIFY,0);
    encodeSteps(enc,&advanceTree,advanceTree.n,bound,1,0);
    [enc endEncoding];
#ifdef NANO_ANE_BENCH
    if(aneReady) submitSplitDraft();
#endif
    return cmd;
}
static id<MTLCommandBuffer> prepared,preparedLead;
static unsigned prepareUntil,leadLayers;
static void dropPrepared(void){
    [preparedLead release];preparedLead=nil;
    [prepared release];prepared=nil;
}
static void checkHead(unsigned rows){
    for(unsigned row=0;row<rows;row++){
        float *z=(float *)logits.b.contents+row*262144,*ref=(float *)oracle.b.contents+row*262144;
        float peak=nano_peak(ref);
        require(isfinite(peak),"invalid oracle logits");
        const float *threshold=margin.b.contents;
        float cutoff=fmaf(threshold[0],threshold[1],peak);
        unsigned count=0;
        for(unsigned i=0;i<262144;i++){
            if(isfinite(z[i])) count++;
            if(ref[i]>=cutoff) require(z[i]==ref[i],"screened head mismatch");
        }
        fprintf(stderr,"rescored %u\n",count);
    }
}
enum { APPEND_CONTEXT=1, APPEND_MTP=2 };
typedef struct {
    id<MTLCommandBuffer> prepared,lead;
    Graph *draft,*verify,*single,*block;
    __typeof__(&encodeSlice) encode;
    unsigned until,split;
} NanoChain;
_Static_assert(offsetof(NanoChain,until)==56 && offsetof(Graph,n)==2048*224,"chain ABI");
extern int nano_chain(NanoChain *,Graph *,unsigned,unsigned,unsigned);
static void executeChain(Graph *g,unsigned steps,unsigned end,int append) {
    GAP_TIME(begin);
#ifdef NANO_GAPS
    int ahead=prepared!=nil;
#endif
    // Differential GPU profile: duplicate only idempotent writes, in place,
    // at the actual layer's inputs and routes. Never replay recurrent updates.
    unsigned probe=profile && g==&block?(end/BATCH)%4:0;
    if(profileDecode && g==&single && steps==g->n) probe=end%5;
    unsigned width=hostParams()[2*BATCH];
#if !defined(NANO_GAPS) && !defined(NANO_MTP_BENCH)
    if(binaryWire && !append && !profile && !profileDecode && !oracle.b){
        NanoChain c={prepared,preparedLead,&draftGraph,&verify,&single,&block,
                     encodeSlice,prepareUntil,leadLayers?spans[0][leadLayers].qkv:0};
        require(nano_chain(&c,g,steps,end,width),"Metal command chain failed");
        prepared=c.prepared;preparedLead=c.lead;
        return;
    }
#endif
    int filter=screenActive && oracle.b && steps==g->n &&
               (g==&single || g==&verify || (g==&copyBlock && !hostParams()[2*BATCH+1]));
    id<MTLCommandBuffer> lead=[preparedLead autorelease];
    preparedLead=nil;
    id<MTLCommandBuffer> cmd=prepared?[prepared autorelease]:encodeGraph(g,steps,end,width,probe);
    prepared=nil;
#ifdef NANO_MTP_BENCH
    if(append&APPEND_MTP) mtpPromptRows(cmd,end,width);
#endif
    if(append&APPEND_CONTEXT){
        require(!pausedAt,"cannot append paused draft context");
        // A separate serial encoder preserves the target -> taps -> draft KV
        // dependency even when the previous encoder used concurrent waves.
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        encodeSteps(enc,&contextGraph,contextGraph.n,end,width,0);
        [enc endEncoding];
    }
    if(lead) [lead commit];
    GAP_TIME(submit);
    [cmd commit];
    // Encode, but do not enqueue, the next step while the GPU runs. The
    // shared token/position buffer is written only after this step completes.
    if(g==&draftGraph){
        prepared=[encodeGraph(&verify,verify.n,end+VERIFY,VERIFY,0) retain];
    }else if(prepareUntil>end && steps==g->n && (g==&single || g==&block)){
        // Both buffers are encoded during the preceding GPU step. Commit
        // neither until sampling and suffix lookup select this exact path.
        unsigned split=leadLayers?spans[0][leadLayers].qkv:0;
        if(split) preparedLead=[encodeGraph(&single,split,end+1,1,0) retain];
        prepared=[encodeSlice(&single,split,single.n,end+1,1,0) retain];
    }
    [cmd waitUntilCompleted];
#ifdef NANO_GAPS
    double ready=gapNow();
    const char *kind=g==&contextGraph?"ctx":end<=gapPrompt?"prompt":
                     g==&single?"single":g==&copyBlock?"copy8":g==&verify?"verify4":"linear";
    if(lead) gapAdd("lead",lead,begin,begin,0,1);
    gapAdd(kind,cmd,lead?submit:begin,submit,ready,ahead);
#endif
    if(lead){
        [lead waitUntilCompleted];
        checkCompleted(lead);
    }
    checkCompleted(cmd);
    if(profileDecode && (g==&verify || g==&draftGraph || g==&contextGraph))
        fprintf(stderr,"%s %.4f\n",g==&verify?"verify":g==&draftGraph?"draft":"context",1000*(cmd.GPUEndTime-cmd.GPUStartTime));
    if(filter) checkHead(g==&verify?width:1);
    if(profile && g==&block)
        fprintf(stderr,"gpu %u %u %.4f\n",end,probe,1000*(cmd.GPUEndTime-cmd.GPUStartTime));
    if(profileDecode && g==&single && steps==g->n)
        fprintf(stderr,"decode %u %u %.4f\n",end,probe,1000*(cmd.GPUEndTime-cmd.GPUStartTime));
}
static void execute(Graph *g,unsigned steps,unsigned end){
    executeChain(g,steps,end,0);
}
#include "nano_checks.inc"
#ifdef NANO_NATIVE_MTP
#include "../../bench/nano_vhead.inc"
#endif
// Exercise sparse selection at the context boundary without loading the weights.
static void testIndex(void){
    Ref scores=scratch(CTX),indices=scratch(2048);
    params=buf(2*BATCH+2);
    ((unsigned *)params.b.contents)[2*BATCH]=32;
    RUN(index_top,256,256,scores,indices,params);
    for(unsigned t=0;t<32;t++){
        unsigned n=t==0?2049:t==1?4099:CTX-t+2;
        ((unsigned *)params.b.contents)[2*t+1]=n-1;
        unsigned *s=(unsigned *)scores.b.contents+CTX*t;
        for(unsigned j=0;j<n;j++) s[j]=t==3?42:(j*2654435761u)>>(t%4*8);
    }
    execute(&block,block.n,CTX);
    for(unsigned t=0;t<32;t++){
        unsigned n=((unsigned *)params.b.contents)[2*t+1]+1;
        unsigned *s=(unsigned *)scores.b.contents+CTX*t;
        unsigned *idx=(unsigned *)indices.b.contents+2048*t;
        uint64_t low=UINT64_MAX,high=0;
        unsigned k=0;
        for(unsigned j=0;j<n;j++){
            uint64_t key=((uint64_t)s[j]<<32)|(UINT32_MAX-j);
            if(k<2048 && j==idx[k]){ k++; low=MIN(low,key); }
            else high=MAX(high,key);
        }
        require(k==2048 && high<low,"sparse attention top-k mismatch");
    }
    puts("Metal sparse attention: 32/32 masks exact (2049..65536, including ties)");
}
static void testAttention(void){
    params=buf(2*BATCH+2);
    Ref q=buf(4096),kv=buf(CTX*256),idx=buf(2048),y=buf(4096),ref=buf(4096);
    uint32_t seed=29;
    for(unsigned i=0;i<4096;i++){
        seed=seed*1664525+1013904223;
        ((float *)q.b.contents)[i]=(int32_t)seed*0x1p-30f;
    }
    for(unsigned i=0;i<CTX*512;i++){
        seed=seed*1664525+1013904223;
        ((__fp16 *)kv.b.contents)[i]=(int32_t)seed*0x1p-30f;
    }
    Ref partial=buf(16*32*65*4);
    unsigned lengths[]={1,7,32,129,1023,2048,2049,5082,CTX};
    for(unsigned t=0;t<sizeof lengths/sizeof lengths[0];t++){
        unsigned n=lengths[t];
        ((unsigned *)params.b.contents)[1]=n-1;
        ((unsigned *)params.b.contents)[2*BATCH]=1;
        for(unsigned i=0;i<2048;i++) ((unsigned *)idx.b.contents)[i]=(i+1)*MAX(n,2048u)/2048-1;
        single.n=0;
        push(&single,@"mqa",16*256,256,(Ref[]){q,kv,ref,params,idx},5);
        decodeAttention(q,kv,partial,idx,y);
        execute(&single,single.n,n);
        double err=0,sum=0;
        for(unsigned i=0;i<4096;i++){
            double a=((float *)ref.b.contents)[i],d=((float *)y.b.contents)[i]-a;
            sum+=a*a;err+=d*d;
        }
        printf("MQA %u rel L2 %.8g\n",n,sqrt(err/sum));
        require(err<sum*1e-10,"decode attention mismatch");
    }
}
static void testExperts(void){
    const unsigned width=73;
    params=buf(2*BATCH+2);
    ((unsigned *)params.b.contents)[2*BATCH]=width;
    map=buf(4+10*BATCH+4*(512+10*BATCH/16));
    {
        // Real QKV output stride, two row tiles, separate single-token oracle.
        unsigned padded=(width+31)/32*32;
        Ref cfg=buf(3),w=buf(3072*256/2),x=buf(3072*padded),y=buf(16896*padded),ref=buf(256);
        memcpy(cfg.b.contents,(unsigned[]){3072,256,16896},12);
        uint32_t seed=19;
        for(unsigned j=0;j<3072*256;j++){
            seed=seed*1664525+1013904223;
            ((uint16_t *)w.b.contents)[j]=0x3c00+(seed>>22)+((seed&1)<<15);
        }
        for(unsigned j=0;j<3072*width;j++){
            seed=seed*1664525+1013904223;
            ((float *)x.b.contents)[j]=(int32_t)seed*0x1p-31f;
        }
        push(&block,@"bf_prefill",256,32,(Ref[]){cfg,w,x,y},4);
        block.steps[0].grid=DENSE_TILES;
        execute(&block,1,width);
        block.n=0;
        double err=0,sum=0;
        for(unsigned j=0;j<width;j++){
            single.n=0;
            push(&single,@"bf_mv",256*32,128,(Ref[]){cfg,w,{x.b,j*3072*4,0},ref},4);
            execute(&single,1,1);
            for(unsigned k=0;k<256;k++){
                double a=((float *)ref.b.contents)[k],d=((float *)y.b.contents)[16896*j+k]-a;
                sum+=a*a;err+=d*d;
            }
        }
        printf("dense rel L2 %.8g\n",sqrt(err/sum));
        require(err<sum*1e-9,"dense projection mismatch");
    }
    Ref routes=buf(width*20);
    for(unsigned i=0;i<width;i++) for(unsigned k=0;k<10;k++)
        ((unsigned *)routes.b.contents)[20*i+k]=(k+(i%5)*3)%24;
    push(&block,@"route_map",512,512,(Ref[]){routes,map,params},3);
    execute(&block,1,width);
    for(unsigned up=0;up<=1;up++){
        unsigned K=up?768:4096,N=up?4096:768;
        unsigned rows=width*10;
        Ref w=buf(24*K*N/32*17/4),x=buf(rows*K),y=buf(rows*N),ref=buf(rows*N);
        unsigned char *bytes=w.b.contents;
        uint32_t seed=67;
        for(size_t i=0;i<w.b.length;i++){
            seed=seed*1664525+1013904223;
            bytes[i]=i%17?(seed>>24):116+(seed>>29);
        }
        for(unsigned j=0;j<rows*K;j++){
            seed=seed*1664525+1013904223;
            ((float *)x.b.contents)[j]=(int32_t)seed*0x1p-31f;
        }
        Ref identity=buf(rows);
        for(unsigned j=0;j<rows;j++) ((unsigned *)identity.b.contents)[j]=j;
        block.n=0;
        push(&block,up?@"grouped_up":@"grouped_down",rows*N*8,128,(Ref[]){w,x,ref,routes,identity},5);
        push(&block,up?@"tiled_up":@"tiled_down",N,32,(Ref[]){w,x,y,map},4);
        block.steps[1].grid=EXPERT_TILES;
        execute(&block,2,width);
        double sum=0,err=0;
        for(unsigned i=0;i<rows*N;i++){
            double a=((float *)ref.b.contents)[i],d=((float *)y.b.contents)[i]-a;
            sum+=a*a; err+=d*d;
        }
        printf("expert %s rel L2 %.8g\n",up?"up":"down",sqrt(err/sum));
        require(err<sum*1e-9,"expert projection mismatch");
        if(up){
            block.n=0;
            push(&block,@"byte_up_group",rows*N*8,128,(Ref[]){w,x,y,routes,identity},5);
            execute(&block,1,width);
            require(!memcmp(ref.b.contents,y.b.contents,rows*N*4),"byte grouped up mismatch");
            block.n=0;
            push(&block,@"expert_up",10*N*8,128,(Ref[]){w,x,ref,routes},4);
            push(&block,@"byte_up_single",10*N*8,128,(Ref[]){w,x,y,routes},4);
            execute(&block,2,1);
            require(!memcmp(ref.b.contents,y.b.contents,10*N*4),"byte single up mismatch");
            puts("MXFP4 byte decode exact");
        }
        if(!up && getenv("NANO_SPARSE")){
            Ref packed=buf(24*768*128*4),ex=buf(24*768*128/4);
            Ref out=buf(rows*N),masks=buf(rows*128),tmp=buf(rows*32*N);
            block.n=0;
            push(&block,@"sp_tile_pack",24*768*128/4,256,(Ref[]){w,packed,ex},3);
            push(&block,@"sp_tiled_down",384,32,(Ref[]){packed,x,out,map,ex},5);
            block.steps[1].grid=EXPERT_TILES;
            execute(&block,block.n,width);
            require(!memcmp(out.b.contents,y.b.contents,rows*N*4),"transposed prefill mismatch");
            for(unsigned i=0;i<rows*K;i++){
                if(i<K || (i>=2*K && checkValue()<0.68f)) ((float *)x.b.contents)[i]=0;
            }
            block.n=0;
            push(&block,@"grouped_down",rows*N*8,128,(Ref[]){w,x,ref,routes,identity},5);
            push(&block,@"sp_masks",rows*4096,256,(Ref[]){x,masks},2);
            push(&block,dualSpan?@"sp_dual_span":@"sp_scalar",rows*768*(dualSpan?4:8),128,(Ref[]){packed,ex,x,masks,routes,identity,tmp},7);
            push(&block,@"sp_join",rows*768*32,128,(Ref[]){tmp,out},2);
            execute(&block,block.n,width);
            require(!memcmp(out.b.contents,ref.b.contents,rows*N*4),"sparse expert down mismatch");
            puts("Sparse MXFP4: prefill and down projection bit-exact");
        }
    }
}
#include "nano_tekken.inc"
#ifdef NANO_LEX_COMPARE
// A row index is local to the draft head. The bilinear selector, proposal
// metadata, target, KV cache and tokenizer always use original Tekken IDs.
static Ref lexIds[3],lexQuant[3],lexScale[3];
static void initLex(void){
    require(bodyDraft.n && getenv("NANO_BODY8") && treeEnabled && !draftFuse,"lex comparison requires body8 tree");
    static Graph packs;
    lexQuant[0]=headPack.steps[0].args[1];
    lexScale[0]=headPack.steps[0].args[2];
    static uint8_t kind[262144];
    unsigned cyr=0;
    for(unsigned i=0;i<262144;i++){
        unsigned flags=0;
        for(unsigned j=tek.offset[i];j<tek.offset[i+1];j++){
            uint8_t b=tek.raw[j];
            if(b<128) continue;
            if((b==0xd0 || b==0xd1) && j+1<tek.offset[i+1] && (tek.raw[j+1]&192)==128){
                flags|=1;j++;
            }else flags|=2;
        }
        kind[i]=i<1256?0:flags;
        cyr+=kind[i]==1;
    }
    require(cyr<DRAFT_VOCAB-1256,"Cyrillic budget");
    for(unsigned mode=0;mode<3;mode++){
        lexIds[mode]=buf(DRAFT_VOCAB);
        unsigned *map=lexIds[mode].b.contents,n=0,latin=0;
        for(unsigned i=0;i<262144 && n<DRAFT_VOCAB;i++){
            if(mode && kind[i]>1) continue;
            if(mode==2 && !kind[i] && latin==DRAFT_VOCAB-cyr) continue;
            map[n++]=i;
            latin+=!kind[i];
        }
        require(n==DRAFT_VOCAB,"short draft vocabulary");
        fprintf(stderr,"lex %u ASCII/control/bytes %u other %u last %u\n",mode,latin,n-latin,map[n-1]);
        if(!mode) continue;
        lexQuant[mode]=buf(DRAFT_VOCAB*768);
        lexScale[mode]=buf(DRAFT_VOCAB*2);
        push(&packs,@"df_lex_pack",DRAFT_VOCAB*32,128,
             (Ref[]){headPack.steps[0].args[0],lexIds[mode],lexQuant[mode],lexScale[mode]},4);
    }
    execute(&packs,packs.n,0);
    expandTree.steps[2].n=8;
}
static void selectLex(unsigned mode){
    require(mode<3 && lexIds[mode].b,"invalid draft lexicon");
    Step *s=&bodyDraft.steps[bodyDraft.n-2];
    require(s->pipeline==pipelines[@"df_short_head"],"unexpected draft head");
    s->args[0]=lexQuant[mode];s->args[1]=lexScale[mode];
    expandTree.steps[2].args[7]=lexIds[mode];
}
#endif
static int32_t sequences[2][CTX+1],*ids=sequences[0],*history=sequences[1];
static unsigned encode(NSArray *parts) {
    // Tekken chat adds BOS during tokenization, outside the rendered template.
    require(file.bos_id==1,"unexpected Tekken BOS");
    ids[0]=file.bos_id;
    unsigned n=1;
    for(id part in parts){
        if(n>=CTX) return 0;
        if([part isKindOfClass:NSNumber.class]){
            if([part unsignedIntValue]>=file.vocab_size) return 0;
            ids[n++]=[part intValue];
            continue;
        }
        if(![part isKindOfClass:NSString.class]) return 0;
        NSString *s=part;
        if(!s.length) continue;
        NSUInteger bytes=[s lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
        const uint8_t *raw=(const uint8_t *)s.UTF8String;
        if(!raw || !bytes || bytes>UINT32_MAX) return 0;
        unsigned added=tekEncode(raw,(unsigned)bytes,ids+n,CTX-n-1);
        if(!added) return 0;
        n+=added;
    }
    return n;
}

#include "nano_sample.inc"
typedef struct __attribute__((packed,aligned(4))) {
    uint32_t magic,bytes,limit;
    uint64_t seed;
    Sampling sampling;
    uint8_t parts[];
} NanoWire;
_Static_assert(sizeof(NanoWire)==44 && offsetof(NanoWire,sampling)==20,"NAS1 header");
extern const NanoWire *nano_receive(void);
extern unsigned nano_parts(const TekTable *,const uint8_t *,const uint8_t *,size_t,int32_t *,unsigned);
extern int nano_control(unsigned,unsigned);
static void control(unsigned kind,unsigned value){
    require(nano_control(kind,value)>0,"worker control pipe");
}
static unsigned wirePrompt(const NanoWire *w){
    return nano_parts(&tek,tekClass,w->parts,w->bytes,ids,CTX);
}
_Static_assert(BATCH==512 && sizeof(sig_atomic_t)==4,"ASM parameter and signal layout");

static unsigned previous;
// Canonical v15 history: prefill each input turn independently and replay
// assistant rows using the same reduction order as verified generation.
// Only reserved IDs delimit turns; a literal "[/INST]" is ordinary text.
typedef struct {
    unsigned span,assistant,eos,tile,remain,width,tail,activeTile;
} NanoSpanState;
_Static_assert(sizeof(NanoSpanState)==32 && offsetof(NanoSpanState,remain)==16,"ASM prompt layout");
extern unsigned nano_prompt_step(const int32_t *,unsigned,unsigned,NanoSpanState *,unsigned);
extern unsigned nano_prompt_width(unsigned,unsigned,unsigned *);
static int draftCacheValid;
// A repeated suffix can supply the proposal for free. It gets exactly the
// same full-vocabulary target verification as a learned prediction.
_Static_assert(VERIFY==4,"nano_suffix expects a four-row verifier");
static volatile sig_atomic_t cancelled;
#ifdef NANO_CASCADE_COMPARE
static unsigned pipeCalls,pipeRows,contextSubmits;
#endif
static void cancel(int sig){ (void)sig; cancelled=1; }
extern int nano_emit(const TekTable *,const int32_t *,char *,unsigned,unsigned,unsigned);
static void emitRows(const int32_t *rows,unsigned n){
    static char wire[8*1393];
    require(n<=8,"output rows");
    int calls=nano_emit(&tek,rows,wire,n,file.eos_id,binaryWire);
    require(calls>=0,"output pipe");
#ifdef NANO_CASCADE_COMPARE
    pipeCalls+=calls;
#endif
}
static void initDraw(unsigned width,unsigned linear,float temp,float logMinP,uint64_t *seeds){
    unsigned *ctl=controlWords;
    require(width==1 || width==4 || width==8,"draw width");
    nano_init_draw(seeds,ctl,width,file.eos_id,linear,!linear && temp>0?proposalRadius:0.f,temp,logMinP);
}
#ifdef NANO_BRANCH_COMPARE
static unsigned branchMode;
#endif
#ifdef NANO_MTP_BENCH
#include "../../bench/nano_mtp.inc"
#ifdef NANO_NATIVE_MTP
#include "nano_mtp_build.inc"
#include "nano_mtp_host.inc"
#endif
#include "../../bench/nano_long41.inc"
#ifdef NANO_NATIVE_MTP
#include "../../bench/nano_prepare41.inc"
#endif
#include "../../bench/nano_yield957_run.inc"
#endif
#if !defined(NANO_ANE_BENCH) && (!defined(NANO_MTP_BENCH) || defined(NANO_NATIVE_MTP)) && !defined(NANO_GAPS) && !defined(NANO_SUBMIT) && !defined(NANO_DISPATCH_REFERENCE) && !defined(NANO_SPARSE_COMPARE)
#define NANO_NATIVE_TREE
_Static_assert(sizeof(NanoRange)==72 && MTLDispatchTypeConcurrent==1 && MTLCommandBufferStatusCompleted==4,
               "ARM64 tree encoder ABI");
extern int nano_tree_run(id<MTLCommandQueue>,NanoRange *,unsigned,unsigned,unsigned);
static NanoRange treeRanges[7];
static unsigned treeFlags;
static void planTreeRanges(void){
    int planned=schedule && scheduled[1].n==verify.n;
    Graph *graphs[]={
#ifdef NANO_NATIVE_MTP
                     &draftGraph,
#else
                     proposalGraph(),
#endif
                     &expandTree,planned?scheduled+1:&verify,&drawTree,&commitTree,
                     useGpuContext?&gpuContext:&contextGraph,&advanceTree};
    const unsigned widths[]={16,1,VERIFY,1,1,VERIFY,1};
    for(unsigned i=0;i<7;i++){
        Graph *g=graphs[i],*filter=i==2 && screenActive?&screen4:NULL;
        treeRanges[i]=(NanoRange){g->steps,g->steps+g->n-!!filter,filter?filter->steps:NULL,
            filter?filter->steps+filter->n:NULL,scorePipeline,tapPipeline,0,widths[i],
            i==2 && planned && (schedule&WAVES)?MTLBarrierScopeBuffers:0,!!(schedule&SHORT_INDEX),0,0};
    }
    treeFlags=!!earlyDraft | (!!(schedule&WAVES)<<1) | (!!treeOverlap<<2);
#ifdef NANO_NATIVE_MTP
    treeFlags&=~1u; // 957 keeps proposal and verification in one command
    treeRanges[2].paused=UINT_MAX;
#endif
}
#endif
static unsigned runTree(unsigned pos,unsigned cycles,float temp,float logMinP,uint64_t *rng){
    unsigned *ctl=controlWords,*p=paramWords;
    p[0]=ids[pos];p[1]=pos;
    uint64_t seeds[9]={*rng};
    initDraw(cycles*VERIFY,0,temp,logMinP,seeds);
#ifdef NANO_BRANCH_COMPARE
    ctl[31]=branchMode;
    if(branchMode>=4){
        unsigned count=MIN(pos+1,64u),high=0;
        for(unsigned i=0;i<count;i++) high+=ids[pos-i]>=DRAFT_VOCAB;
        float outside=(high+2.f)/(count+20.f);
        memcpy(ctl+28,&outside,4);
    }
#endif
#if defined(NANO_NATIVE_TREE) && !defined(NANO_MTP_BENCH)
    if(!pausedAt){
        require(nano_tree_run(queue,treeRanges,pos,cycles,treeFlags),"Metal tree submission failed");
    }else
#endif
    {
    earlyCount=0;
#ifdef NANO_ANE_BENCH
    double cycleStart=NSProcessInfo.processInfo.systemUptime;
#endif
    id<MTLCommandBuffer> commands[2];
#ifdef NANO_GAPS
    double begin[2],submit[2];
#endif
    for(unsigned j=0;j<cycles;j++){
#ifdef NANO_GAPS
        begin[j]=gapNow();
#endif
        commands[j]=treeCycle(pos+(j+1)*VERIFY);
#ifdef NANO_GAPS
        submit[j]=gapNow();
#endif
        [commands[j] commit];
    }
#ifdef NANO_ANE_BENCH
    double submitted=NSProcessInfo.processInfo.systemUptime;
#endif
    [commands[cycles-1] waitUntilCompleted];
    GAP_TIME(ready);
    for(unsigned j=0;j<earlyCount;j++){
        [earlyCmd[j] waitUntilCompleted];
        checkCompleted(earlyCmd[j]);
    }
#ifdef NANO_ANE_BENCH
    cycleWall+=1e3*(NSProcessInfo.processInfo.systemUptime-cycleStart);
    cpuEncode+=1e3*(submitted-cycleStart);
    if(earlyCount) draftTime+=1e3*(earlyCmd[0].GPUEndTime-earlyCmd[0].GPUStartTime);
    measured++;
    if(aneReady && aneContext) checkContext(commands[0],pos);
    else if(aneReady) checkSplitDraft();
    else if(useGpuContext && getenv("NANO_ANE_CHECK")) compareContext(pos);
#endif
    for(unsigned j=0;j<cycles;j++)
        checkCompleted(commands[j]);
#ifdef NANO_GAPS
    for(unsigned j=0;j<cycles;j++){
        if(j<earlyCount) gapAdd("draft",earlyCmd[j],gapEarly[j][0],gapEarly[j][1],0,0);
        gapAdd("tree",commands[j],j<earlyCount?gapEarly[j][1]:begin[j],submit[j],j+1==cycles?ready:0,0);
    }
#endif
    }
    require(ctl[0]>0 && ctl[0]<=cycles*VERIFY,"invalid tree acceptance count");
#ifdef NANO_MTP_BENCH
    require(cycles==1 && pos+ctl[0]<=CTX,"MTP position");
    mtpRoot[pos]=p[2]+1;
    if(mtpAudit.b && mtpMode) fprintf(stderr,"mtp_path %u %u %u %u %u\n",pos,p[2],p[4],p[6],ctl[0]);
    mtpForkSelectLog(pos,ctl);
    if(mtpBatch && mtpAudit.b) mtpCheckSync(pos);
    if(mtpGather){
        require(mtpCount==pos && ctl[0]==ctl[24],"MTP gather count");
        if(mtpAudit.b || mtpReference) for(unsigned t=0;t<ctl[0];t++){
            const float *src=(float *)hidden.b.contents+3072*ctl[20+t];
            const float *dst=(float *)mtpInput.b.contents+3072*((pos+t)%mtpCapacity);
            if(mtpAudit.b) require(!memcmp(src,dst,3072*4),"MTP gather mismatch");
            if(mtpReference) memcpy(mtpReference+3072*(pos+t),src,3072*4);
        }
        mtpCount+=ctl[0];
        nano_yield_count(ctl[0]);
    }else if(mtpCollect) for(unsigned t=0;t<ctl[0];t++) mtpSave(pos+t,ctl[20+t]);
#endif
#ifdef NANO_FRONTIER
    require(cycles==1,"frontier trace requires one cycle");
    const unsigned *top=expandTree.steps[2].args[4].b.contents;
    fprintf(stderr,"frontier %u %u",pos,ctl[0]);
    for(unsigned j=0;j<4;j++)
        fprintf(stderr," %u %u %u %u",j?p[2*j]:(unsigned)ids[pos],p[32+2*j],p[33+2*j],ctl[32+j]);
    for(unsigned j=0;j<3;j++) for(unsigned l=0;l<32;l++){
        unsigned a=64+64*j+2*l;
        unsigned token=top[32*p[33+2*j]+l];
#ifdef NANO_LEX_COMPARE
        token=((unsigned *)expandTree.steps[2].args[7].b.contents)[token];
#endif
        fprintf(stderr," %u %u %u",token,p[a],p[a+1]);
    }
    fputc('\n',stderr);
#endif
    if(oracle.b) checkHead(VERIFY);
#ifdef NANO_TRACE_MOE
    if(traceFile && traceCycles++<12) for(unsigned l=0;l<40;l++) if(traceUp[l].b){
        require(fwrite(&l,4,1,traceFile)==1 &&
                fwrite(traceRoutes[l].b.contents,4,80,traceFile)==80 &&
                fwrite(traceUp[l].b.contents,4,VERIFY*40960,traceFile)==VERIFY*40960,"trace write");
        fflush(traceFile);
    }
#endif
    require(nano_commit_ids(ids+pos+1,ctl,cycles*VERIFY,temp>0?rng:NULL,seeds),"invalid tree token");
    emitRows(ids+pos+1,ctl[0]);
    return ctl[0];
}
// Environment flags are immutable for the lifetime of this worker.
static struct {
    int early,ctx8,body8,fast,gpu,cascade,adaptive,tail,ahead,history;
    unsigned lead;
} options;
static void loadOptions(void){
    options.early=getenv("NANO_EARLY")!=NULL;
    options.ctx8=getenv("NANO_CTX8")!=NULL;
    options.body8=getenv("NANO_BODY8")!=NULL;
    options.fast=getenv("NANO_FAST_POLICY")!=NULL;
    options.gpu=getenv("NANO_GPU_DRAW")!=NULL;
    options.cascade=getenv("NANO_CASCADE")!=NULL;
    options.adaptive=getenv("NANO_ADAPT")!=NULL;
    options.tail=getenv("NANO_TAIL")!=NULL;
    options.ahead=getenv("NANO_AHEAD")!=NULL;
    options.history=getenv("NANO_HISTORY_EXACT")!=NULL;
    const char *lead=getenv("NANO_LEAD");
    options.lead=lead?atoi(lead):0;
}
#ifdef NANO_NATIVE_TREE
typedef struct {
    LinearDraw *linear;
    unsigned *params,*control,*ballots;
    const TekTable *table;
    unsigned *ahead;
    id<MTLCommandBuffer> *prepared;
    void (*drop)(void);
    void (*draft)(unsigned,unsigned *);
    void (*target)(unsigned,unsigned,unsigned,unsigned,unsigned);
    unsigned pos,prompt,end,policy,spanFlags,tile,adaptive,threshold,cost;
    float radius;
    id<MTLCommandQueue> queue;
    NanoRange *ranges;
    unsigned treeFlags,discard;
    char *output;
    unsigned last;
} NanoGeneration;
_Static_assert(offsetof(NanoGeneration,drop)==56 && offsetof(NanoGeneration,target)==72 &&
    offsetof(NanoGeneration,pos)==80 && offsetof(NanoGeneration,radius)==116 &&
    offsetof(NanoGeneration,ranges)==128 && offsetof(NanoGeneration,output)==144 &&
    offsetof(NanoGeneration,last)==152,"generation ABI");
extern int nano_generate(NanoGeneration *);
typedef struct {
    NanoChain chain;
    id<MTLCommandQueue> queue;
    unsigned *params;
    int32_t *ids;
    void *books[4];
    unsigned tile,dense,expert,concurrent;
    void (*fail)(void);
    Graph *graphs[8];
    NanoPrompt plans[8];
} NanoRuntime;
_Static_assert(offsetof(NanoRuntime,graphs)==144 && offsetof(NanoRuntime,plans)==208 &&
               sizeof(NanoPrompt)==144 && sizeof(NanoRuntime)==1360 && DRAFT_VOCAB==65536,"slice ABI");
extern NanoRuntime nano_runtime;
extern __typeof__(encodeSlice) nano_slice;
extern void nano_drop(void),nano_draft(unsigned,unsigned *),nano_target(unsigned,unsigned,unsigned,unsigned,unsigned);
static void commandFailed(void){require(0,"native Metal submission failed");}
static void initRuntime(void){
    NanoRuntime *r=&nano_runtime;
    r->chain=(NanoChain){nil,nil,&draftGraph,&verify,&single,&block,nano_slice,0,
        leadLayers?spans[0][leadLayers].qkv:0};
    r->queue=queue;r->params=paramWords;r->ids=ids;
    r->books[0]=proposals.b.contents;r->books[1]=selector.b.contents;
    r->books[2]=predBook.b.contents;r->books[3]=succBook.b.contents;
    r->tile=0;r->dense=denseLimit;r->expert=expertLimit;r->concurrent=!!(schedule&WAVES);
    r->fail=commandFailed;
    Graph *graphs[]={&single,&shortBlock,&block,&verify,&copyBlock,&draftGraph,&contextGraph,&copyBlock};
    for(unsigned i=0;i<8;i++){
        Graph *g=r->graphs[i]=graphs[i];
        int planned=(i==0 || i==3) && schedule && scheduled[i==3].n==g->n;
        Step *list=planned?scheduled[i==3].steps:g->steps;
        Graph *filter=!screenActive?NULL:i==3?&screen4:(i==0 || i==7)?(useMasks?&maskScreen:&screen):NULL;
        r->plans[i]=(NanoPrompt){{list,list+g->n,filter?filter->steps:NULL,
            filter?filter->steps+filter->n:NULL,scorePipeline,tapPipeline,0,0,
            planned && r->concurrent?MTLBarrierScopeBuffers:0,!!(schedule&SHORT_INDEX),0,0},
            i==2 || i==7?single.steps+single.n-2:NULL,i==2?denseExperts.steps:NULL,
            denseStart,denseSteps,i==2?tensorPrompt:nil,denseTile,i==1 || i==2?promptMQA:nil,
            mqaTile,pairedPrompt};
    }
}
// Private worker lifetime: pin all buffer addresses before signalling ready.
// The only mutable bindings per request are the two histories and the heads.
typedef struct {
    NanoGeneration gen;
    LinearDraw draw;
    uint64_t seed;
    const uint8_t *classes;
    int32_t *history;
    unsigned *ballots;
    float *margin;
    Step *heads[6];
    unsigned policy,tree;
    float radius;
} NanoWorker;
_Static_assert(sizeof(NanoGeneration)==160 && offsetof(NanoWorker,draw)==160 &&
               offsetof(NanoWorker,seed)==216 && offsetof(NanoWorker,classes)==224 &&
               offsetof(NanoWorker,history)==232 && offsetof(NanoWorker,ballots)==240 &&
               offsetof(NanoWorker,margin)==248 && offsetof(NanoWorker,heads)==256 &&
               offsetof(NanoWorker,policy)==304 && offsetof(NanoWorker,radius)==312 &&
               offsetof(NanoRuntime,plans[0].range.filter)==224 &&
               offsetof(NanoRuntime,plans[3].range.filter)==656 &&
               offsetof(NanoRuntime,plans[7].range.filter)==1232,"worker ABI");
extern int nano_serve(NanoWorker *);
#ifdef NANO_NATIVE_MTP
#define CK_NEEDS_MTP(prompt) (!nano_mtp_host.targetOnly)
#include "../../bench/nano_checkpoint41.inc"
#endif
#ifdef NANO_NATIVE_MTP
#include "../../bench/nano_fast43.inc"
#endif
static int serveNative(void){
    earlyDraft=options.early;
    shortHead=shortDraft.n!=0;
    useGpuContext=gpuContext.n && options.ctx8;
    bodyMode=bodyPack.n?(options.body8?2:1):0;
    leadLayers=options.lead;
    require(leadLayers<40,"invalid lead layer count");
    screenActive=screen.n!=0;
    if(treeEnabled && screenActive) planTreeRanges();
    initRuntime();
#ifdef NANO_NATIVE_MTP
    initMtpHost();
    initFast43();
    initCheckpoint();
    for(unsigned i=0;i<8;i++) nano_runtime.plans[i].range.paused=UINT_MAX;
#endif
    unsigned policy=!!draftPath | (!!treeQueue<<3) | (!!options.ahead<<4);
    unsigned tail=draftPath && options.tail;
    static char output[8*(1024+8)];
    NanoWorker w={
        .gen={&w.draw,paramWords,controlWords,NULL,&tek,&nano_runtime.chain.until,
            &nano_runtime.chain.prepared,nano_drop,nano_draft,nano_target,0,0,0,0,
            tail | ((tail && options.history)<<1),historyTile,options.adaptive,
            bodyMode && options.fast?5u:6u,drawCost,0,queue,treeRanges,treeFlags,0,output,0},
        .draw={logitWords,ids,NULL,&w.seed,&cancelled,file.eos_id,0,0,0},
        .classes=tekClass,.history=history,.ballots=ballotWords,.margin=screenActive?margin.b.contents:NULL,
        .heads={screen.steps,screen.steps+screen.n,maskScreen.steps,maskScreen.steps+maskScreen.n,
                screen4.steps,screen4.steps+screen4.n},
        .policy=policy,.tree=treeEnabled,.radius=proposalRadius
    };
    return nano_serve(&w);
}
#endif
#ifdef NANO_SUFFIX_COMPARE
unsigned nano_suffix_mode=12*256+5;
#endif
static void generate(NSDictionary *req,const NanoWire *wire){
    cancelled=0;
#ifdef NANO_WINDOW_COMPARE
    dropPrepared();previous=0;
    unsigned trial=[req[@"experiment"] unsignedIntValue];
    unsigned spanCycles=trial/100,requiredHits=trial%100;
    require(!wire && treeEnabled && options.adaptive && !treeQueue && !drawCost &&
            (!trial || (spanCycles && spanCycles<=96 && requiredHits<=spanCycles)),
            "window comparison needs adaptive single-cycle JSON tree");
#endif
#ifdef NANO_SUFFIX_COMPARE
    dropPrepared();previous=0;
    unsigned mode=[req[@"experiment"] unsignedIntValue];
    unsigned low=mode/100,high=mode%100;
    require(low>=3 && low<=7 && high>=low && high<=33,"copy match lengths");
    nano_suffix_mode=high*256+low;
#endif
#ifdef NANO_DENSE_COMPARE
    denseMode=[req[@"experiment"] unsignedIntValue];
    require(denseMode<=12 && promptMQA && getenv("NANO_TAIL"),"dense comparison settings");
    pairedPrompt=denseMode>=6;
    expertLimit=denseMode==5 || denseMode>=8?48:denseMode>=4?128:0;
    denseLimit=denseMode==7?0:denseMode==1?BATCH:denseMode==3?40:expertLimit;
    historyTile=denseMode>=8?(unsigned[]){8,48,64,96,128}[denseMode-8]:8;
    previous=0;
#endif
#ifdef NANO_MQA_COMPARE
    require(mqaTile[4]!=nil,"MQA comparison unavailable");
    promptMQA=[req[@"experiment"] boolValue]?pipelines[@"mqa"]:nil;
    previous=0;
#endif
#ifdef NANO_MTP_BENCH
    int mtpCache=getenv("NANO_MTP_CACHE")!=NULL;
    // NAS1 has no experiment field. Select the fork once per worker.
    unsigned experiment=wire?mtpWireExperiment:[req[@"experiment"] unsignedIntValue];
    unsigned oldMtp=mtpMode;
    if(!getenv("NANO_MTP_AB")) memset(mtpRoot,0,sizeof mtpRoot);
    mtpMode=experiment&5;
    if(!mtpCache || !!mtpMode!=!!oldMtp) previous=0;
    mtpBatch=(experiment&8)!=0;
    mtpDirect=mtpMode && mtpBatch?(experiment&48):0;
    mtpEarly=mtpMode && (experiment&64);
    mtpCollect=mtpMode || !getenv("NANO_MTP_AB");
    mtpSkipTaps=mtpMode && (experiment&128);
    mtpGather=mtpMode && (experiment&256);
    mtpLinear=mtpMode && (experiment&512);
    mtpForkSelectConfig(experiment);
    mtpForkHighConfig(experiment);
    yieldSelect(0);
    require(!mtpSkipTaps || !probeThreshold,"MTP tap bypass requires probe off");
#ifdef NANO_SUBMIT
    require(!(mtpSkipTaps || mtpLinear) || !useTape,"MTP readout needs fresh encoding");
#endif
    mtpChecked=mtpIndexed=0;
    require(mtpMode!=4,"invalid MTP mode");
    require(!mtpMode || getenv("NANO_MTP_AB"),"online MTP requires A/B mode");
    require(mtpMode || !mtpOnly,"NANO_MTP_ONLY needs an online MTP experiment (bit 1 or 5)");
#endif
#ifdef NANO_LIVE_COMPARE
    require(drawTree.steps[0].args[2].b!=nil,"live mask missing");
    compactDraw(&drawTree,drawTree.steps[0].args[2],[req[@"experiment"] boolValue]);
#endif
#ifdef NANO_LEX_COMPARE
    selectLex([req[@"experiment"] unsignedIntValue]);
    previous=0;
#endif
#ifdef NANO_PACK_AUTO_COMPARE
    unsigned threshold=[req[@"experiment"] unsignedIntValue];
    require(getenv("NANO_PACK_AUTO") && !getenv("NANO_PACK2"),"pack comparison flags");
    for(unsigned v=0;v<2;v++){
        Graph *g=schedule?scheduled+v:v?&verify:&single;
        for(unsigned j=0;j<g->n;j++){
            Step *s=g->steps+j;
            if(!s->threads || s->category<2048) continue;
            int raw=threshold && s->category-2048>=threshold;
            s->pipeline=pipelineFor(raw?(v?@"bf_verify":@"bf_mv"):(v?@"packed_verify":@"packed_mv"));
            s->n=raw?4:7;
        }
    }
#endif
#ifdef NANO_TAP_COMPARE
    int normalized=[req[@"experiment"] boolValue];
    require(getenv("NANO_TAP_NORM")!=NULL,"tap comparison requires normalized bindings");
    previous=0; // A cached draft prefix may use the other tap convention.
    id<MTLComputePipelineState> rawTap=pipelineFor(@"df_tap"),normTap=pipelineFor(@"df_tap_norm");
    tapPipeline=normalized?normTap:rawTap;
    Graph *tapGraphs[]={schedule?scheduled:&single,schedule?scheduled+1:&verify,&block,&shortBlock,&copyBlock};
    for(unsigned j=0;j<5;j++){
        Graph *g=tapGraphs[j];unsigned count=0;
        for(unsigned k=0;k<g->n;k++){
            Step *s=g->steps+k;
            if(!s->threads || (s->pipeline!=rawTap && s->pipeline!=normTap)) continue;
            s->pipeline=tapPipeline;s->threads=normalized?256:3072;s->n=normalized?5:4;
            count++;
        }
        require(count==5,"tap comparison graph");
    }
#endif
#ifdef NANO_WIDTH_COMPARE
    Graph *routes=schedule?scheduled+1:&verify;
    unsigned widthMode=[req[@"experiment"] unsignedIntValue],changed=0;
    for(unsigned j=0;j<routes->n;j++){
        Step *s=routes->steps+j;
        if(!s->threads || (s->pipeline!=pipelines[@"router16"] &&
           s->pipeline!=pipelines[@"router16_pair"] && s->pipeline!=pipelines[@"router16_quad"])) continue;
        routeWidth(s,widthMode);
        changed++;
    }
    require(changed==28,"router width coverage");
#endif
#ifdef NANO_BRANCH_COMPARE
    branchMode=[req[@"experiment"] unsignedIntValue];
    require(branchMode<=7 && treeEnabled && !treeQueue,"invalid branch comparison");
    fprintf(stderr,"branch_mode %u\n",branchMode);
#endif
#ifdef NANO_GATE_COMPARE
    static Ref dimensions;
    if(!dimensions.b){
        dimensions=buf(9);
        memcpy(dimensions.b.contents,(unsigned[]){3072,1536,1536,3072,24,24,3072,72,72},36);
    }
    int useGate=[req[@"experiment"] boolValue];
    for(unsigned v=0;v<2;v++){
        id<MTLComputePipelineState> raw=pipelineFor(v?@"ssm_verify":@"ssm_gates");
        id<MTLComputePipelineState> small=pipelineFor(v?@"packed_gates4":@"packed_gates");
        unsigned l=0,matched=0;
        for(unsigned i=0;i<scheduled[v].n;i++){
            Step *s=scheduled[v].steps+i;
            if(!s->threads || (s->pipeline!=raw && s->pipeline!=small)) continue;
            while(l<40 && !gatePlanes[l].b) l++;
            require(l<40,"gate comparison layout");
            s->args[0]=useGate?gatePlanes[l]:dimensions;
            s->pipeline=useGate?small:raw;
            matched++;
            l++;
        }
        require(matched==32 || (v && !scheduled[v].n),"missing gate comparison");
    }
#endif
#ifdef NANO_ROUTER_COMPARE
    require(routerCount==28,"expected all 28 lossless routers");
    unsigned packed=[req[@"experiment"] boolValue];
    Graph *paths[]={schedule?scheduled:&single,schedule?scheduled+1:&verify,&block,&shortBlock,&copyBlock};
    id<MTLComputePipelineState> original=pipelineFor(@"router"),small=pipelineFor(@"router16");
    for(unsigned v=0;v<5;v++){
        Graph *g=paths[v];unsigned k=0;
        for(unsigned i=0;i<g->n;i++){
            Step *s=g->steps+i;
            if(!s->threads || (s->pipeline!=original && s->pipeline!=small)) continue;
            require(k<routerCount,"extra router");
            s->args[0]=routerRefs[k++][packed];
            s->pipeline=packed?small:original;
        }
        require(!g->n || k==routerCount,"missing router");
    }
#endif
#ifdef NANO_SUBMIT
    unsigned mode=(schedule&SHORT_INDEX) && (schedule&WAVES)?[req[@"experiment"] unsignedIntValue]:0;
    if(mode==3 && useTape!=3) [queue addResidencySet:staticWeights];
    if(mode!=3 && useTape==3) [queue removeResidencySet:staticWeights];
    useTape=mode;
#endif
#ifdef NANO_HEAD6_COMPARE
    unsigned bits=[req[@"experiment"] unsignedIntValue];
    for(unsigned i=0;i<2;i++){
        Graph *g=i?&screen4:&screen,*selected=(bits&(1u<<i))?hybridScreen+i:originalScreen+i;
        g->n=selected->n;memcpy(g->steps,selected->steps,g->n*sizeof(Step));
    }
#endif
#ifdef NANO_BYTE_COMPARE
    unsigned mask=[req[@"experiment"] unsignedIntValue];
    Graph *graphs[]={schedule?&scheduled[0]:&single,schedule?&scheduled[1]:&verify,&copyBlock,&shortBlock};
    for(unsigned v=0;v<4;v++){
        Graph *g=graphs[v];
        id<MTLComputePipelineState> old=pipelineFor(v?@"grouped_up":@"expert_up");
        id<MTLComputePipelineState> words=pipelineFor(v?@"byte_up_group":@"byte_up_single");
        id<MTLComputePipelineState> down=pipelineFor(@"sp_scalar"),pair=pipelineFor(@"sp_dual_span");
        for(unsigned i=0;i<g->n;i++){
            Step *s=&g->steps[i];
            if(s->pipeline==old || s->pipeline==words) s->pipeline=mask&(v?2:1)?words:old;
            if(s->pipeline==down && (mask&4)){s->pipeline=pair;s->threads/=2;}
            else if(s->pipeline==pair && !(mask&4)){s->pipeline=down;s->threads*=2;}
        }
    }
#endif
#ifdef NANO_ESC12_COMPARE
    previous=0;
    unsigned escMode=[req[@"experiment"] unsignedIntValue];
    for(unsigned v=0;v<(draftPath?2u:1u);v++){
        Graph *g=schedule?&scheduled[v]:v?&verify:&single;
        id<MTLComputePipelineState> raw=pipelineFor(v?@"bf_verify":@"bf_mv");
        id<MTLComputePipelineState> esc=pipelineFor(v?@"esc12_verify":@"esc12_mv");
        unsigned changed=0;
        for(unsigned i=0;i<g->n;i++){
            Step *s=&g->steps[i];
            if(!s->threads || (s->pipeline!=esc && !(s->pipeline==raw && s->args[6].b))) continue;
            const unsigned *cfg=s->args[0].b.contents;
            int use=escMode==1 || (escMode==2 && cfg[0]==4096);
            s->pipeline=use?esc:raw;
            s->threads=cfg[1]*(use?16:32);
            s->n=use?7:4;
            changed++;
        }
        require(changed==20,"unexpected escape matrix count");
    }
#endif
#ifdef NANO_ROW12_COMPARE
    unsigned rowMode=[req[@"experiment"] unsignedIntValue];
    dropPrepared();previous=0;
    for(unsigned v=0;v<(draftPath?2u:1u);v++){
        Graph *g=schedule?&scheduled[v]:v?&verify:&single;
        id<MTLComputePipelineState> old=pipelineFor(v?@"packed_verify":@"packed_mv");
        id<MTLComputePipelineState> twin=pipelineFor(v?@"row12_verify2":@"row12_mv2");
        id<MTLComputePipelineState> escape=getenv("NANO_ESC12")?pipelineFor(v?@"esc12_verify":@"esc12_mv"):nil;
        unsigned changed=0;
        for(unsigned i=0;i<g->n;i++){
            Step *s=&g->steps[i];
            if(escape && s->pipeline==escape){s->group=rowMode==4?64:128;continue;}
            if(!s->threads || (s->pipeline!=old && s->pipeline!=twin)) continue;
            const unsigned *cfg=s->args[0].b.contents;
            unsigned n=cfg[1];
            int use=rowMode==1 || rowMode==4 || (rowMode==2 && n>=4096) || (rowMode==3 && cfg[0]>=4096);
            s->group=rowMode==4?64:128;
            s->pipeline=use?twin:old;
            s->threads=n*(use?16:32);
            changed++;
        }
        require(changed==244,"unexpected packed row count");
    }
#endif
#ifdef NANO_PACK_COMPARE
    unsigned variant=[req[@"experiment"] unsignedIntValue];
    for(unsigned v=0;v<2;v++){
        Graph *g=schedule?&scheduled[v]:v?&verify:&single;
        id<MTLComputePipelineState> old=pipelineFor(v?@"packed_verify":@"packed_mv");
        id<MTLComputePipelineState> pair=pipelineFor(v?@"packed_pair_verify":@"packed_pair_mv");
        for(unsigned i=0;i<g->n;i++){
            Step *s=&g->steps[i];
            if(s->pipeline==old || s->pipeline==pair){
                require(!(*(unsigned *)s->args[0].b.contents%256),"pack pair alignment");
                s->pipeline=(variant&(1u<<v))?pair:old;
            }
        }
    }
#endif
#ifdef NANO_DRAW_COMPARE
    unsigned experiment=[req[@"experiment"] unsignedIntValue];
    probeThreshold=experiment/100000*.01f;
    experiment%=100000;
    drawCost=experiment/1000>1?experiment/1000:0;
    proposalRadius=(experiment%100)*.01f;
#endif
#ifdef NANO_SCHEDULE_COMPARE
    schedule=[req[@"experiment"] unsignedIntValue];
    if(schedule){
        planDecode(&single,0);
        if(draftPath) planDecode(&verify,1);
    }
#endif
#ifdef NANO_SPARSE_COMPARE
    originalDown=![req[@"experiment"] unsignedIntValue];
#endif
    earlyDraft=options.early;
    shortHead=shortDraft.n!=0;
    useGpuContext=gpuContext.n && options.ctx8;
    bodyMode=bodyPack.n?(options.body8?2:1):0;
#ifdef NANO_FUSE_COMPARE
    draftFuse=[req[@"experiment"] unsignedIntValue];
    require(draftFuse<=7 && fusedDraft[0].n,"draft fusion comparison");
#endif
    int fastPolicy=bodyMode && options.fast;
#ifdef NANO_GQA_COMPARE
    dropPrepared();previous=0;
    unsigned gqa=[req[@"experiment"] unsignedIntValue],changed=0;
    require(gqa<=2 && treeEnabled && bodyMode==2 && !draftFuse,"GQA test requires INT8 draft");
    id oldAttention=pipelineFor(@"df_attn"),groupAttention=pipelineFor(@"df_gqa3");
    for(unsigned j=0;j<bodyDraft.n;j++){
        Step *s=bodyDraft.steps+j;
        if(s->pipeline!=oldAttention && s->pipeline!=groupAttention) continue;
        int grouped=gqa==1 || (gqa==2 && changed<4);
        s->pipeline=grouped?groupAttention:oldAttention;
        s->threads=(grouped?8:24)*256;
        changed++;
    }
    require(changed==5,"unexpected draft attention count");
#endif
#ifdef NANO_ANE_BENCH
    if(zeroStats.b) memset(zeroStats.b.contents,0,zeroStats.b.length);
    // Paired in-process comparisons keep model residency and clocks comparable.
    if(inputReady) aneReady=!req[@"metal_only"] || ![req[@"metal_only"] boolValue];
    if([req[@"metal_only"] boolValue]){
        earlyDraft=shortHead=useGpuContext=bodyMode=0;
    }else if(getenv("NANO_GPU_COMPARE")) aneReady=0;
    if(req[@"experiment"] && aneContext){
        unsigned flags=[req[@"experiment"] unsignedIntValue];
        earlyDraft=flags&1;
        shortHead=(flags&2) && shortDraft.n;
        aneReady=flags&4;
        useGpuContext=(flags&8) && gpuContext.n;
        bodyMode=(flags&32)?2:(flags&16)?1:0;
        fastPolicy=bodyMode && (flags&64);
        require(!bodyMode || bodyPack.n,"draft int8 not initialized");
    }
    contextRounds=0;coreMs=copyMs=headMs=slackMs=bodyMs=tailMs=0;
    kvDelta=kvNorm=kvMax=0;kvRows=0;
    measured=0;cycleWall=draftTime=cpuEncode=0;
#endif
    unsigned prompt=wire?wirePrompt(wire):encode(req[@"parts"]);
#ifdef NANO_MTP_BENCH
    mtpPromptEnd=prompt;
    // A reusable prefix must grow. Once the input reaches the draft
    // ceiling no subsequent extension can read any of these MTP keys.
    int targetOnly=wire && mtpMode && prompt>=8192;
    if(targetOnly) mtpCollect=mtpDirect=mtpLinear=mtpGather=0;
#endif
#ifdef NANO_MTP_BENCH
    unsigned replayBegin=[req[@"replay_begin"] unsignedIntValue];
    unsigned replayEnd=[req[@"replay_end"] unsignedIntValue];
    int replayExact=[req[@"replay_exact"] boolValue];
    require(replayBegin<=replayEnd && replayEnd<=prompt,"invalid replay boundaries");
#endif
    if(!prompt){
        if(wire) control(0xfffffff1,1);
        else puts("{\"error\":\"Prompt exceeds 65535 tokens or invalid Tekken input\"}");
        return;
    }
    unsigned limit=MIN(CTX-prompt,wire?wire->limit:[req[@"limit"] unsignedIntValue]);
#ifdef NANO_MTP_BENCH
    // A future extension can cross the index boundary after the original
    // hidden rows have already fallen out of the ring. Keep keys from row 0.
    mtpLong=mtpCache || prompt+limit>2048;
    require(!mtpLong || getenv("NANO_MTP_AB"),"offline MTP probe limited to 2048");
#endif
    if(!limit){
        if(wire) control(0xfffffff1,2);
        else puts("{\"error\":\"Empty output budget\"}");
        return;
    }
    uint64_t rng=wire?wire->seed:[req[@"seed"] unsignedLongLongValue];
    Sampling sampling=wire?wire->sampling:(Sampling){[req[@"temperature"] floatValue],
                       [req[@"min_p"] floatValue],[req[@"top_p"] floatValue],[req[@"repeat_penalty"] floatValue],
                       [req[@"top_k"] unsignedIntValue],[req[@"repeat_last_n"] unsignedIntValue]};
    float temp=sampling.temp,minP=sampling.minP,penalty=sampling.penalty;
    if(wire && !(temp>=0 && temp<=10 && minP>=0 && minP<=1 && sampling.topP>=0 &&
                 sampling.topP<=1 && penalty>=0 && penalty<=100 && sampling.topK<=262144 && sampling.window<=CTX)){
        control(0xfffffff1,3);return;
    }
    screenActive=screen.n && (temp<=0 || minP>0) && (penalty==0 || penalty==1);
    // The masked kernel leaves rejected logits untouched. A full rescan
    // (e.g. ordered sampling with ties) or a GPU reader needs dense output.
    useMasks=ballots.b && screenActive && !oracle.b && !options.gpu &&
             !sampling.topK && sampling.topP==1 && !profile && !profileDecode;
#ifdef NANO_MASK_COMPARE
    useMasks=useMasks && [req[@"experiment"] boolValue];
    require(ballots.b && !oracle.b,"mask comparison requires NANO_MASKED without oracle");
#endif
    float logMinP=temp>0?nano_logf(minP):0;
    LinearDraw linear={logitWords,ids,&sampling,&rng,&cancelled,file.eos_id,logMinP,0,0};
    if(screenActive) memcpy(margin.b.contents,(float[]){temp,logMinP},8);
    int cascade=!profile && !profileDecode && options.cascade;
#ifdef NANO_MTP_BENCH
    if(mtpMode) cascade=0;
#endif
#ifdef NANO_CASCADE_COMPARE
    cascade=!profile && !profileDecode && [req[@"experiment"] boolValue];
    pipeCalls=pipeRows=contextSubmits=0;
#endif
    unsigned pos=0;
    // Only reuse recurrent state when the entire consumed sequence matches.
    if(previous && previous<prompt && nano_prefix(ids,history,previous)==previous) pos=previous;
    // conv and GDP initialize their own registers at absolute position zero.
#ifdef NANO_MTP_BENCH
    if(!pos) mtpCount=mtpSynced=0;
    else if(mtpMode && !targetOnly){
        require(mtpCount==pos && mtpSynced<=pos && pos-mtpSynced<=mtpCapacity,"invalid cached MTP prefix");
        if([req[@"rebuild_mtp"] boolValue]) mtpRebuild(pos);
    }
#endif
    if(wire) control(0x80000000u|prompt,pos);
    else printf("{\"prompt\":%u,\"cached\":%u}\n",prompt,pos);
#ifdef NANO_GAPS
    gapReset(prompt);
#endif
    unsigned token=0,rounds=0,accepted=0,copies=0;
    // A cached target prefix is reusable even if drafting was disabled
    // midway through it. Never consult a partial draft KV cache.
    int adaptive=options.adaptive;
#ifdef NANO_MTP_BENCH
    adaptive=(experiment&2)!=0;
#endif
#ifdef NANO_YIELD_COMPARE
    unsigned yieldMode=[req[@"experiment"] unsignedIntValue];
    require(treeEnabled && !treeQueue && !getenv("NANO_GPU_DRAW") && yieldMode<=3,"invalid yield experiment");
    adaptive=yieldMode!=1;
#endif
    unsigned allowed=(treeEnabled && (!oracle.b || !treeQueue) && screenActive) |
                     (!!draftPath<<1) | ((!pos || draftCacheValid)<<2) | (!!adaptive<<3);
#ifdef NANO_MTP_BENCH
    // Preserve release eligibility even with a continuous learned fork.
    if(wire && mtpMode) allowed|=8;
#endif
    unsigned selection=nano_policy(&sampling,allowed,limit,prompt);
    int tree=selection&1;
#if defined(NANO_NATIVE_TREE) && !defined(NANO_MTP_BENCH)
    if(tree) planTreeRanges();
#endif
    int drafting=selection>>1;
#ifdef NANO_MTP_BENCH
    if(mtpMode && !tree) drafting=0;
#endif
    unsigned window[2]={};
#ifdef NANO_YIELD_COMPARE
    if(yieldMode==2) drafting=0; // suffix copying remains eligible
#endif
    unsigned observations=0,resumes=0,misses=0,trialStart=0;
    float confidence[16]={};
    pausedAt=0;
    int credit=112;
    unsigned branches=0,sideHits=0,treeRounds=0;
    int discard=0;
    gpuDraw=tree && options.gpu;
    int batchTail=draftPath && !gpuDraw && !profile && !profileDecode && options.tail;
    int ahead=!profileDecode && options.ahead;
    leadLayers=options.lead;
#ifdef NANO_LEAD_COMPARE
    leadLayers=[req[@"experiment"] unsignedIntValue];
#endif
    require(leadLayers<40,"invalid lead layer count");
    unsigned spanFlags=batchTail | ((batchTail && options.history)<<1);
#ifdef NANO_DENSE_COMPARE
    if(denseMode==2) spanFlags|=4;
#endif
    NanoSpanState span={.eos=file.eos_id,.tile=historyTile};
    Graph *const targets[]={&single,&shortBlock,&block,&verify,&copyBlock};
    unsigned policy=!!draftPath | (!!tree<<2) | (!!treeQueue<<3) | (!!ahead<<4);
    NanoPlan plan;
    while(!cancelled && pos<prompt+limit-1) @autoreleasepool {
#ifdef NANO_MTP_BENCH
        if(mtpMode){
            // A disabled, non-resumable drafter has no future reader.
            if(!drafting && !mtpCache && !pausedAt) mtpCollect=mtpDirect=mtpLinear=0;
            if(mtpCollect) mtpFlush();
        }
#endif
        if(pausedAt){
            unsigned pending=pos-pausedAt;
            int resume=prompt+limit-pos>=48 && nano_probe(confidence,probeThreshold,observations,misses);
#ifdef NANO_DRAW_COMPARE
            if(getenv("NANO_PROBE_LOG") && observations && !(observations%16)){
                float sum=0;
                for(int j=0;j<16;j++) sum+=confidence[j];
                fprintf(stderr,"probe %u %.4f %.2f %d\n",observations,sum/16,probeThreshold,resume);
            }
#endif
            if(resume || pending>=BATCH-8){
                dropPrepared();
                unsigned *meta=paramWords;
                meta[1]=pausedAt;meta[2*BATCH]=pending;meta[2*BATCH+1]=0;
                // Reconstruct only consumed rows, in a single batched projection.
                // No draft step is allowed to see an incomplete cache.
                pausedAt=0;
                execute(&contextGraph,contextGraph.n,pos);
                if(resume){
                    drafting=1;window[0]=window[1]=0;credit=112;resumes++;trialStart=treeRounds;
                }else pausedAt=pos;
            }
        }
        unsigned width=nano_prompt_step(ids,pos,prompt,&span,spanFlags);
        unsigned remain=span.remain,tail=span.tail;
#ifdef NANO_MTP_BENCH
        if(pos<replayBegin) remain=replayBegin-pos;
        else if(pos<replayEnd) remain=MIN(replayEnd-pos,replayExact?8u:BATCH);
        if(remain!=span.remain) width=nano_prompt_width(remain,batchTail,&tail);
#endif
        unsigned *p=paramWords;
        nano_plan(ids,pos,prompt+limit-1,width,policy | (!!drafting<<1) | (!!remain<<5) | (tail<<6),&plan);
        unsigned *path=plan.path,copy=plan.copy,spec=plan.spec;
        width=plan.width;
#ifdef NANO_YIELD_COMPARE
        if(!remain) yieldRecord(pos,copy?"copy":spec?(tree?"tree":"linear"):"single");
#endif
        if(spec && prepared) dropPrepared();
        prepareUntil=plan.prepareUntil;
        if(plan.cycles){
            unsigned cycles=plan.cycles;
            unsigned n=runTree(pos,cycles,temp,logMinP,&rng);
            unsigned *ctl=controlWords;
            branches+=ctl[27];sideHits+=ctl[25];treeRounds+=cycles;
            // A second queued cycle may have run after EOS. Never publish
            // speculative cache state from that extra cycle to a new request.
            discard=ctl[29]!=0;
            pos+=n;token=ids[pos];
            if(token==file.eos_id) break;
            rounds+=cycles;accepted+=n-cycles;
            if(adaptive && drawCost){
                credit=nano_credit(credit,n,cycles,drawCost);
                if(credit<=0) drafting=0;
            }else if(adaptive){
#ifdef NANO_YIELD_COMPARE
                if(yieldMode==3){
                    window[0]+=cycles;window[1]+=n-cycles;
                    if(window[0]>=64){
                        drafting=window[1]*2>=window[0];
                        window[0]=window[1]=0;
                    }
                }else
#endif
#ifdef NANO_WINDOW_COMPARE
                if(trial!=1612){
                    window[0]+=cycles;window[1]+=n-cycles;
                    if(spanCycles && window[0]>=spanCycles){
                        drafting=window[1]>=requiredHits;
                        window[0]=window[1]=0;
                    }
                }else
#endif
                drafting=nano_window(window,cycles,n-cycles,fastPolicy?5:6);
            }
            if(!drafting && probeThreshold>0 && temp>0 && !gpuDraw){
                misses=resumes && treeRounds-trialStart<=16?misses+1:0;
                pausedAt=pos;observations=0;
            }
            continue;
        }
        if(spec){
            if(copy) copies++;
            else {
                p[0]=ids[pos];p[1]=pos;p[2*BATCH]=16;
                execute(&draftGraph,draftGraph.n,pos);
                nano_dfselect(proposals.b.contents,selector.b.contents,predBook.b.contents,
                              succBook.b.contents,path,VERIFY,DRAFT_VOCAB);
            }
            rounds++;
        }
        nano_params(p,spec?(const void *)path:(const void *)(ids+pos),pos,width,spec);
        Graph *g=targets[plan.graph];
        pos+=width;
        uint64_t seeds[9]={rng};
        unsigned draws=plan.draws;
        if(gpuDraw && pos>=prompt) initDraw(draws,draws,temp,logMinP,seeds);
        int append=drafting && cascade?APPEND_CONTEXT:0;
#ifdef NANO_MTP_BENCH
        if(mtpDirect && pos<=prompt) append|=APPEND_MTP;
#endif
        // Larger exact tiles are for historical assistant spans only.
        // New user turns retain the tensor crossover at 48 rows.
        activeHistoryTile=span.activeTile;
        executeChain(g,g->n-(pos<prompt?2:0),pos,append);
        activeHistoryTile=0;
#ifdef NANO_DENSE_COMPARE
        if(pos==prompt && [req[@"dense_audit"] boolValue]){
            // Reference request (mode 2) must precede both candidates.
            static float ref[3072];
            float *h=hidden.b.contents;
            if(denseMode==2 || denseMode==8) memcpy(ref,h,sizeof ref);
            if(denseMode==4 || denseMode==6 || denseMode>8 || (denseMode==5 && prompt<=48))
                require(!memcmp(ref,h,sizeof ref),"short prompt hidden mismatch");
            double err=0,norm=0;
            for(unsigned j=0;j<3072;j++){
                double d=(double)h[j]-ref[j];
                err+=d*d;norm+=(double)ref[j]*ref[j];
            }
            require(norm>0 && isfinite(err),"invalid dense reference");
            fprintf(stderr,"dense_l2 %u %u %.9g\n",prompt,denseMode,sqrt(err/norm));
        }
#endif
#ifdef NANO_MTP_BENCH
        if(pos<=prompt && mtpDirect){
            mtpFinishPrompt(pos,width);
        }else if(mtpCollect && pos<=prompt){
            // The target normally skips intermediate prompt head reads.
            // Collect every normalized FP32 row, including the prompt tail.
            // Do not consume a prepared next-token command buffer.
            id<MTLCommandBuffer> read=encodeGraph(&mtpRead,1,pos,width,0);
            [read commit];[read waitUntilCompleted];
            require(read.status==MTLCommandBufferStatusCompleted,"MTP prompt readout");
            for(unsigned j=0;j<width;j++) mtpSave(pos-width+j,j);
        }
#endif
        maskedDraw=useMasks && (g==&single || tail);
#ifdef NANO_CASCADE_COMPARE
        contextSubmits+=drafting && !cascade;
#endif
#ifdef NANO_MTP_BENCH
        if(!mtpMode)
#endif
        if(drafting && !cascade) execute(&contextGraph,contextGraph.n,pos);
        if(pos<prompt) continue;
        if(spec) pos-=width-1;
        if(gpuDraw){
            unsigned *ctl=controlWords;
            require(nano_commit_ids(ids+pos,ctl,draws,temp>0?&rng:NULL,seeds),"invalid GPU draw");
            token=ids[pos+ctl[0]-1];
            emitRows(ids+pos,ctl[0]);
            pos+=ctl[0]-1;
            accepted+=ctl[0]-1;
            if(token==file.eos_id) break;
            continue;
        }
        unsigned anchor=pos;
        double before=profileDecode?NSProcessInfo.processInfo.systemUptime:0;
        unsigned emitted=nano_linear(&linear,pos,path,draws,maskedDraw?ballotWords:NULL);
        require(emitted,"invalid logits");
        if(pausedAt && temp>0) peakMass=linear.best<DRAFT_VOCAB?1.f/linear.mass:0.f;
        if(pausedAt && !spec) confidence[observations++%16]=peakMass;
        if(profileDecode) fprintf(stderr,"sample %.4f\n",1000*(NSProcessInfo.processInfo.systemUptime-before));
        accepted+=emitted-1;
        pos+=emitted-1;
        token=ids[pos];
        emitRows(ids+anchor,pos-anchor+1);
#ifdef NANO_MTP_BENCH
        if(mtpCollect && anchor>prompt){
            if(mtpLinear) mtpAcceptLinear(anchor-1,pos,width);
            else for(unsigned j=anchor;j<=pos;j++) mtpSave(j-1,j-anchor);
        }
#endif
        if(token==file.eos_id) break;
        if(adaptive && spec && !copy) drafting=nano_window(window,1,pos-anchor,6);
    }
#ifdef NANO_YIELD_COMPARE
    yieldFlush(pos,yieldMode);
#endif
    if(rounds) fprintf(stderr,"DFlash2 rounds %u copied %u accepted %u tokens/cycle %.3f\n",rounds,copies,accepted,1.+(double)accepted/rounds);
    if(treeRounds) fprintf(stderr,"tree rounds %u branches %u side hits %u\n",treeRounds,branches,sideHits);
    if(probeThreshold) fprintf(stderr,"tree resumes %u\n",resumes);
    pausedAt=0;
#ifdef NANO_ANE_BENCH
    if(contextRounds) fprintf(stderr,"context %u core %.4f copy %.4f window %.4f slack %.4f body %.4f tail %.4f\n",
          contextRounds,coreMs/contextRounds,copyMs/contextRounds,headMs/contextRounds,
          slackMs/contextRounds,bodyMs/contextRounds,tailMs/contextRounds);
    if(kvRows) fprintf(stderr,"KV rows %u rel L2 %.6f max %.6f\n",kvRows,sqrt(kvDelta/kvNorm),kvMax);
    // Includes any synchronous Core ML work and event waits before the
    // last commit. This interval is not a CPU command-encoding profile.
    if(measured) fprintf(stderr,"measure %u ms %.4f draft %.4f to_last_commit %.4f\n",
        measured,cycleWall/measured,draftTime/measured,cpuEncode/measured);
    if(zeroStats.b) for(unsigned l=0;l<40;l++){
        unsigned *s=(unsigned *)zeroStats.b.contents+4*l;
        if(s[0]) fprintf(stderr,"sparse %u blocks %u zero %u empty %u empty4 %u\n",l,s[0],s[1],s[2],s[3]);
    }
#endif
    dropPrepared();
    gpuDraw=0;
    previous=discard?0:pos;
#ifdef NANO_MTP_BENCH
    if(!cancelled && !getenv("NANO_MTP_AB")) mtpReplay(pos,treeRounds,prompt);
    if(mtpBatch && mtpAudit.b) fprintf(stderr,"mtp_sync exact %u rows\n",mtpChecked);
    if(mtpLong && mtpAudit.b) fprintf(stderr,"mtp_index prompt %u checked %u\n",prompt,mtpIndexed);
#endif
    draftCacheValid=drafting;
#ifdef NANO_MTP_BENCH
    if(mtpCache && mtpMode){
        if(cancelled || (!targetOnly && (mtpCount!=pos || mtpCount-mtpSynced>mtpCapacity))) previous=0;
        // Adaptive cutoff stops proposals, but the ring still records all
        // consumed rows and mtpFlush keeps their unsynced suffix bounded.
        draftCacheValid=previous!=0 && !targetOnly;
    }
#endif
    int32_t *scratch=history;history=ids;ids=scratch;
#ifdef NANO_CASCADE_COMPARE
    pipeRows=pos<prompt?0:pos+1-prompt-(token==file.eos_id);
    fprintf(stderr,"cascade %d rows %u writes %u separate_context %u\n",cascade,pipeRows,pipeCalls,contextSubmits);
#endif
#ifdef NANO_GAPS
    gapFlush();
#endif
#ifdef NANO_MTP_BENCH
    yieldReport();
#endif
    if(wire) control(0xfffffff2,token!=file.eos_id && !cancelled);
    else printf("{\"done\":\"%s\"}\n",token==file.eos_id || cancelled?"stop":"length");
}

#ifdef NANO_TAIL_CHECK
#include "../../bench/nano_tail.inc"
#endif
static void openNano(char **argv){
    int *keep=NULL;
#if defined(NANO_NATIVE_MTP) && !defined(NANO_BOOT_PROFILE)
    if(binaryWire && mtpOnly && mtpWireExperiment==957 && getenv("NANO_DIRECT_DOWN") &&
       !getenv("NANO_SP_DUAL") && !getenv("NANO_MTP_ORACLE")) keep=directFD;
    if(keep) require(!nano_gguf_keep(&file,argv[1],keep) &&
                     !nano_gguf_keep(&second,argv[2],keep+1),"GGUF open failed");
#endif
    require((keep || (!gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]))) &&
            !strcmp(file.arch,"nemochonk") && file.n_layers==40 && file.n_embd==3072 &&
            file.vocab_size==262144 && !strcmp(file.tok_pre,"tekken-num3"),"expected NemoChonk Nano UD-Q8_K_XL");
    tekInit(&file);
}
#ifdef NANO_BOOT_PROFILE
extern void nano_page_in(void *);
typedef struct {
    size_t next;
    const gguf_file_t *first,*second;
    size_t page;
} NanoPageIn;
_Static_assert(sizeof(NanoPageIn)==32 && offsetof(gguf_file_t,n_tensors)==184 &&
               offsetof(gguf_file_t,tensors)==192,"page-in ABI");
static double bootLast;
static void bootMark(const char *name){
    double now=NSProcessInfo.processInfo.systemUptime;
    if(bootLast) fprintf(stderr,"boot %s %.3f ms\n",name,1000*(now-bootLast));
    bootLast=now;
}
// Move the target pack while its sampled GGUF pages are still resident.
// Preserve dependency order, including column histogram -> ESC12 codes.
static void bootDense(unsigned batch){
    static Graph tile;
    for(unsigned i=0;i<packGraph.n;i+=batch){
        tile.n=MIN(batch,packGraph.n-i);
        nano_copy(tile.steps,packGraph.steps+i,tile.n*sizeof(Step));
        execute(&tile,tile.n,0);
        bootMark("dense");
    }
}
#else
#define bootMark(name) ((void)0)
#endif
#ifdef NANO_NATIVE_MTP
#include "../../bench/nano_quant43.inc"
#endif
int main(int argc,char **argv){
    @autoreleasepool {
        bootMark("start");
#ifdef NANO_MTP_BENCH
        initMtpOnly();
#endif
        binaryWire=getenv("NANO_WIRE")!=NULL;
#ifdef NANO_MTP_BENCH
        require(!binaryWire || !mtpOnly || getenv("NANO_MTP_FORK"),"NAS1 MTP-only needs NANO_MTP_FORK");
#endif
        if(argc==3 && getenv("NANO_TOKENIZE")){
            openNano(argv);
            char *line=NULL;size_t cap=0;ssize_t len;
            for(;;) @autoreleasepool {
                unsigned n;
                if(binaryWire){
                    const NanoWire *w=nano_receive();
                    if(!w) break;
                    n=wirePrompt(w);
                }else{
                    if((len=getline(&line,&cap,stdin))<=0) break;
                    NSData *data=[NSData dataWithBytesNoCopy:line length:len freeWhenDone:NO];
                    n=encode([NSJSONSerialization JSONObjectWithData:data options:0 error:NULL]);
                }
                for(unsigned j=0;j<n;j++) printf("%s%d",j?" ":"",ids[j]);
                puts("");
            }
            free(line);return 0;
        }
#ifdef NANO_MTP_BENCH
        if(binaryWire && getenv("NANO_MTP_FORK")){
            const char *fork=getenv("NANO_MTP_FORK");
            require(getenv("NANO_MTP_AB") && (!strcmp(fork,"957") || !strcmp(fork,"959")),
                    "NAS1 MTP fork requires online mode 957 or 959");
            mtpWireExperiment=atoi(fork);
        }
#endif
        gpu=MTLCreateSystemDefaultDevice();
        require(gpu!=nil,"Metal unavailable");
        int testTree=argc==2 && !strcmp(argv[1],"--test-tree");
        compile(testTree);
        bootMark("compile");
        queue=[gpu newCommandQueue];
        dualSpan=getenv("NANO_DOWN2")!=NULL;
        if(getenv("NANO_SPARSE") && !sparseCompatible()){
            require(argc!=2,"sparse MXFP4 compatibility check failed");
            fprintf(stderr,"Sparse MXFP4 incompatible with this driver, using original kernels\n");
            unsetenv("NANO_SPARSE");
        }
        if(getenv("NANO_BYTE_UP")) byteUp=atoi(getenv("NANO_BYTE_UP"));
        require(byteUp<=3,"invalid byte up mask");
        if(byteUp && !byteUpCompatible()){
            require(argc!=2,"MXFP4 byte compatibility check failed");
            fprintf(stderr,"MXFP4 byte decode differs on this driver, using original kernels\n");
            byteUp=0;
        }
        const char *estimator=getenv("NANO_OPT_MISSES");
        if(estimator){
            require(estimator[0]>='0' && estimator[0]<='2' && !estimator[1],"invalid NANO_OPT_MISSES");
            nano_opt_misses_cfg=estimator[0]-'0';
        }
        if(testTree) checkDraft8();
        if(argc==2 && !strcmp(argv[1],"--test-pack")){ checkPack(); return 0; }
        if(testTree || (argc==2 && !strcmp(argv[1],"--test-state"))){ checkState(testTree); return 0; }
        if(argc==2 && !strcmp(argv[1],"--test-index")){ testIndex(); return 0; }
        if(argc==2 && !strcmp(argv[1],"--test-experts")){ testExperts(); return 0; }
        if(argc==2 && !strcmp(argv[1],"--test-attention")){ testAttention(); return 0; }
        require(argc==3,"usage: mlx-asm-nano shard1 shard2");
        bootMark("probes");
        openNano(argv);
        bootMark("gguf");
        reserveModel();
        bootMark("reserve");
#if defined(NANO_NATIVE_MTP) && !defined(NANO_BOOT_PROFILE)
        autoloadStart(directFD);
#endif
#ifdef NANO_BOOT_PROFILE
        NanoPageIn pageIn={0,&file,&second,vm_page_size};
        dispatch_group_t loading=NULL;
        if(getenv("NANO_PAGE_IN")){
            unsigned lanes=atoi(getenv("NANO_PAGE_IN"));
            require(lanes>=1 && lanes<=8,"invalid page-in width");
            loading=dispatch_group_create();
            dispatch_queue_t q=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
            for(unsigned i=0;i<lanes;i++) dispatch_group_async_f(loading,q,&pageIn,nano_page_in);
        }
#endif
        profile=getenv("NANO_PROFILE")!=NULL;
        profileDecode=getenv("NANO_DECODE_PROFILE")!=NULL;
        draftPath=getenv("NANO_DFLASH");
        treeEnabled=draftPath && getenv("NANO_TREE");
        treeQueue=getenv("NANO_QUEUE")!=NULL;
        treeOverlap=getenv("NANO_OVERLAP")!=NULL;
        if(getenv("NANO_DRAW_RADIUS")) proposalRadius=atof(getenv("NANO_DRAW_RADIUS"));
        if(getenv("NANO_DRAW_COST")) drawCost=atoi(getenv("NANO_DRAW_COST"));
        if(getenv("NANO_PROBE")) probeThreshold=atof(getenv("NANO_PROBE"));
        require(probeThreshold>=0 && probeThreshold<=1,"invalid draft probe");
        if(getenv("NANO_SCHEDULE") && (atoi(getenv("NANO_SCHEDULE"))&PAIR_UP)) byteUp&=1;
        require(!drawCost || (drawCost>16 && drawCost<=48),"invalid draft cost");
        require(proposalRadius>=0 && proposalRadius<=1,"invalid draft radius");
#ifdef NANO_TRACE_MOE
        const char *tracePath=getenv("NANO_TRACE_MOE");
        int fd=tracePath?open(tracePath,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600):-1;
        traceFile=fd>=0?fdopen(fd,"wb"):NULL;
        require(traceFile!=NULL && treeEnabled && !treeQueue,"trace needs fresh path and one tree cycle");
#endif
        int compatible=draftPath && getenv("NANO_SPARSE") && dualSpan && (byteUp&2);
#ifdef NANO_DENSE_COMPARE
        require(compatible,"dense comparison requires sparse, dual span, byte up and draft");
        expertLimit=128;
#else
        if(getenv("NANO_SHORT_EXACT")){
            if(compatible) expertLimit=pairedPrompt && getenv("NANO_HISTORY_EXACT")?128:48;
            else denseLimit=0;
        }
#endif
        build();
#ifdef NANO_NATIVE_MTP
        quantDense();
#endif
        bootMark("build");
        if(getenv("NANO_MQA_EXACT") || getenv("NANO_SHORT_EXACT")) initPromptMQA();
        if(expertLimit && !promptMQA) expertLimit=denseLimit=0;
        historyTile=expertLimit && pairedPrompt?expertLimit:8;
        if(expertLimit>48) expertLimit=48;
        if(denseLimit){
            tensorPrompt=pipelineFor(@"bf_prefill");
            denseTile=pipelineFor(@"dense_exact4x8");
        }
#ifdef NANO_MTP_BENCH
#ifdef NANO_NATIVE_MTP
        if(binaryWire && mtpOnly && mtpWireExperiment==957 && !getenv("NANO_MTP_ORACLE"))
            nativeMtpBuild();
        else
#endif
        {
        mtpBuild();
        mtpSyncBuild();
        mtpForkSelectBuild();
        mtpForkHighBuild();
        mtpIndexBuild(mtpKey.steps[0].args[1],mtpKey.steps[1].args[1],
                      mtpKey.steps[1].args[2],mtpKey.steps[1].args[3]);
        }
        yieldBuild();
        if(getenv("NANO_MTP_AUDIT")){mtpAudit=buf(CTX*256);mtpAuditKeys=buf(CTX*64);}
        if(getenv("NANO_MTP_REFERENCE")){
            mtpReference=malloc((size_t)CTX*3072*4);
            require(mtpReference!=NULL,"MTP reference history");
        }
#endif
        if(getenv("NANO_SCHEDULE")) schedule=atoi(getenv("NANO_SCHEDULE"));
        require(schedule<=31 && !(schedule && (profileDecode || profile)),"invalid schedule or profiling combination");
        if(schedule){
            planDecode(&single,0);
            if(draftPath) planDecode(&verify,1);
        }
#ifdef NANO_NATIVE_MTP
        quantGates();
#endif
#ifdef NANO_MTP_BENCH
        initLong();
#endif
#ifdef NANO_NATIVE_MTP
        if(binaryWire && mtpOnly && mtpWireExperiment==957 && !getenv("NANO_MTP_ORACLE"))
            initVhead();
#endif
        bootMark("plan");
#ifdef NANO_BOOT_PROFILE
        const char *chunks=getenv("NANO_BOOT_DENSE");
        unsigned batch=chunks?atoi(chunks):0;
        require(batch<=2048,"invalid dense batch");
        if(batch) bootDense(batch);
#endif
#if defined(NANO_NATIVE_MTP) && !defined(NANO_BOOT_PROFILE)
        int nativePack=binaryWire && mtpOnly && mtpWireExperiment==957 &&
            !getenv("NANO_SP_DUAL") && !getenv("NANO_MTP_ORACLE");
        if(nativePack){
            require(packSparse(),"sparse transpose");
            require(nano_mtp_pack(queue,packGraph.steps,packGraph.n,0,NULL),"dense packing");
            require(nano_mtp_pack(queue,headPack.steps,headPack.n,0,NULL),"head packing");
        }else
#endif
        {
        for(unsigned j=0;j<sparsePack.n;j++){
            // Submit one layer at a time; page faults across all 28 layers
            // must never be bundled into one watchdog-sensitive command.
            static Graph packOne;
            packOne.steps[0]=sparsePack.steps[j];packOne.n=1;
            execute(&packOne,1,0);
            bootMark("transpose");
#ifndef NANO_SPARSE_COMPARE
            if(!getenv("NANO_SP_DUAL")){
                Buffer original=sparsePack.steps[j].args[0].b;
                [original release];
                sparsePack.steps[j].args[0].b=nil;
            }
#endif
        }
        if(treeEnabled && headPack.n && getenv("NANO_SHORT_HEAD")) initShortDraft();
        if(shortDraft.n && (getenv("NANO_MLP8") || getenv("NANO_BODY8"))){
            initBodyDraft();
            if(getenv("NANO_DF_FUSE")){
                draftFuse=atoi(getenv("NANO_DF_FUSE"));
                require(draftFuse<=7 && getenv("NANO_BODY8"),"draft fusion requires INT8");
                initFusedDraft();
            }
            execute(&bodyPack,bodyPack.n,0);
            bootMark("draft-body");
            if(getenv("NANO_CHECK_FUSE")) checkFusedDraft();
        }
        if(treeEnabled && getenv("NANO_CTX8")){
            buildGpuContext();
            execute(&ctxPack,ctxPack.n,0);
            bootMark("draft-ctx");
        }
#ifdef NANO_ANE_BENCH
        if(treeEnabled && getenv("NANO_ANE_DIR")) initSplitDraft(getenv("NANO_ANE_DIR"));
#endif
#ifdef NANO_BOOT_PROFILE
        if(!batch)
#endif
        if(packGraph.n) execute(&packGraph,packGraph.n,0);
        bootMark("body+dense");
        if(headPack.n) execute(&headPack,headPack.n,0);
        bootMark("head");
        }
#ifdef NANO_BOOT_PROFILE
        if(loading){
            dispatch_group_wait(loading,DISPATCH_TIME_FOREVER);
            dispatch_release(loading);
            bootMark("pages");
        }
#endif
#ifdef NANO_LEX_COMPARE
        initLex();
#endif
        scorePipeline=pipelines[@"index_score"];
        paramWords=params.b.contents;
        controlWords=treeCtl.b.contents;
        ballotWords=ballots.b.contents;
        logitWords=logits.b.contents;
        tapPipeline=pipelines[getenv("NANO_TAP_NORM")?@"df_tap_norm":@"df_tap"];
#ifdef NANO_SUBMIT
        initStaticWeights();
#endif
#ifdef NANO_TAIL_CHECK
        tailCheck();return 0;
#endif
        loadOptions();
        signal(SIGUSR1,cancel);
        if(binaryWire){
#ifdef NANO_NATIVE_TREE
#ifdef NANO_NATIVE_MTP
            if(mtpOnly && mtpWireExperiment==957 && getenv("NANO_MTP_CACHE") &&
               !mtpAudit.b && !mtpReference && !mtpForkTrace && screen.n &&
               !getenv("NANO_MTP_ORACLE"))
#endif
            if(!options.cascade && !options.gpu && !probeThreshold && !profile && !profileDecode && !oracle.b)
                return serveNative();
#endif
            control(0xfffffff0,1);
            const NanoWire *w;
            while((w=nano_receive())) @autoreleasepool { generate(nil,w); }
            return 0;
        }
        setvbuf(stdout,NULL,_IOLBF,0);
#ifdef NANO_ANE_BENCH
        if(aneReady) puts("{\"ready\":true,\"hybrid\":true}");
        else
#endif
            puts("{\"ready\":true}");
        char *line=NULL; size_t cap=0; ssize_t len;
        while((len=getline(&line,&cap,stdin))>0) @autoreleasepool {
            NSData *data=[NSData dataWithBytesNoCopy:line length:len freeWhenDone:NO];
            NSDictionary *req=[NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
            if(![req isKindOfClass:NSDictionary.class] || ![req[@"parts"] isKindOfClass:NSArray.class]){
                puts("{\"error\":\"Invalid request\"}"); continue;
            }
            generate(req,NULL);
        }
        free(line);
    }
    return 0;
}
