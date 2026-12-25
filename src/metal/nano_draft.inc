// Optional Nano DFlash2, TensorFold revision 58774b4. This file is included
// after graph construction helpers; it shares the target's Metal queue.
static Graph contextGraph,draftGraph,verify;
static Graph gpuContext,ctxPack;
static int useGpuContext;
static Ref taps,proposals,selector,predBook,succBook;
static NSDictionary *dfTable;
static NSData *dfFile;
static NSUInteger dfBase;
static const char *draftPath;
enum { VERIFY=4, DRAFT_VOCAB=65536 };

static Ref dfWeight(NSString *key,NSArray *dims){
    NSDictionary *entry=dfTable[key];
    NSArray *offsets=entry[@"data_offsets"];
    require([entry[@"dtype"] isEqual:@"BF16"] && [entry[@"shape"] isEqual:dims] &&
            offsets.count==2,key.UTF8String);
    size_t size=2;
    for(NSNumber *dim in dims) size*=dim.unsignedIntValue;
    size_t off=[offsets[0] unsignedLongLongValue];
    require(off<=dfFile.length-dfBase && size<=dfFile.length-dfBase-off &&
            off+size==[offsets[1] unsignedLongLongValue],key.UTF8String);
    Buffer b=[gpu newBufferWithBytes:(const char *)dfFile.bytes+dfBase+off length:size
                            options:MTLResourceStorageModeShared];
    require(b!=nil,"draft weight allocation");
    return (Ref){b,0,0};
}
static Ref dfConfig(unsigned a,unsigned b){
    Ref r=buf(2);
    memcpy(r.b.contents,(unsigned[]){a,b},8);
    return r;
}
#define DF(g,name,t,s,...) do { \
    Ref args_[]={__VA_ARGS__}; \
    push(g,@#name,t,s,args_,sizeof(args_)/sizeof(Ref)); \
    (g)->steps[(g)->n-1].grid=ROWS; \
} while(0)
static void dfMat(Graph *g,Ref w,Ref x,Ref y,unsigned k,unsigned n){
    DF(g,df_mm,n,32,dfConfig(k,n),w,x,y);
    g->steps[g->n-1].grid=DRAFT_TILES;
}
static void buildDraftReference(Ref emb,Ref output){
    dfFile=[NSData dataWithContentsOfFile:@(draftPath) options:NSDataReadingMappedAlways error:NULL];
    require(dfFile.length==1843449008,"expected TensorFold Nano DFlash2 checkpoint");
    uint64_t length;
    memcpy(&length,dfFile.bytes,8);
    require(length==8872,"draft header");
    dfBase=8+length;
    dfTable=[NSJSONSerialization JSONObjectWithData:[dfFile subdataWithRange:NSMakeRange(8,length)] options:0 error:NULL];
    Graph *c=&contextGraph,*d=&draftGraph;
    taps=buf(BATCH*15360/2);
    Ref ctx=buf(BATCH*1536),x=buf(16*1536),norm=buf(16*1536),dyn=buf(16*768);
    Ref h=buf(16*1536),k=buf(BATCH*512),v=buf(BATCH*512),q=buf(16*1536);
    Ref tmp=buf(16*1536),gate=buf(16*6144),up=buf(16*6144);
    dfMat(c,dfWeight(@"fc.weight",@[@3072,@15360]),taps,ctx,15360,3072);
    DF(c,df_norm,256,256,ctx,dfWeight(@"hidden_norm.weight",@[@3072]),ctx);
    DF(d,df_embed,3072,256,emb,x,params);
    for(unsigned i=0;i<5;i++){
        NSString *prefix=[NSString stringWithFormat:@"layers.%u.",i];
#define DW(key,...) dfWeight([prefix stringByAppendingString:@key],@[__VA_ARGS__])
        Ref kw=DW("self_attn.k_proj.weight",@1024,@3072);
        Ref vw=DW("self_attn.v_proj.weight",@1024,@3072);
        Ref kn=DW("self_attn.k_norm.weight",@128);
        Ref cache=buf((CTX+16)*1024),cfg=dfConfig(0,i);
        dfMat(c,kw,ctx,k,3072,1024);
        dfMat(c,vw,ctx,v,3072,1024);
        DF(c,df_kv,256,128,k,v,kn,cache,params,cfg);
        for(unsigned mlp=0;mlp<2;mlp++){
            Ref w=mlp?DW("post_attention_layernorm.weight",@3072):DW("input_layernorm.weight",@3072);
            Ref base=mlp?DW("mlp_conv.base_kernel",@2,@4,@3072):DW("attention_conv.base_kernel",@2,@4,@3072);
            Ref proj=mlp?DW("mlp_conv.kernel_projection.weight",@1536,@3072):DW("attention_conv.kernel_projection.weight",@1536,@3072);
            DF(d,df_norm,256,256,x,w,norm);
            dfMat(d,proj,norm,dyn,3072,1536);
            DF(d,df_conv,3072,256,norm,dyn,base,h,dfConfig(0,0));
            if(!mlp){
                dfMat(d,DW("self_attn.q_proj.weight",@3072,@3072),h,q,3072,3072);
                dfMat(d,kw,h,k,3072,1024);
                dfMat(d,vw,h,v,3072,1024);
                DF(d,df_kv,256,128,k,v,kn,cache,params,cfg);
                DF(d,df_kv,768,128,q,v,DW("self_attn.q_norm.weight",@128),q,params,dfConfig(1,i));
                DF(d,df_attn,24*256,256,q,cache,tmp,params,cfg);
                dfMat(d,DW("self_attn.o_proj.weight",@3072,@3072),tmp,h,3072,3072);
            }else{
                dfMat(d,DW("mlp.gate_proj.weight",@12288,@3072),h,gate,3072,12288);
                dfMat(d,DW("mlp.up_proj.weight",@12288,@3072),h,up,3072,12288);
                DF(d,df_gate,12288,256,gate,up);
                dfMat(d,DW("mlp.down_proj.weight",@3072,@12288),gate,h,12288,3072);
            }
            DF(d,df_conv,3072,256,h,dyn,base,x,dfConfig(1,0));
        }
#undef DW
    }
    DF(d,df_norm,256,256,x,dfWeight(@"norm.weight",@[@3072]),norm);
    proposals=buf(16*DRAFT_VOCAB/2);
    selector=buf(16*128);
    dfMat(d,output,norm,proposals,3072,DRAFT_VOCAB);
    dfMat(d,dfWeight(@"candidate_selector.hidden_projection.weight",@[@256,@3072]),norm,selector,3072,256);
    predBook=dfWeight(@"candidate_selector.predecessor_codebook",@[@262144,@256]);
    succBook=dfWeight(@"candidate_selector.successor_codebook",@[@262144,@256]);
}
#undef DF
#ifndef NANO_DISPATCH_REFERENCE
typedef struct {
    const char *path;
    id<MTLDevice> device;
    Graph *graphs[2];
    id kernels[8];
    Ref inputs[3];
    Ref *exports[5];
} NanoDraft;
_Static_assert(offsetof(NanoDraft,inputs)==96 && offsetof(NanoDraft,exports)==168 &&
               CTX==65536 && BATCH==512 && DRAFT_VOCAB==65536,"draft recipe ABI");
extern int nano_build_draft(const NanoDraft *);
#endif
#ifdef NANO_MTP_BENCH
#include "../../bench/nano_mtp_only.inc"
#endif
static void buildDraft(Ref emb,Ref output){
#ifdef NANO_MTP_BENCH
    if(mtpOnly){buildMtpOnlyDraft();return;}
#endif
#ifndef NANO_DISPATCH_REFERENCE
    if(!profile && !profileDecode){
        NanoDraft d={draftPath,gpu,{&contextGraph,&draftGraph},
            {pipelineFor(@"df_mm"),pipelineFor(@"df_norm"),pipelineFor(@"df_embed"),
             pipelineFor(@"df_conv"),pipelineFor(@"df_kv"),pipelineFor(@"df_attn"),pipelineFor(@"df_gate")},
            {emb,output,params},{&taps,&proposals,&selector,&predBook,&succBook}};
        require(nano_build_draft(&d),"expected pinned TensorFold DFlash2 header and buffers");
        return;
    }
#endif
    buildDraftReference(emb,output);
}
// Only four verifier rows are needed. Pack the ten independent projections
// vertically, never across the intervening nonlinear RMS normalization.
#ifndef NANO_DISPATCH_REFERENCE
#include "nano_ctx_plan.inc"
#define buildGpuContext buildGpuContextNative
#else
static void buildGpuContext(void){
    Ref hidden=contextGraph.steps[0].args[3],projected=buf(4*10240/2);
    require(contextGraph.n==17,"unexpected context graph");
    for(unsigned stage=0;stage<2;stage++){
        unsigned k=stage?3072:15360,n=stage?10240:3072;
        Ref q=buf(k*n/4),scales=buf(n);
        for(unsigned j=0;j<(stage?10u:1u);j++){
            Step step=contextGraph.steps[stage?2+3*(j/2)+(j%2):0];
            require(step.pipeline==pipelines[@"df_mm"],"unexpected context projection");
            push(&ctxPack,@"ctx_pack",(stage?1024:3072)*32,128,
                 (Ref[]){step.args[1],q,scales,dfConfig(k,j*1024)},4);
        }
        push(&gpuContext,@"ctx_dot",n*32,128,(Ref[]){q,scales,stage?hidden:taps,
             stage?projected:hidden,dfConfig(k,n)},5);
        if(!stage) gpuContext.steps[gpuContext.n++]=contextGraph.steps[1];
    }
    for(unsigned i=0;i<5;i++){
        Step kv=contextGraph.steps[4+3*i];
        require(kv.pipeline==pipelines[@"df_kv"],"unexpected context KV");
        push(&gpuContext,@"ctx_split",4096,256,(Ref[]){projected,kv.args[0],kv.args[1],kv.args[5]},4);
        gpuContext.steps[gpuContext.n++]=kv;
    }
}
#endif
static inline float dfFloat(uint16_t v){
    uint32_t bits=(uint32_t)v<<16;
    float x; memcpy(&x,&bits,4); return x;
}
// Greedy chain over top-32 unary candidates. Restrict only the *draft*
// vocabulary; the verifier always samples the full target distribution.
extern void nano_dfselect(const uint16_t *,const uint16_t *,const uint16_t *,
                          const uint16_t *,unsigned *,unsigned,unsigned);
