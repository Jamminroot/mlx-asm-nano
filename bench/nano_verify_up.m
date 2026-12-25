// Verifier up projection on captured four-row routes and real weights.
// The trace has no latents, so x is synthetic. Reference: expert_up per row;
// baseline: production byte_up_group. Layers run one at a time.
// Usage: test TRACE SHARD1 SHARD2 [layer IDs]   (through nano_verify_up.sh)
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
enum { FRAMES=12, ROUTES=40, UP=4096, BYTES=24*4096*17, ROUNDS=11 };
typedef struct { unsigned layer,ids[80]; float up[ROUTES*UP]; } Frame;
typedef struct { const char *name; unsigned rows; } Variant;
static const Variant variants[]={{"byte_up_group",0},{"verify_up_share2",4},{"verify_up_share4",4},{"verify_up_full",8},{"verify_up_full2",8}};
enum { VARIANTS=sizeof variants/sizeof *variants };
static uint64_t seed=20261230;
static uint32_t rnd(void){ // splitmix64
    uint64_t z=seed+=0x9e3779b97f4a7c15ULL;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;
    return (z^(z>>31))>>32;
}
static float value(void){
    float s=0;
    for(int j=0;j<4;j++) s+=rnd()*0x1p-32f-.5f;
    return s*1.732f;
}
static Ref picks[FRAMES],x[FRAMES],ord[FRAMES],ref,out;
static void run(id<MTLComputeCommandEncoder> enc,const char *name,const Ref *a,unsigned n,unsigned groups,unsigned rows){
    [enc setComputePipelineState:pipelineFor(@(name))];
    for(unsigned j=0;j<n;j++) [enc setBuffer:a[j].b offset:a[j].off atIndex:j];
    [enc dispatchThreadgroups:MTLSizeMake(groups,rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
static double finish(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> enc){
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU failure");
    return 1e6*(cmd.GPUEndTime-cmd.GPUStartTime);
}
// All captured cycles of one layer; returns microseconds per cycle.
static double project(const Variant *v,Ref w){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    for(unsigned f=0;f<FRAMES;f++){
        Ref a[]={w,x[f],{out.b,(size_t)f*ROUTES*UP*4,0},picks[f],ord[f]};
        if(!v->rows) run(enc,v->name,a,5,ROUTES*UP/16,1);
        else run(enc,v->name,a,5,UP/v->rows/4,ROUTES);
    }
    return finish(cmd,enc)/FRAMES;
}
static int order2(const void *a,const void *b){
    double p=*(const double *)a,q=*(const double *)b;
    return (p>q)-(p<q);
}
static double total[VARIANTS];
static unsigned layers,failed,repeated;
static void replay(const Frame *data){
    gguf_file_t *owner;
    const gguf_tensor_t *t=lookup("ffn_up_exps",&owner);
    require(t && t->ggml_type==39 && t->dims[0]==768 && t->dims[1]==UP && t->dims[2]==512,"up weights");
    const uint8_t *src=gguf_tensor_data(owner,t);
    require(src && owner->data_offset+t->offset+(size_t)512*BYTES<=owner->mmap_size,"truncated weights");
    unsigned count=0,remap[512]={},shared=0;
    static unsigned used[512]; // static: read inside the block below
    for(unsigned f=0;f<FRAMES;f++){
        const Frame *r=data+f*28;
        require(r->layer==(unsigned)layer,"trace order");
        unsigned *p=picks[f].b.contents,*o=ord[f].b.contents;
        for(unsigned j=0;j<ROUTES;j++){
            unsigned id=r->ids[j/10*20+j%10],rank=0,first=1;
            require(id<512,"expert index");
            if(!remap[id]){used[count]=id;remap[id]=++count;}
            p[j/10*20+j%10]=remap[id]-1;
            for(unsigned i=0;i<ROUTES;i++){ // group_routes: by expert, then route
                unsigned other=r->ids[i/10*20+i%10];
                rank+=other<id || (other==id && i<j);first&=!(other==id && i<j);
            }
            o[rank]=j;shared+=!first;
        }
    }
    Ref w=buf((size_t)count*BYTES/4);
    dispatch_apply(count,DISPATCH_APPLY_AUTO,^(size_t j){
        memcpy((uint8_t *)w.b.contents+j*BYTES,src+(size_t)used[j]*BYTES,BYTES);
    });
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    for(unsigned f=0;f<FRAMES;f++) for(unsigned r=0;r<4;r++)
        run(enc,"expert_up",(Ref[]){w,{x[f].b,r*3072,0},{ref.b,((size_t)f*ROUTES+r*10)*UP*4,0},{picks[f].b,r*80,0}},4,10*UP/16,1);
    finish(cmd,enc);
    double us[VARIANTS][ROUNDS];
    for(int r=-2;r<ROUNDS;r++) @autoreleasepool {
        unsigned seq[VARIANTS];
        for(unsigned j=0;j<VARIANTS;j++) seq[j]=j;
        for(unsigned j=VARIANTS-1;j;j--){unsigned k=rnd()%(j+1),v=seq[j];seq[j]=seq[k];seq[k]=v;}
        for(unsigned j=0;j<VARIANTS;j++){
            if(r==-2) memset(out.b.contents,0xa5,out.b.length);
            double time=project(variants+seq[j],w);
            if(r>=0) us[seq[j]][r]=time;
            if(r==-2 && memcmp(ref.b.contents,out.b.contents,ref.b.length)){
                failed++;printf("DIFF layer %d %s\n",layer,variants[seq[j]].name);
            }
        }
    }
    printf("layer %2d repeated %4.1f%% us",layer,100.*shared/(FRAMES*ROUTES));
    for(unsigned v=0;v<VARIANTS;v++){
        qsort(us[v],ROUNDS,sizeof(double),order2);
        total[v]+=us[v][ROUNDS/2];printf(" %7.1f",us[v][ROUNDS/2]);
    }
    puts("");
    layers++;repeated+=shared;
    [w.b release];
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    @autoreleasepool {
        require(argc>=4 && !gguf_open(&file,argv[2]) && !gguf_open(&second,argv[3]),"usage: test TRACE SHARD1 SHARD2 [layers]");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"bench/nano_verify_up.metal")];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];
        NSData *trace=[NSData dataWithContentsOfFile:@(argv[1]) options:NSDataReadingMappedAlways error:NULL];
        require(trace.length==sizeof(Frame)*FRAMES*28,"expected 12 cycles of 28 layers");
        ref=buf(FRAMES*ROUTES*UP);out=buf(FRAMES*ROUTES*UP);
        for(unsigned f=0;f<FRAMES;f++){
            picks[f]=buf(80);x[f]=buf(4*768);ord[f]=buf(ROUTES);
            for(unsigned j=0;j<4*768;j++) ((float *)x[f].b.contents)[j]=value();
        }
        for(unsigned v=0;v<VARIANTS;v++) require(pipelineFor(@(variants[v].name)).threadExecutionWidth==32,"SIMD width");
        printf("columns:");
        for(unsigned v=0;v<VARIANTS;v++) printf(" %s",variants[v].name);
        puts("");
        const Frame *f=trace.bytes;
        for(unsigned i=0;i<28;i++) @autoreleasepool {
            layer=f[i].layer;
            int selected=argc==4;
            for(int j=4;j<argc;j++) selected|=layer==atoi(argv[j]);
            if(selected) replay(f+i);
        }
        require(layers,"no layers selected");
        printf("%u layers x %d cycles, repeated routes %.1f%%, %u variants with any differing bit\n",
               layers,FRAMES,100.*repeated/(layers*FRAMES*ROUTES),failed);
        for(unsigned v=0;v<VARIANTS;v++) printf("%-18s %8.1f us per cycle  %.3f\n",variants[v].name,total[v],total[v]/total[0]);
        return failed!=0;
    }
}
