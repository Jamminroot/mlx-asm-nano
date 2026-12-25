// Cost of an exact prompt projection: dense_exactMxN vs bf_prefill and bf_small
// on the real recurrent Q/K/V matrices (3072 -> 3072 + 9216 + 4608 = 16896).
// Usage: test SHARD1.gguf SHARD2.gguf (through nano_dense_parity.sh)
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
typedef struct { const char *name; unsigned m,n; } Variant;
static const Variant variants[]={ // m=0: matmul2d tile, m=1: existing dense<N>
    {"bf_prefill",0,32},{"bf_block",1,8},{"bf_small",1,32},
    {"dense_exact2x8",2,8},{"dense_exact3x8",3,8},{"dense_exact4x4",4,4},{"dense_exact4x8",4,8},{"dense_exact4x16",4,16},
    {"dense_exact6x4",6,4},{"dense_exact6x8",6,8},{"dense_exact8x4",8,4},{"dense_exact8x8",8,8},{"dense_exact2x16",2,16}};
enum { VARIANTS=sizeof variants/sizeof *variants, OUTS=3, ROUNDS=9 };
static uint64_t seed=20261228;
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
static const unsigned outputs[OUTS]={3072,9216,4608};
static Ref w[OUTS],cfg[OUTS],want[OUTS],got[OUTS],x;
static void load(void){
    const char *names[]={"attn_q","attn_k","attn_v"};
    for(unsigned i=0;i<OUTS;i++){
        if(w[i].b) [w[i].b release];
        w[i]=weight(names[i],30,3072,outputs[i],1);
    }
}
static double finish(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> enc){
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU failure");
    return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static void tile(id<MTLComputeCommandEncoder> enc,const Variant *v,unsigned i,unsigned rows,Ref in,Ref out){
    [enc setComputePipelineState:pipelineFor(@(v->name))];
    Ref a[]={cfg[i],w[i],in,out};
    for(unsigned j=0;j<4;j++) [enc setBuffer:a[j].b offset:a[j].off atIndex:j];
    unsigned group=v->m?128:32,threads=v->m?outputs[i]/v->m*32:outputs[i],tiles=(rows+v->n-1)/v->n;
    [enc dispatchThreadgroups:MTLSizeMake(threads/group,v->n==8 && v->m==1?1:tiles,1)
        threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}
// bf_block has a one-dimensional grid, so its tiles are separate dispatches.
static double project(const Variant *v,unsigned rows,unsigned outs){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    for(unsigned i=0;i<outs;i++){
        if(v->m==1 && v->n==8) for(unsigned r=0;r<rows;r+=8){
            Ref in=x,out=got[i];
            in.off+=(size_t)r*3072*4;out.off+=(size_t)r*outputs[i]*4;
            tile(enc,v,i,8,in,out);
        }else tile(enc,v,i,rows,x,got[i]);
    }
    return finish(cmd,enc);
}
static void reference(void){
    static const Variant mv={"bf_mv",1,1};
    for(unsigned r=0;r<BATCH;r+=64){
        id<MTLCommandBuffer> cmd=[queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        for(unsigned t=r;t<r+64;t++) for(unsigned i=0;i<OUTS;i++){
            Ref in=x,out=want[i];
            in.off+=(size_t)t*3072*4;out.off+=(size_t)t*outputs[i]*4;
            tile(enc,&mv,i,1,in,out);
        }
        finish(cmd,enc);
    }
}
static int order2(const void *a,const void *b){
    double p=*(const double *)a,q=*(const double *)b;
    return (p>q)-(p<q);
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==3 && !gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"expected two shards");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n#define NANO_DENSE_VARIANTS 1\n%@\n%@",BATCH,s,source(@"src/metal/nano_dense.metal")];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];
        x=buf(BATCH*3072);
        for(unsigned j=0;j<BATCH*3072;j++) ((float *)x.b.contents)[j]=value()*(rnd()%256?1.f:20.f);
        for(unsigned i=0;i<OUTS;i++){
            cfg[i]=buf(3);memcpy(cfg[i].b.contents,(unsigned[]){3072,outputs[i],outputs[i]},12);
            want[i]=buf(BATCH*outputs[i]);got[i]=buf(BATCH*outputs[i]);
        }
        for(unsigned v=0;v<VARIANTS;v++){
            id<MTLComputePipelineState> p=pipelineFor(@(variants[v].name));
            require(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128,"pipeline limits");
        }
        static const int layers[]={0,20,39};
        static const unsigned widths[]={32,33,100,512};
        unsigned cases=0,failed=0,tested=0;
        for(unsigned a=0;a<3;a++){
            layer=layers[a];
            while(layer && !find("ssm_a")) layer--;
            load();reference();tested++;
            for(unsigned i=0;i<OUTS;i++) for(unsigned j=0;j<BATCH*outputs[i];j++)
                require(isfinite(((float *)want[i].b.contents)[j]),"reference is not finite");
            for(unsigned v=0;v<VARIANTS;v++) for(unsigned c=0;c<4;c++) @autoreleasepool {
                for(unsigned i=0;i<OUTS;i++) memset(got[i].b.contents,0xa5,got[i].b.length);
                project(variants+v,widths[c],OUTS);
                unsigned bad=0,padded=(widths[c]+variants[v].n-1)/variants[v].n*variants[v].n;
                double err=0,ref=0;
                size_t diff=0,all=0;
                for(unsigned i=0;i<OUTS;i++){
                    const float *p=want[i].b.contents,*q=got[i].b.contents;
                    size_t live=(size_t)widths[c]*outputs[i];
                    bad+=memcmp(p,q,live*4)!=0;
                    for(size_t j=(size_t)padded*outputs[i];j<(size_t)BATCH*outputs[i];j++)
                        require(((uint32_t *)q)[j]==0xa5a5a5a5u,"write past the padded batch");
                    if(!variants[v].m) for(size_t j=0;j<live;j++){
                        diff+=p[j]!=q[j];all++;err+=((double)p[j]-q[j])*((double)p[j]-q[j]);ref+=(double)p[j]*p[j];
                    }
                }
                if(!variants[v].m){
                    if(widths[c]==BATCH) printf("layer %d bf_prefill: %.1f%% floats differ, relative L2 %.3g\n",
                                                layer,100.*diff/all,sqrt(err/ref));
                    continue;
                }
                cases++;
                if(bad){failed++;printf("DIFF layer %d %s rows %u\n",layer,variants[v].name,widths[c]);}
            }
        }
        printf("exact variants: %u cases on %u layers, %u with any differing bit\n",cases,tested,failed);
        layer=0;load();
        static const unsigned timed[][2]={{512,3},{512,1},{128,3},{64,3},{40,3},{32,3},{8,3},{8,1}};
        enum { T=sizeof timed/sizeof *timed };
        double med[T][VARIANTS];
        for(unsigned c=0;c<T;c++) @autoreleasepool {
            double ms[VARIANTS][ROUNDS];
            for(int r=-2;r<ROUNDS;r++){
                unsigned seq[VARIANTS];
                for(unsigned j=0;j<VARIANTS;j++) seq[j]=j;
                for(unsigned j=VARIANTS-1;j;j--){unsigned k=rnd()%(j+1),t=seq[j];seq[j]=seq[k];seq[k]=t;}
                for(unsigned j=0;j<VARIANTS;j++){
                    double t=project(variants+seq[j],timed[c][0],timed[c][1]);
                    if(r>=0) ms[seq[j]][r]=t;
                }
            }
            for(unsigned v=0;v<VARIANTS;v++){qsort(ms[v],ROUNDS,sizeof(double),order2);med[c][v]=ms[v][ROUNDS/2];}
        }
        printf("GPU ms, median of %d, shuffled; ratio to bf_prefill\n%-16s",ROUNDS,"rows x outputs");
        for(unsigned c=0;c<T;c++) printf(" %8u x %5u",timed[c][0],timed[c][1]==1?3072:16896);
        puts("");
        for(unsigned v=0;v<VARIANTS;v++){
            printf("%-16s",variants[v].name);
            for(unsigned c=0;c<T;c++) printf(" %8.3f (%4.2f)",med[c][v],med[c][v]/med[c][0]);
            puts("");
        }
        return failed!=0;
    }
}
