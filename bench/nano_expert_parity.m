// Exact MoE prompt projections vs tiled_up/tiled_down on real MXFP4 experts.
// Reference: expert_up/expert_down, one token at a time, as in decode.
// Latents and routes are synthetic. Usage: test SHARD1.gguf SHARD2.gguf
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
enum { WMAX=48, RMAX=WMAX*10, ROUNDS=9, PACK=512*768*128 };
static uint64_t seed=20261229;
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
static Ref wu,wd,packed,ex,x,mid,sparseMid,routes,map_,slots,masks,tmp,out,want[3];
typedef struct { const char *name; int up; } Variant;
static const Variant variants[]={{"tiled_up",1},{"byte_up_group",1},{"expert_exact_up2",1},{"expert_exact_up4",1},
    {"tiled_down",0},{"sp_tiled_down",0},{"grouped_down",0},{"sp_dual_span",0},{"expert_exact_down2",0},{"expert_exact_down4",0}};
enum { VARIANTS=sizeof variants/sizeof *variants };
static int inexact(unsigned v){return strstr(variants[v].name,"tiled")!=NULL;}
static void run(id<MTLComputeCommandEncoder> enc,const char *name,const Ref *a,unsigned n,unsigned groups,unsigned rows,unsigned group){
    [enc setComputePipelineState:pipelineFor(@(name))];
    for(unsigned j=0;j<n;j++) [enc setBuffer:a[j].b offset:a[j].off atIndex:j];
    [enc dispatchThreadgroups:MTLSizeMake(groups,rows,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}
static double finish(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> enc){
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU failure");
    return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static double project(unsigned v,unsigned width,Ref in){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    const char *name=variants[v].name;
    unsigned nr=width*10,N=variants[v].up?4096:768,tiles=MIN(512u,nr)+nr/16;
    Ref w=variants[v].up?wu:wd;
    if(!strcmp(name,"sp_tiled_down")) run(enc,name,(Ref[]){packed,in,out,map_,ex},5,12,512+nr/16,32);
    else if(inexact(v)) run(enc,name,(Ref[]){w,in,out,map_},4,N/32,512+nr/16,32);
    else if(!strcmp(name,"sp_dual_span")){
        run(enc,"sp_masks",(Ref[]){in,masks},2,nr*16,1,256);
        run(enc,name,(Ref[]){packed,ex,in,masks,routes,slots,tmp},7,nr*24,1,128);
        run(enc,"sp_join",(Ref[]){tmp,out},2,nr*192,1,128);
    }else if(strstr(name,"group")) run(enc,name,(Ref[]){w,in,out,routes,slots},5,nr*N/16,1,128);
    else run(enc,name,(Ref[]){w,in,out,map_},4,N/16,tiles,128);
    return finish(cmd,enc);
}
static void reference(int up,unsigned width,Ref in,Ref dst){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    for(unsigned t=0;t<width;t++){
        Ref a[]={up?wu:wd,in,dst,routes};
        a[1].off=(size_t)t*(up?768:40960)*4;a[2].off=(size_t)t*(up?40960:7680)*4;a[3].off=t*80;
        run(enc,up?"expert_up":"expert_down",a,4,up?2560:480,1,128);
    }
    finish(cmd,enc);
}
// skew: a third of the experts receive most routes.
static unsigned route(unsigned width,int skew){
    unsigned used[512]={},distinct=0;
    memset(routes.b.contents,0,routes.b.length);
    for(unsigned t=0;t<width;t++){
        unsigned *p=(unsigned *)routes.b.contents+20*t;
        for(unsigned k=0;k<10;k++){
            unsigned id,again;
            do{
                id=rnd()%512;
                if(skew && rnd()%8) id=id*id/512*id/512;
                again=0;
                for(unsigned j=0;j<k;j++) again|=p[j]==id;
            }while(again);
            p[k]=id;distinct+=!used[id]++;
        }
    }
    ((unsigned *)params.b.contents)[2*BATCH]=width;
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    run(enc,"route_map",(Ref[]){routes,map_,params},3,1,1,512);
    finish(cmd,enc);
    require(*(unsigned *)map_.b.contents<=MIN(512u,width*10)+width*10/16,"tile bound");
    return distinct;
}
static void load(int from){ // nearest MoE layer at or below, else above
    for(layer=from;layer>=0 && !find("ffn_up_exps");) layer--;
    if(layer<0) for(layer=from;layer<40 && !find("ffn_up_exps");) layer++;
    require(layer<40,"no MoE layer");
    wu=weight("ffn_up_exps",39,768,4096,512);wd=weight("ffn_down_exps",39,4096,768,512);
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    run(enc,"sp_tile_pack",(Ref[]){wd,packed,ex},3,PACK/4/256,1,256);
    finish(cmd,enc);
}
static int order2(const void *a,const void *b){
    double p=*(const double *)a,q=*(const double *)b;
    return (p>q)-(p<q);
}
static double prepare(unsigned width){
    reference(1,width,x,want[0]);
    unsigned live=0,n=width*40960;
    const float *a=want[0].b.contents;
    float *b=sparseMid.b.contents;
    memcpy(mid.b.contents,a,n*4);
    for(unsigned j=0;j<n;j++){
        require(isfinite(a[j]),"reference is not finite");
        live+=a[j]!=0;
    }
    // docs/nano.md: 83.82% of activations are zero on real prompts.
    unsigned keep=(unsigned)MIN(4294967295.,.1618*n/live*4294967296.);
    for(unsigned j=0;j<n;j++) b[j]=rnd()<=keep?a[j]:0;
    reference(0,width,mid,want[1]);reference(0,width,sparseMid,want[2]);
    return (double)live/n;
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    @autoreleasepool {
        require(argc==3 && !gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"expected two shards");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@\n%@",BATCH,s,source(@"src/metal/nano_sparse.metal"),
            [@"#define NANO_EXPERT_VARIANTS 1\n" stringByAppendingString:source(@"src/metal/nano_expert.metal")]];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];
        params=buf(2*BATCH+64);routes=buf(WMAX*20);map_=buf(4+10*BATCH+4*(512+BATCH*10/16));slots=map_;slots.off=4;
        x=buf(WMAX*768);mid=buf(RMAX*4096);sparseMid=buf(RMAX*4096);out=buf(RMAX*4096+1024);
        for(unsigned j=0;j<3;j++) want[j]=buf(RMAX*4096);
        packed=buf(PACK*4);ex=buf(PACK/4);masks=buf(RMAX*128);tmp=buf(RMAX*32*768);
        for(unsigned j=0;j<WMAX*768;j++) ((float *)x.b.contents)[j]=value();
        for(unsigned v=0;v<VARIANTS;v++) require(pipelineFor(@(variants[v].name)).threadExecutionWidth==32,"SIMD width");

        static const int layers[]={39,20,1};
        static const unsigned widths[]={32,33,40,47,48};
        unsigned cases=0,failed=0;
        double worst[2]={};
        for(unsigned a=0;a<3;a++) @autoreleasepool {
            load(layers[a]);
            for(unsigned c=0;c<5;c++) for(int skew=0;skew<2;skew++){
                unsigned width=widths[c];
                route(width,skew);prepare(width);
                for(unsigned v=0;v<VARIANTS;v++) for(unsigned m=variants[v].up?0:1;m<(variants[v].up?1u:3u);m++) @autoreleasepool {
                    size_t n=(size_t)width*10*(variants[v].up?4096:768);
                    memset(out.b.contents,0xa5,out.b.length);
                    project(v,width,m==0?x:m==1?mid:sparseMid);
                    const float *p=want[m].b.contents,*q=out.b.contents;
                    for(unsigned j=0;j<1024;j++) require(((uint32_t *)q)[n+j]==0xa5a5a5a5u,"write past the last route");
                    if(inexact(v)){
                        double e=0,r=0;
                        for(size_t j=0;j<n;j++){double d=(double)p[j]-q[j];e+=d*d;r+=(double)p[j]*p[j];}
                        worst[!variants[v].up]=MAX(worst[!variants[v].up],sqrt(e/r));
                        continue;
                    }
                    cases++;
                    if(memcmp(p,q,n*4)){
                        size_t bad=0;
                        for(size_t j=0;j<n;j++) bad+=memcmp(p+j,q+j,4)!=0;
                        failed++;printf("DIFF layer %d %s input %u rows %u skew %d: %zu/%zu\n",layer,variants[v].name,m,width,skew,bad,n);
                    }
                }
            }
        }
        printf("tiled kernels vs decode: worst relative L2 up %.3g down %.3g\n",worst[0],worst[1]);
        printf("exact variants: %u cases, %u with any differing bit\n",cases,failed);
        // Negative control: one latent row changes only that token's ten routes.
        float *f=(float *)x.b.contents+17*768+5;
        *f+=4;project(3,48,x);*f-=4;
        for(unsigned r=0;r<RMAX;r++)
            require((memcmp((float *)want[0].b.contents+r*4096,(float *)out.b.contents+r*4096,16384)!=0)==(r/10==17),"negative control");
        puts("negative control: only the altered token's routes differ");

        load(20);
        puts("GPU ms, median of 9, shuffled. Down input: up output, then thinned to 16% nonzero as measured on real prompts");
        for(int skew=0;skew<2;skew++) for(unsigned c=0;c<3;c++) @autoreleasepool {
            unsigned width=32+8*c,distinct=route(width,skew);
            double live=prepare(width),ms[VARIANTS][2][ROUNDS];
            for(int r=-2;r<ROUNDS;r++){
                unsigned seq[VARIANTS*2];
                for(unsigned j=0;j<VARIANTS*2;j++) seq[j]=j;
                for(unsigned j=VARIANTS*2-1;j;j--){unsigned k=rnd()%(j+1),t=seq[j];seq[j]=seq[k];seq[k]=t;}
                for(unsigned j=0;j<VARIANTS*2;j++){
                    unsigned v=seq[j]/2,m=seq[j]%2;
                    if(variants[v].up && m) continue;
                    double t=project(v,width,variants[v].up?x:m?sparseMid:mid);
                    if(r>=0) ms[v][m][r]=t;
                }
            }
            printf("rows %u, %s routes: %u experts, nonzero %.0f%% / 16%%\n",width,skew?"skewed":"uniform",distinct,100*live);
            for(unsigned v=0;v<VARIANTS;v++){
                printf("  %-20s",variants[v].name);
                for(unsigned m=0;m<(variants[v].up?1u:2u);m++){
                    qsort(ms[v][m],ROUNDS,sizeof(double),order2);printf(" %7.3f",ms[v][m][ROUNDS/2]);
                }
                puts("");
            }
        }
        return failed!=0;
    }
}
