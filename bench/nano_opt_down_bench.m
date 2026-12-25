// Synthetic GPU comparison of the sparse expert down variants, no model
// weights. 28 projections with distinct weights and 84% zero inputs, one and
// four rows, serial encoder: 0 original, 1-4 as NANO_OPT_DOWN. Every output is
// compared with mode 0. `--compile` only builds the pipelines.
// See nano_opt_down.sh.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
enum { LAYERS=28, PER=16, SAMPLES=21 };
static int ascending(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }
int main(int argc,char **argv){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        require(gpu!=nil,"Metal unavailable");
        compile(0);dualSpan=1;
        const char *layout=getenv("NANO_OPT_DOWN_LAYOUT")?"paired":"original";
        for(NSString *name in @[@"sp_tile_pack",@"sp_dual_span",@"sp_tiled_down",@"sp_opt_span",@"sp_opt_tile"]){
            id<MTLComputePipelineState> p=pipelineFor(name);
            printf("%s layout: %s up to %lu threads per group, %lu bytes of threadgroup memory\n",layout,name.UTF8String,
                   (unsigned long)p.maxTotalThreadsPerThreadgroup,(unsigned long)p.staticThreadgroupMemoryLength);
        }
        if(argc>1 && !strcmp(argv[1],"--compile")) return 0;
        queue=[gpu newCommandQueue];
        params=buf(2*BATCH+2); // execute() reads the row count here
        ((unsigned *)params.b.contents)[2*BATCH]=1;
        for(unsigned m=1;m<=OPT_DOWN_MODES;m++) require(optDownCompatible(m),"fused down differs from grouped_down");
        const size_t blocks=(size_t)PER*128*768;
        Ref q[LAYERS],ex[LAYERS],x[LAYERS],p[LAYERS],ord[LAYERS],out[LAYERS],ref=buf(LAYERS*40*768);
        Ref w=buf(blocks*17/4),masks=buf(40*128),tmp=buf(40*32*768);
        static Graph pack,original[2],graphs[2][OPT_DOWN_MODES+1];
        uint64_t rng=88172645463325252ULL;
#define NEXT() (rng^=rng<<13,rng^=rng>>7,rng^=rng<<17,(unsigned)(rng>>32))
        for(unsigned l=0;l<LAYERS;l++){
            q[l]=buf(blocks*4);ex[l]=buf(blocks/4);x[l]=buf(40*4096);p[l]=buf(80);ord[l]=buf(40);out[l]=buf(40*768);
            uint32_t *words=w.b.contents;
            for(size_t i=0;i<blocks*17/4;i++) words[i]=NEXT();
            for(size_t i=0;i<blocks;i++) ((uint8_t *)w.b.contents)[i*17]=116+(NEXT()&7);
            pack.n=0;push(&pack,@"sp_tile_pack",blocks/4,256,(Ref[]){w,q[l],ex[l]},3);
            execute(&pack,1,0);
            for(unsigned i=0;i<40*4096;i++){ float v=(int32_t)NEXT()*0x1p-31f;((float *)x[l].b.contents)[i]=v>.68f?v*v:0; }
            unsigned *ids=p[l].b.contents,*o=ord[l].b.contents;
            for(unsigned r=0;r<4;r++) for(unsigned j=0;j<10;){ // distinct within a row
                unsigned id=NEXT()%PER,k=0;
                while(k<j && ids[r*20+k]!=id) k++;
                if(k==j) ids[r*20+j++]=id;
            }
            for(unsigned v=0;v<2;v++){
                unsigned rows=v?40:10;
                Ref order=ord[l];
                if(!v){ order=buf(10);for(unsigned j=0;j<10;j++) ((unsigned *)order.b.contents)[j]=j; }
                else for(unsigned j=0;j<40;j++){ // as group_routes
                    unsigned id=ids[j/10*20+j%10],rank=0;
                    for(unsigned k=0;k<40;k++){ unsigned other=ids[k/10*20+k%10];rank+=other<id || (other==id && k<j); }
                    o[rank]=j;
                }
                push(original+v,@"sp_masks",rows*4096,256,(Ref[]){x[l],masks},2);
                push(original+v,@"sp_dual_span",rows*768*4,128,(Ref[]){q[l],ex[l],x[l],masks,p[l],order,tmp},7);
                push(original+v,@"sp_join",rows*768*32,128,(Ref[]){tmp,out[l]},2);
            }
        }
        for(unsigned v=0;v<2;v++){
            for(unsigned m=0;m<=OPT_DOWN_MODES;m++) for(unsigned l=0;l<LAYERS;l++){
                Graph *g=&graphs[v][m];
                g->n+=optDownSteps(original[v].steps+3*l,m,g->steps+g->n);
            }
            double t[OPT_DOWN_MODES+1][SAMPLES],delta[OPT_DOWN_MODES+1][SAMPLES];
            unsigned rows=v?40:10;
            for(int s=-3;s<SAMPLES;s++) @autoreleasepool {
                for(unsigned k=0;k<=OPT_DOWN_MODES;k++){
                    unsigned m=s&1?OPT_DOWN_MODES-k:k; // forward, then backward
                    for(unsigned l=0;l<LAYERS;l++) memset(out[l].b.contents,0xa5,rows*768*4);
                    id<MTLCommandBuffer> cmd=encodeGraph(&graphs[v][m],graphs[v][m].n,0,1,0);
                    [cmd commit];[cmd waitUntilCompleted];
                    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU error");
                    if(s>=0) t[m][s]=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
                    for(unsigned l=0;l<LAYERS;l++){
                        char *r=(char *)ref.b.contents+l*rows*768*4;
                        if(s==-3 && !k) memcpy(r,out[l].b.contents,rows*768*4);
                        else require(!memcmp(r,out[l].b.contents,rows*768*4),"outputs differ");
                    }
                }
            }
            for(unsigned m=0;m<=OPT_DOWN_MODES;m++){
                for(unsigned s=0;s<SAMPLES;s++) delta[m][s]=t[m][s]/t[0][s];
                double sorted[SAMPLES];memcpy(sorted,t[m],sizeof sorted);
                qsort(sorted,SAMPLES,sizeof(double),ascending);qsort(delta[m],SAMPLES,sizeof(double),ascending);
                printf("%s layout, %u row%s, mode %u: median %7.1f us per 28 layers, paired ratio %.3f\n",layout,v?4:1,v?"s":"",m,
                       sorted[SAMPLES/2],delta[m][SAMPLES/2]);
            }
        }
    }
    return 0;
}
