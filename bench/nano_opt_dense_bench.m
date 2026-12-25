// Synthetic GPU comparison without model weights. SETS layers of nine dense
// matrices with their own planes (larger than any cache), concurrent encoder
// with the worker's barriers: QKV share a wave, everything else is alone.
// Arms: 0 packed_mv/esc12, R row12 with 128 threads, 1-3 as NANO_OPT_DENSE.
// The R/1 pair isolates threadgroup size. Outputs are compared with BF16.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
enum { SETS=12, MATRICES=9, ARMS=5, SAMPLES=25, OUT=12288 };
static const unsigned shape[MATRICES][2]={{3072,3072},{3072,9216},{3072,4608},{1536,3072},{3072,768},{768,3072},
    {3072,4096},{4096,3072},{4096,3072}}; // the last one uses column escapes
static int ascending(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }
static double timed(Graph *g){
    id<MTLCommandBuffer> cmd=encodeGraph(g,g->n,0,1,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU error");
    return (cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
}
int main(int argc,char **argv){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        require(gpu!=nil,"Metal unavailable");
        require(getenv("NANO_OPT_DENSE") && getenv("NANO_ESC12"),"run through nano_opt_dense.sh");
        compile(0);
        for(unsigned kind=0;kind<2;kind++) for(unsigned m=0;m<=OPT_DENSE_MODES;m++) for(unsigned v=0;v<2;v++){
            id<MTLComputePipelineState> p=pipelineFor(optDenseNames[kind][m][v]);
            require(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128,"pipeline limits");
        }
        for(NSString *name in @[@"od_pack_tile",@"od_pack_tileq",@"od_pack_esc",@"od_pack_escq",@"row12_mv2",@"row12_verify2"]) (void)pipelineFor(name);
        puts("all pipelines built");
        if(argc>1 && !strcmp(argv[1],"--compile")) return 0;
        queue=[gpu newCommandQueue];
        params=buf(2*BATCH+2); // execute() reads the row count here
        ((unsigned *)params.b.contents)[2*BATCH]=1;
        for(unsigned m=1;m<=OPT_DENSE_MODES;m++) require(optDenseCompatible(m),"dense kernels differ from bf_mv");
        static Graph arms[2][ARMS],raw[2],pack;
        Ref x=buf(4*4096),w[MATRICES],col[MATRICES];
        for(unsigned i=0;i<4*4096;i++) ((float *)x.b.contents)[i]=checkValue();
        uint64_t rng=88172645463325252ULL;
        for(unsigned i=0;i<MATRICES;i++){ // sets share the BF16 source and differ in plane addresses
            size_t n=(size_t)shape[i][0]*shape[i][1];
            w[i]=buf(n/2);col[i]=buf(shape[i][0]/4);
            uint16_t *p=w[i].b.contents;
            for(size_t j=0;j<n;j++){
                rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;
                unsigned r=rng>>40,e=118-__builtin_ctz(r|1u<<16)-(i==8 && j%shape[i][0]%9==4?12:0);
                p[j]=(r>>8&0x807f)|(e<<7);
            }
            for(unsigned j=0;j<shape[i][0];j++) ((uint8_t *)col[i].b.contents)[j]=i==8 && j%9==4?92:104;
        }
        size_t bytes=0;
        for(unsigned s=0;s<SETS;s++) for(unsigned i=0;i<MATRICES;i++){
            const unsigned k=shape[i][0],n=shape[i][1],kind=i==8;
            const size_t size=(size_t)k*n;
            Ref cfg=buf(3);memcpy(cfg.b.contents,(unsigned[]){k,n,n},12);
            Ref plane[2][3];
            for(unsigned q=0;q<2;q++){
                plane[q][0]=buf(size/4);plane[q][1]=buf(size/8);plane[q][2]=kind?col[i]:buf(size/512);
                pack.n=0;
                push(&pack,kind?(q?@"od_pack_escq":@"od_pack_esc"):(q?@"od_pack_tileq":@"od_pack_tile"),size/4,128,
                     (Ref[]){cfg,w[i],plane[q][0],plane[q][1],plane[q][2]},5);
                execute(&pack,1,0);
            }
            bytes+=size*3/2;
            for(unsigned v=0;v<2;v++){
                Ref ref=buf(OUT*4),out=buf(OUT*4);
                push(&raw[v],v?@"bf_verify":@"bf_mv",n*32,128,(Ref[]){cfg,w[i],x,ref},4);
                for(unsigned a=0;a<ARMS;a++){
                    unsigned mode=a<2?0:a-1;
                    Ref *p=plane[mode==3];
                    push(&arms[v][a],@"packed_mv",n*32,128,(Ref[]){cfg,w[i],x,out,p[0],p[1],p[2]},7);
                    Step *step=arms[v][a].steps+arms[v][a].n-1;
                    optDenseSet(step,kind,mode,v);
                    if(a==1 && !kind){step->pipeline=pipelineFor(v?@"row12_verify2":@"row12_mv2");step->threads/=2;}
                    step->parallel=i==1 || i==2;
                }
            }
        }
        schedule=WAVES;
        const char *label[ARMS]={"0","R","1","2","3"};
        for(unsigned v=0;v<2;v++){
            Graph *live=v?&verify:&single; // only these use the concurrent encoder
            *live=raw[v];timed(live);
            double t[ARMS][SAMPLES],ratio[SAMPLES];
            for(int s=-3;s<SAMPLES;s++) @autoreleasepool {
                for(unsigned j=0;j<ARMS;j++){
                    unsigned a=((s&1?ARMS-1-j:j)+(s+3)/2)%ARMS; // rotate and reverse
                    for(unsigned i=0;i<arms[v][a].n;i++) memset(arms[v][a].steps[i].args[3].b.contents,0xa5,64);
                    *live=arms[v][a];
                    double us=timed(live);
                    if(s>=0) t[a][s]=us;
                    for(unsigned i=0;i<live->n;i++){
                        const unsigned *cfg=live->steps[i].args[0].b.contents;
                        if(!getenv("NANO_DRY")) require(!memcmp(live->steps[i].args[3].b.contents,raw[v].steps[i].args[3].b.contents,cfg[1]*(v?16:4)),"outputs differ");
                    }
                }
            }
            for(unsigned a=0;a<ARMS;a++){
                for(unsigned s=0;s<SAMPLES;s++) ratio[s]=t[a][s]/t[0][s];
                qsort(ratio,SAMPLES,sizeof(double),ascending);
                double sorted[SAMPLES];memcpy(sorted,t[a],sizeof sorted);qsort(sorted,SAMPLES,sizeof(double),ascending);
                printf("%u row%s, arm %s: median %8.1f us, %5.1f GB/s, paired ratio %.3f\n",v?4:1,v?"s":"",label[a],
                       sorted[SAMPLES/2],bytes/sorted[SAMPLES/2]/1e3,ratio[SAMPLES/2]);
            }
        }
    }
    return 0;
}
