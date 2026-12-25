// GPU: index_weights + index_score + index_top against long_prep + long_dot +
// long_top, 512 rows, the real indexer matrices of two layers and synthetic
// activations that drift along the prompt. Per length: the time of every
// kernel, the selected positions (must be equal), the largest error of the
// approximate scores as a part of its bound, open positions and fallbacks.
// Then the same with every row forced to fall back, and with repeated keys.
// argv: shard1 shard2 [--compile]
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
enum { SAMPLES=5 };
static const unsigned lengths[]={2560,8192,16384,32768,65536};
static int ascending(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }
static double median(double *v){ qsort(v,SAMPLES,sizeof *v,ascending);return v[SAMPLES/2]; }
static double timed(const Step *steps,unsigned n,unsigned end){
    static Graph g;
    memcpy(g.steps,steps,n*sizeof(Step));g.n=n;
    id<MTLCommandBuffer> cmd=encodeGraph(&g,n,end,BATCH,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU error");
    return (cmd.GPUEndTime-cmd.GPUStartTime)*1e3;
}
static uint64_t seed;
static float noise(void){ seed=seed*6364136223846793005ULL+1442695040888963407ULL;return (int32_t)(seed>>32)*0x1p-31f; }
// Activations of 512 positions. period: positions repeat, so keys do too.
static void activations(float *x,unsigned block_,unsigned period){
    static float last[3072];
    if(period){
        for(unsigned t=0;t<BATCH;t++){ seed=99+t%period;noise();for(unsigned i=0;i<3072;i++) x[t*3072+i]=noise(); }
        return;
    }
    if(!block_) memset(last,0,sizeof last);
    for(unsigned t=0;t<BATCH;t++) for(unsigned i=0;i<3072;i++) x[t*3072+i]=last[i]=.9f*last[i]+noise();
}
static float exactScore(unsigned v){ v^=(v>>31)?0x80000000u:0xffffffffu;float f;memcpy(&f,&v,4);return f; }
int main(int argc,char **argv){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        require(gpu!=nil && argc>=3,"usage: nano_long41_bench shard1 shard2 [--compile]");
        initMtpOnly();
        compile(0);
        require(longPipelines(),"long pipelines");
        NSString *names[]={@"index_weights",@"index_score",@"index_top",@"long_prep",@"long_dot",@"long_top"};
        for(unsigned i=0;i<6;i++){
            id<MTLComputePipelineState> p=pipelineFor(names[i]);
            printf("%s: up to %lu threads, %lu bytes of threadgroup memory\n",names[i].UTF8String,p.maxTotalThreadsPerThreadgroup,p.staticThreadgroupMemoryLength);
            require(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=(i%3==2?256u:128u),"pipeline limits");
        }
        if(argc>3) return 0;
        queue=[gpu newCommandQueue];
        scorePipeline=pipelineFor(@"index_score");
        require(!gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"GGUF");
        params=buf(2*BATCH+2);
        unsigned *p=params.b.contents,found[40],n=0,bad=0;
        for(layer=0;layer<40;layer++) if(find("indexer.attn_k")) found[n++]=layer;
        printf("%u layers with an index\n",n);
        require(n==LONG_LAYERS,"index layers");
        Ref x=scratch(3072),ik=scratch(128),ix=scratch(3072),iq=scratch(512),iw=scratch(4),scores=scratch(CTX),indices=scratch(2048);
        Ref keys=buf(CTX*64);
        for(unsigned which=0;which<2;which++){
            layer=found[which?n-1:0];
            block.n=0;
            mv("indexer.attn_k",x,ik,3072,128);
            RUN(index_key,128,128,ik,W("indexer.k_norm",128),W("indexer.k_norm.bias",128),keys,params);
            RUN(index_query,256,256,x,W("indexer.q_norm",3072),W("indexer.q_norm.bias",3072),ix);
            mv("indexer.attn_q_b",ix,iq,3072,512);
            RUN(index_weights,128,128,x,weight("indexer.proj",0,3072,4,1),iw);
            RUN(index_score,CTX*32,128,iq,keys,iw,scores,params);
            RUN(index_top,256,256,scores,indices,params);
            require(block.n==7,"index graph");
            longCollect(&block);
            require(longCount==1,"index graph");
            LongLayer *l=longLayers;
            if(!which){
                double at=CFAbsoluteTimeGetCurrent();
                int ok=longCompatible();
                printf("startup check: %s in %.0f ms\n",ok?"passed":"FAILED",(CFAbsoluteTimeGetCurrent()-at)*1e3);
                bad+=!ok;
                struct { unsigned step;NSString *name; } broken[]={{0,@"long_prep_bound"},{1,@"long_dot_half"},{2,@"long_top_off"},{2,@"long_top_skip"}};
                for(unsigned i=0;i<4;i++){
                    id<MTLComputePipelineState> good=l->now[broken[i].step].pipeline;
                    l->now[broken[i].step].pipeline=pipelineFor(broken[i].name);
                    ok=longCompatible();
                    printf("startup check with %s: %s\n",broken[i].name.UTF8String,ok?"PASSED, must not":"rejected");
                    bad+=ok;
                    l->now[broken[i].step].pipeline=good;
                }
                fflush(stdout);
            }
            unsigned *stats=longStats.b.contents,*idx=indices.b.contents;
            float *bound=l->now[0].args[6].b.contents,real=*bound;
            printf("\nlayer %d, |key| <= %.1f\n%7s %7s | %7s %7s %7s | %7s %7s %7s | %7s %7s %6s | %6s %8s %5s\n",layer,real,
                   "length","data","weights","score","top","prep","dot","top","old ms","new ms","ratio","open","error/E","back");
            for(unsigned kind=0;kind<3;kind++){ // drifting, forced fallback, repeated keys
                const char *data=(const char *[]){"drift","forced","repeat"}[kind];
                unsigned want=0;
                for(unsigned b=0;b<(kind?16u:CTX/BATCH);b++) @autoreleasepool {
                    unsigned end=(b+1)*BATCH;
                    seed=which*1000+b+1;
                    activations(x.b.contents,b,kind==2?16:0);
                    for(unsigned t=0;t<BATCH;t++){ p[2*t]=0;p[2*t+1]=end-BATCH+t; }
                    p[2*BATCH]=BATCH;p[2*BATCH+1]=0;
                    timed(block.steps,4,end); // keys and queries
                    if(end!=(kind?8192:lengths[want])) continue;
                    want++;
                    *bound=kind==1?INFINITY:real;
                    double each[6][SAMPLES],both[2][SAMPLES];
                    static unsigned ref[BATCH*2048];
                    unsigned differs=0;
                    memset(stats,0,16);
                    for(int s=-1;s<SAMPLES;s++){
                        double t[6],w[2];
                        for(unsigned m=0;m<2;m++){
                            unsigned arm=(s&1)^m;
                            const Step *steps=arm?l->now:l->old;
                            memset(idx,0xff,BATCH*2048*4);
                            w[arm]=timed(steps,3,end);
                            if(!arm){ if(s<0) memcpy(ref,idx,sizeof ref);else differs+=!!memcmp(ref,idx,sizeof ref); }
                            else if(s>=0) differs+=longDiffer(data,ref,idx,BATCH);
                            for(unsigned i=0;i<3;i++) t[arm*3+i]=timed(steps+i,1,end);
                        }
                        if(s>=0){ for(unsigned i=0;i<6;i++) each[i][s]=t[i];both[0][s]=w[0];both[1][s]=w[1]; }
                    }
                    // The first command of the warm sample ran the new arm before ref existed; its counters stay.
                    double open=stats[0]?(double)stats[1]/stats[0]:0,back=stats[0]?100.*stats[2]/stats[0]:0;
                    // Errors of eight rows.
                    double worst=0;
                    if(kind!=1){
                        const float *a=scores.b.contents;const unsigned *e=scores.b.contents;
                        static float approx[8][CTX];
                        timed(l->now,2,end);
                        const float *row=l->now[0].args[5].b.contents;
                        for(unsigned r=0;r<8;r++) memcpy(approx[r],a+(r*73)*(size_t)CTX,CTX*4);
                        double limit[8];
                        for(unsigned r=0;r<8;r++) limit[r]=row[r*73*8+4];
                        timed(l->old,2,end);
                        for(unsigned r=0;r<8;r++) for(unsigned j=0;j<=p[2*r*73+1];j++)
                            worst=fmax(worst,fabs((double)approx[r][j]-exactScore(e[(r*73)*(size_t)CTX+j]))/limit[r]);
                    }
                    double v[8];
                    for(unsigned i=0;i<6;i++) v[i]=median(each[i]);
                    v[6]=median(both[0]);v[7]=median(both[1]);
                    printf("%7u %7s | %7.3f %7.3f %7.3f | %7.3f %7.3f %7.3f | %7.3f %7.3f %6.3f | %6.1f %8.4f %4.0f%%%s\n",end,data,
                           v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[7]/v[6],open,worst,back,differs?"  DIFFERS":worst>1?"  BOUND BROKEN":"");
                    fflush(stdout);
                    bad+=differs || worst>1 || (kind==1 && back!=100);
                    *bound=real;
                }
            }
        }
        printf("\nselected positions: %s\n",bad?"FAILED":"identical everywhere");
        return !!bad;
    }
}
