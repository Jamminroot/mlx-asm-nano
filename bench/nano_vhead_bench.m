// GPU: the verifier's output head alone, INT8/INT6 screen against the 4-bit
// matrix screen, on saved head inputs (nano_vhead.sh dump). Both graphs share
// the logits buffer; every logit at or above the sampling cutoff must agree
// bit for bit, everything else must stay below it.
// argv: shard1 shard2 dump
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
enum { RECORD=12302, CASES=140 };
static int ascending(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }
static double timed(Graph *g,unsigned first,unsigned end){
    static Graph part;
    part.n=0;
    for(unsigned i=first;i<end;i++) part.steps[part.n++]=g->steps[i];
    id<MTLCommandBuffer> cmd=encodeGraph(&part,part.n,0,VERIFY,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU error");
    return (cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
}
static float cutoff(const float *z){
    const float *m=margin.b.contents;
    float peak=-INFINITY;
    for(unsigned i=0;i<262144;i++) peak=MAX(peak,z[i]);
    return fmaf(m[0],m[1],peak);
}
int main(int argc,char **argv){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        require(gpu!=nil && argc>=3,"usage: nano_vhead_bench shard1 shard2 dump | --compile kernels");
        setenv("NANO_VHEAD","1",1);
        compile(0);
        if(!strcmp(argv[1],"--compile")){
            for(int i=2;i<argc;i++){
                id<MTLComputePipelineState> p=pipelineFor(@(argv[i]));
                require(p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128,argv[i]);
            }
            printf("%d pipelines built\n",argc-2);
            return 0;
        }
        require(argc==4,"dump");
        queue=[gpu newCommandQueue];
        require(!gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"GGUF");
        params=buf(2*BATCH+2);((unsigned *)params.b.contents)[2*BATCH]=VERIFY;
        logits=buf(8*262144);hidden=scratch(3072);
        Ref cfg=buf(3);memcpy(cfg.b.contents,(unsigned[]){3072,262144,262144},12);
        layer=-1;buildScreen(weight("output",30,3072,262144,1),cfg);
        static Graph arms[2],full;
        Ref raw=buf(VERIFY*262144);
        push(&full,@"bf_verify",262144*32,128,(Ref[]){cfg,screen4.steps[4].args[1],hidden,raw},4);
        arms[0]=screen4;
        initVhead();
        arms[1]=screen4;
        require(arms[0].steps[0].pipeline!=arms[1].steps[0].pipeline,"new screen not active");
        for(unsigned i=0;i<headPack.n;i++) @autoreleasepool { printf("pack %u: %.1f ms\n",i,timed(&headPack,i,i+1)/1e3); }
        FILE *f=fopen(argv[3],"rb");
        require(f!=NULL,"dump");
        fseek(f,0,SEEK_END);
        unsigned records=ftell(f)/(4*RECORD),cases=MIN(records,CASES);
        require(cases>=8,"dump too short");
        static float rec[RECORD],kept[VERIFY][262144];
        static double t[2][CASES],head[2][CASES],ratio[CASES],alive[2][CASES*VERIFY];
        for(unsigned c=0;c<cases;c++) @autoreleasepool {
            fseek(f,(long)((size_t)c*records/cases)*4*RECORD,SEEK_SET);
            require(fread(rec,4,RECORD,f)==RECORD,"dump read");
            memcpy(hidden.b.contents,rec,4*3072*4);memcpy(margin.b.contents,rec+4*3072+8,8);
            const float *z=logits.b.contents;
            timed(&full,0,1);
            const float *reference=raw.b.contents;
            for(unsigned j=0;j<2;j++){
                unsigned a=(c&1)?1-j:j;
                timed(arms+a,0,5); // same warm state for both arms
                t[a][c]=(timed(arms+a,0,5)+timed(arms+a,0,5))/2;
                head[a][c]=timed(arms+a,0,2);
                timed(arms+a,0,5);
                for(unsigned r=0;r<VERIFY;r++){
                    unsigned n=0;
                    for(unsigned i=0;i<262144;i++) n+=z[r*262144+i]!=-INFINITY;
                    alive[a][c*VERIFY+r]=n;
                    float lo=cutoff(z+r*262144);
                    const float *want=reference+r*262144;
                    require(lo==cutoff(want),"full BF16 cutoff differs");
                    for(unsigned i=0;i<262144;i++){
                        float got=z[r*262144+i];
                        require(isfinite(want[i]) && (got==want[i] || (got==-INFINITY && want[i]<lo)),
                                "full BF16 score mismatch");
                    }
                    if(!j){ memcpy(kept[r],z+r*262144,sizeof kept[r]);continue; }
                    require(lo==cutoff(kept[r]),"cutoffs differ");
                    for(unsigned i=0;i<262144;i++){
                        float x=kept[r][i],y=z[r*262144+i];
                        require((x>=lo)==(y>=lo) && (x<lo || x==y),"logits differ");
                    }
                }
            }
            ratio[c]=t[1][c]/t[0][c];
        }
        fclose(f);
        for(unsigned a=0;a<2;a++){
            qsort(t[a],cases,8,ascending);qsort(head[a],cases,8,ascending);qsort(alive[a],cases*VERIFY,8,ascending);
            printf("%s: head p50 %.1f p95 %.1f us, screen alone %.1f us, BF16 rows per token p50 %.0f p95 %.0f max %.0f\n",a?"new screen":"INT8/INT6 ",
                t[a][cases/2],t[a][cases*95/100],head[a][cases/2],alive[a][cases*2],alive[a][cases*VERIFY*95/100],alive[a][cases*VERIFY-1]);
        }
        qsort(ratio,cases,8,ascending);
        printf("paired ratio p50 %.3f [p10 %.3f..p90 %.3f], %u inputs, all kept logits identical\n",ratio[cases/2],ratio[cases/10],ratio[cases*9/10],cases);
    }
    return 0;
}
