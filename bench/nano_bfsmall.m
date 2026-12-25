// Prompt kernel bf_small against single-row decode on the real ssm_alpha and
// ssm_beta matrices. Only these tensors and attn_gate are mapped to Metal.
// Usage: test SHARD1.gguf SHARD2.gguf (through nano_bfsmall.sh)
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
enum { GUARD=1024 }; // floats before and after every output
static uint64_t seed=20261227;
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
static void finish(id<MTLCommandBuffer> cmd){
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU failure");
}
// Move input and output bindings by the kernel's native row count.
static void rowwise(Graph *g,unsigned xa,const unsigned *ya,const unsigned *yn,unsigned outs,unsigned rows){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    Step *s=g->steps;
    for(unsigned r=0;r<BATCH;r+=rows){
        s->args[xa].off=(size_t)r*3072*4;
        for(unsigned j=0;j<outs;j++) s->args[ya[j]].off=(size_t)r*yn[j]*4;
        encodeSteps(enc,g,1,0,rows,0);
    }
    [enc endEncoding];finish(cmd);
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==3 && !gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"expected two shards");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        compile(0);
        require(!setenv("NANO_GATE12","1",1),"enable packed gates");
        enum { KINDS=4 };
        static const char *const kinds[KINDS]={"normal","x1e-4","x1e4","outliers+zeros"};
        static const unsigned widths[]={1,2,31,32,33,63,64,65,100,255,256,257,480,481,511,512};
        Ref xs[KINDS];
        for(unsigned k=0;k<KINDS;k++){
            xs[k]=buf(BATCH*3072);
            float *x=xs[k].b.contents;
            for(unsigned j=0;j<BATCH*3072;j++){
                x[j]=value()*(k==1?1e-4f:k==2?1e4f:1.f);
                if(k==3) x[j]*=rnd()%4?0.f:rnd()%64?1.f:300.f;
            }
        }
        Ref poisoned=buf(BATCH*3072),gate=buf(BATCH*1536);
        Ref packedOut[]={buf(BATCH*1536),buf(BATCH*24),buf(BATCH*72)};
        unsigned long long packedValues=0;
        unsigned layers=0,cases=0,failed=0,refs=0,refFailed=0;
        unsigned long long values=0;
        for(layer=0;layer<40;layer++) @autoreleasepool {
            if(!find("ssm_a")) continue;
            layers++;
            const unsigned n[]={1536,24,72};
            single.n=block.n=shortBlock.n=packGraph.n=0;
            recurrentGates(xs[0],packedOut[0],packedOut[1],packedOut[2]);
            require(packGraph.n==1 && single.n==1 && single.steps[0].pipeline==pipelines[@"packed_gates"],"gate wiring");
            finish(encodeGraph(&packGraph,1,0,1,0));
            static Graph four;
            four.n=0;
            push(&four,@"packed_gates4",1632*32,128,single.steps[0].args,8);
            const char *names[]={"attn_gate","ssm_alpha","ssm_beta"};
            Ref w[3],cfg[3],mvOut[3],gateOut[3]={gate};
            for(unsigned i=0;i<3;i++){
                w[i]=block.steps[i].args[1];cfg[i]=block.steps[i].args[0];
                mvOut[i]=buf(BATCH*n[i]);
                if(i) gateOut[i]=buf(BATCH*n[i]);
            }
            static Graph gates;
            gates.n=0;
            push(&gates,@"ssm_gates",1632*32,128,(Ref[]){cfg[0],w[0],xs[0],gate,w[1],gateOut[1],w[2],gateOut[2]},8);
            for(unsigned k=0;k<KINDS;k++){
                gates.steps[0].args[2]=xs[k];
                rowwise(&gates,2,(unsigned[]){3,5,7},n,3,1);
                for(unsigned i=0;i<3;i++) @autoreleasepool {
                    static Graph one,many;
                    one.n=many.n=0;
                    push(&one,@"bf_mv",n[i]*32,128,(Ref[]){cfg[i],w[i],xs[k],mvOut[i]},4);
                    rowwise(&one,2,(unsigned[]){3},&n[i],1,1);
                    const float *want=mvOut[i].b.contents;
                    for(unsigned j=0;j<BATCH*n[i];j++) require(isfinite(want[j]),"reference is not finite");
                    refs++;refFailed+=memcmp(want,gateOut[i].b.contents,BATCH*n[i]*4)!=0;
                    if(!i) continue;
                    // The engine's own block wiring: kernel choice, grid, tiles.
                    unsigned size=GUARD+BATCH*n[i]+GUARD;
                    Ref out=buf(size),y={out.b,GUARD*4,0};
                    buildBlock(&many,BATCH,@"bf_mv",n[i]*32,128,(Ref[]){cfg[i],w[i],poisoned,y},4);
                    require(many.steps[0].pipeline==pipelines[@"bf_small"],"block no longer uses bf_small");
                    // One matrix also runs every width.
                    int full=layers==1 && !k;
                    for(unsigned c=0;c<(full?BATCH:sizeof widths/sizeof *widths);c++) @autoreleasepool {
                        unsigned width=full?c+1:widths[c],padded=(width+31)/32*32;
                        float *x=poisoned.b.contents;
                        memcpy(x,xs[k].b.contents,(size_t)width*3072*4);
                        // NaN in every unused row: any leak becomes visible.
                        memset(x+width*3072,0xff,(size_t)(BATCH-width)*3072*4);
                        uint32_t *o=out.b.contents;
                        for(unsigned j=0;j<size;j++) o[j]=0xa5000000u^j;
                        finish(encodeGraph(&many,1,0,width,0));
                        unsigned bad=memcmp(o+GUARD,want,width*n[i]*4)!=0,outside=0;
                        for(unsigned j=0;j<GUARD;j++) outside+=o[j]!=(0xa5000000u^j);
                        for(unsigned j=GUARD+padded*n[i];j<size;j++) outside+=o[j]!=(0xa5000000u^j);
                        cases++;values+=width*n[i];
                        if(bad || outside){
                            failed++;
                            printf("DIFF layer %d %s %s width %u: rows %s, %u words outside\n",
                                   layer,names[i],kinds[k],width,bad?"differ":"match",outside);
                        }
                    }
                    if(full){
                        // Negative control: one input row must change one output row.
                        float *x=poisoned.b.contents;
                        memcpy(x,xs[k].b.contents,BATCH*3072*4);
                        x[77*3072+1234]+=5;
                        finish(encodeGraph(&many,1,0,BATCH,0));
                        const float *got=(float *)out.b.contents+GUARD;
                        for(unsigned r=0;r<BATCH;r++)
                            require((memcmp(got+r*n[i],want+r*n[i],n[i]*4)!=0)==(r==77),"negative control");
                    }
                    [out.b release];
                }
                for(unsigned rows=1;rows<=4;rows*=4){
                    Graph *g=rows==1?&single:&four;
                    g->steps[0].args[2]=xs[k];
                    for(unsigned i=0;i<3;i++) memset(packedOut[i].b.contents,0xff,BATCH*n[i]*4);
                    rowwise(g,2,(unsigned[]){3,5,7},n,3,rows);
                    for(unsigned i=0;i<3;i++){
                        if(memcmp(mvOut[i].b.contents,packedOut[i].b.contents,BATCH*n[i]*4)){
                            printf("DIFF packed%u layer %d %s %s\n",rows,layer,names[i],kinds[k]);
                            failed++;
                        }
                        packedValues+=BATCH*n[i];
                    }
                }
            }
            [gatePlanes[layer].b release];
            for(unsigned i=0;i<3;i++){
                [w[i].b release];[cfg[i].b release];
                [mvOut[i].b release];
                if(i) [gateOut[i].b release];
            }
        }
        require(layers==32,"missing recurrent layers");
        printf("layers %u, inputs %d kinds, widths 1..512 on the first layer\n",layers,KINDS);
        printf("bf_small vs bf_mv: %u cases, %llu floats, %u failed (bits or bounds)\n",cases,values,failed);
        printf("ssm_gates vs bf_mv: %u matrices x 512 rows, %u differ\n",refs,refFailed);
        printf("packed_gates + packed_gates4 vs bf_mv: %llu floats checked\n",packedValues);
        puts("negative control: only the altered row differs");
        return failed || refFailed;
    }
}
