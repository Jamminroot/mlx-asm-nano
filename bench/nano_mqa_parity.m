// Differential test of mqa_exactN against decode's mqa_part + mqa_join.
// Synthetic Q and KV only; run through nano_mqa_parity.sh.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
enum { ROWS_MAX=512, SPARSE_CTX=4096, CHUNK=64 };
static uint64_t seed=20261226;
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
static Ref q,kv,y,want,part,pos,indices;
static Ref at(Ref r,size_t bytes){r.off+=bytes;return r;}
static void run(id<MTLComputeCommandEncoder> enc,NSString *name,const Ref *args,unsigned n,
                unsigned groups,unsigned rows,unsigned group){
    [enc setComputePipelineState:pipelineFor(name)];
    for(unsigned j=0;j<n;j++) [enc setBuffer:args[j].b offset:args[j].off atIndex:j];
    [enc dispatchThreadgroups:MTLSizeMake(groups,rows,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}
// mode 0: decode kernels, 1: current mqa, 2/4/8: mqa_exact with N=mode/2.
static double attend(unsigned mode,unsigned rows,Ref out){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    if(!mode) for(unsigned r=0;r<rows;r+=CHUNK){
        // The parameter window must keep p[MAX_BATCH].y at zero: not a tree.
        unsigned n=MIN(rows-r,(unsigned)CHUNK);
        run(enc,@"mqa_part",(Ref[]){at(q,(size_t)r*16896*4),kv,part,at(pos,r*8),at(indices,(size_t)r*8192)},5,128,n,128);
        run(enc,@"mqa_join",(Ref[]){part,at(out,(size_t)r*16384)},2,32,n,128);
    }else if(mode==1) run(enc,@"mqa",(Ref[]){q,kv,out,pos,indices},5,16,rows,256);
    else promptAttention(enc,(Ref[]){q,kv,out,pos,indices},rows,mode/2);
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU failure");
    return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static void place(unsigned start,unsigned rows){
    unsigned *p=pos.b.contents,*ix=indices.b.contents;
    memset(p,0,pos.b.length);
    for(unsigned r=0;r<rows;r++){
        p[2*r]=rnd();p[2*r+1]=start+r;
        if(start+r<2048) continue;
        // Exactly 2048 increasing positions out of start+r+1.
        unsigned need=2048,left=start+r+1,n=0;
        for(unsigned j=0;need;j++,left--) if(rnd()%left<need){ix[r*2048+n++]=j;need--;}
    }
}
static int order2(const void *a,const void *b){
    double x=*(const double *)a,z=*(const double *)b;
    return (x>z)-(x<z);
}
int main(void){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"src/metal/nano_mqa.metal")];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];
        initPromptMQA();
        for(unsigned n=1;n<=4;n*=2){
            id<MTLComputePipelineState> p=pipelineFor([NSString stringWithFormat:@"mqa_exact%u",n]);
            printf("mqa_exact%u: max threads %u, simd %u, threadgroup bytes %u\n",n,(unsigned)p.maxTotalThreadsPerThreadgroup,
                   (unsigned)p.threadExecutionWidth,(unsigned)p.staticThreadgroupMemoryLength);
            require(p.maxTotalThreadsPerThreadgroup>=1024 && p.threadExecutionWidth==32,"mqa_exact needs 1024 threads");
        }
        q=buf(ROWS_MAX*16896);kv=buf(SPARSE_CTX*256);y=buf(ROWS_MAX*4096);want=buf(ROWS_MAX*4096);
        part=buf(CHUNK*16*32*65*4);pos=buf(2*(2*BATCH+CHUNK));indices=buf(ROWS_MAX*2048);
        for(size_t j=0;j<SPARSE_CTX*512;j++) ((__fp16 *)kv.b.contents)[j]=value();
        static const unsigned cases[][2]={{0,32},{0,33},{0,512},{1,511},{7,500},{31,64},{100,255},{1000,128},
            {1536,512},{1537,511},{2016,32},{2047,1},{0,1},{0,7},{2048,64},{3000,37},
            {2041,8},{2042,8},{2043,8},{2044,8},{2045,8},{2046,8},{2047,8},{1801,512}};
        static const unsigned modes[]={2,4,8,1};
        unsigned failed=0,checked=0;
        for(unsigned sharp=0;sharp<2;sharp++){
            for(size_t j=0;j<ROWS_MAX*16896;j++) ((float *)q.b.contents)[j]=value()*(sharp?6:1);
            uint64_t oldDiff=0,oldAll=0;
            double oldMax=0;
            for(unsigned c=0;c<sizeof cases/sizeof *cases;c++) @autoreleasepool {
                unsigned start=cases[c][0],rows=cases[c][1];
                place(start,rows);
                memset(want.b.contents,0xa5,want.b.length);
                attend(0,rows,want);
                const float *w=want.b.contents;
                for(unsigned j=0;j<rows*4096;j++) require(isfinite(w[j]),"reference is not finite");
                for(unsigned m=0;m<4;m++){
                    if(start>=2048 && modes[m]>2) continue; // sparse rows: N=1 only
                    memset(y.b.contents,0xa5,y.b.length);
                    attend(modes[m],rows,y);
                    const float *got=y.b.contents;
                    if(modes[m]==1){
                        for(unsigned j=0;j<rows*4096;j++){
                            oldDiff+=memcmp(got+j,w+j,4)!=0;oldMax=MAX(oldMax,fabs((double)got[j]-w[j]));
                        }
                        oldAll+=rows*4096;
                    }else{
                        checked++;
                        // Includes the untouched rows after the batch.
                        if(memcmp(got,w,y.b.length)){
                            unsigned bad=0;
                            for(unsigned j=0;j<ROWS_MAX*4096;j++) bad+=memcmp(got+j,w+j,4)!=0;
                            failed++;printf("DIFF N=%u start %u rows %u sharp %u: %u floats\n",modes[m]/2,start,rows,sharp,bad);
                        }
                    }
                }
            }
            printf("Q x%d: current mqa differs from decode in %.1f%% of floats, max abs %.3g\n",sharp?6:1,100.*oldDiff/oldAll,oldMax);
        }
        printf("mqa_exact: %u cases, %u with any differing bit\n",checked,failed);
        // Negative control: one changed Q value must alter one head of one row.
        place(0,64);attend(8,64,want);
        float *f=(float *)q.b.contents+41*16896+5*256+3,old=*f;
        *f+=1;attend(8,64,y);*f=old;
        unsigned heads=0;
        for(unsigned j=0;j<64*16;j++) if(memcmp((float *)want.b.contents+j*256,(float *)y.b.contents+j*256,1024)){
            heads++;require(j==41*16+5,"negative control hit the wrong head");
        }
        require(heads==1,"negative control missed");
        puts("negative control: only the altered head differs");

        enum { ROUNDS=15 };
        static const unsigned timed[][2]={{0,512},{1536,512},{1920,128},{2016,32},{2048,512}};
        static const unsigned order[]={1,0,2,4,8};
        puts("GPU ms, median of 15, shuffled: start rows |  mqa  part+join  N=1  N=2  N=4");
        for(unsigned c=0;c<sizeof timed/sizeof *timed;c++) @autoreleasepool {
            double ms[5][ROUNDS];
            place(timed[c][0],timed[c][1]);
            for(int r=-3;r<ROUNDS;r++){
                unsigned seq[5]={0,1,2,3,4};
                for(unsigned j=4;j;j--){unsigned k=rnd()%(j+1),t=seq[j];seq[j]=seq[k];seq[k]=t;}
                for(unsigned j=0;j<5;j++){
                    double t=attend(order[seq[j]],timed[c][1],y);
                    if(r>=0) ms[seq[j]][r]=t;
                }
            }
            printf("%4u %4u |",timed[c][0],timed[c][1]);
            for(unsigned m=0;m<5;m++){qsort(ms[m],ROUNDS,sizeof(double),order2);printf(" %7.3f",ms[m][ROUNDS/2]);}
            puts("");
        }
        return failed!=0;
    }
}
