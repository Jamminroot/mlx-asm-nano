// Differential test on synthetic weights: no GGUF is opened.
// clang -O3 -Wall -Wextra -DNANO_MTP_BENCH -framework Foundation -framework Metal \
//   bench/nano_mtp_sync.m $(make -s nano-asm-sources) -o /tmp/nano-mtp-sync
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
#include "nano_mtp_sync.inc"

enum { TOKENS=64, KV_WORDS=2048*256 };
static uint64_t seed=20261224;
static uint32_t rnd(void){ // splitmix64
    uint64_t z=seed+=0x9e3779b97f4a7c15ULL;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;
    return (z^(z>>31))>>32;
}
static float value(float scale){
    float s=0;
    for(int j=0;j<4;j++) s+=rnd()*0x1p-32f-.5f;
    return s*1.732f*scale;
}
static Ref bfWeights(size_t n,float scale){
    Ref r=buf(n/2);
    uint16_t *w=r.b.contents;
    for(size_t j=0;j<n;j++){
        union { float f; uint32_t u; } v={value(scale)};
        w[j]=v.u>>16;
    }
    return r;
}
static Ref floats(size_t n,float mean,float scale){
    Ref r=buf(n);
    float *w=r.b.contents;
    for(size_t j=0;j<n;j++) w[j]=mean+value(scale);
    return r;
}
static double finish(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> enc){
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU failure");
    return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static double scalar(unsigned start,unsigned count){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    for(unsigned t=start;t<start+count;t++){
        mtpBody.steps[0].args[1]=mtpSyncAt(mtpInput,(size_t)t*3072*4);
        mtpBody.steps[0].args[5].off=mtpBody.steps[6].args[3].off=t*8;
        encodeSteps(enc,&mtpBody,7,0,1,0);
    }
    return finish(cmd,enc);
}
static double batched(unsigned start,unsigned count){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    mtpSyncEncode(enc,start,count);
    return finish(cmd,enc);
}
static void poison(void){
    uint32_t *p=mtpBody.steps[6].args[2].b.contents;
    for(unsigned j=0;j<KV_WORDS;j++) p[j]=0x7e007e00u^j; // recognizable, position dependent
}
static int order2(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static int halfKey(uint16_t h){return h&0x8000?-(int)(h&0x7fff):h;}
int main(void){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@\n%@",BATCH,s,
           source(@"bench/nano_mtp.metal"),source(@"bench/nano_mtp_sync.metal")];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];

        mtpInput=floats(2048*3072,0,3);mtpParams=buf(2*2052);
        for(unsigned t=0;t<2048;t++)
            memcpy((unsigned *)mtpParams.b.contents+2*t,(unsigned[]){rnd()%TOKENS,t},8);
        Ref a=buf(6144),base=buf(3072),x=buf(3072),q=buf(4096),k=buf(256),v=buf(256),kv=buf(KV_WORDS);
        push(&mtpBody,@"mtp_input",256,256,(Ref[]){bfWeights(TOKENS*3072,.02f),mtpInput,
             floats(3072,1,.3f),floats(3072,1,.3f),a,mtpParams},6);
        mtpMV(&mtpBody,bfWeights(6144*3072,.02f),a,base,6144,3072);
        push(&mtpBody,@"mtp_norm",256,256,(Ref[]){base,floats(3072,1,.3f),x},3);
        mtpMV(&mtpBody,bfWeights(3072*4096,.02f),x,q,3072,4096);
        mtpMV(&mtpBody,bfWeights(3072*256,.02f),x,k,3072,256);
        mtpMV(&mtpBody,bfWeights(3072*256,.02f),x,v,3072,256);
        push(&mtpBody,@"cache_kv",256,256,(Ref[]){k,v,kv,mtpParams},4);
        mtpSyncBuild();

        static uint16_t want[KV_WORDS*2];
        unsigned cases=0,failed=0;
        for(unsigned count=1;count<=300;count+=count<34?1:count<120?31:count<130?1:85) @autoreleasepool {
            unsigned starts[]={0,1+rnd()%(2047-count),2048-count};
            for(unsigned c=0;c<3;c++){
                poison();scalar(starts[c],count);
                memcpy(want,kv.b.contents,sizeof want);
                for(unsigned j=starts[c]*512;j<(starts[c]+count)*512;j++)
                    require((want[j]&0x7c00)!=0x7c00,"reference is not finite");
                poison();batched(starts[c],count);
                const uint16_t *got=kv.b.contents;
                unsigned diff=0,outside=0,ulp=0;
                for(unsigned j=0;j<KV_WORDS*2;j++) if(got[j]!=want[j]){
                    diff++;
                    if(j/512<starts[c] || j/512>=starts[c]+count) outside++;
                    else ulp=MAX(ulp,(unsigned)abs(halfKey(got[j])-halfKey(want[j])));
                }
                cases++;
                if(diff){
                    failed++;
                    printf("DIFF start %u count %u: %u/%u halves, outside %u, max ulp %u\n",
                           starts[c],count,diff,count*512,outside,ulp);
                }
            }
        }
        printf("differential: %u cases, %u with any differing bit\n",cases,failed);
        // Negative control: a wrong token must be visible in the comparison.
        poison();scalar(7,3);memcpy(want,kv.b.contents,sizeof want);
        unsigned *token=(unsigned *)mtpParams.b.contents+2*8;
        *token^=1;poison();batched(7,3);*token^=1;
        require(memcmp(want,kv.b.contents,sizeof want),"negative control missed");
        const uint16_t *got=kv.b.contents;
        require(!memcmp(want+7*512,got+7*512,1024) && memcmp(want+8*512,got+8*512,1024) &&
                !memcmp(want+9*512,got+9*512,1024),"negative control hit the wrong row");
        puts("negative control: only the altered row differs");

        enum { ROUNDS=21 };
        static const unsigned counts[]={1,2,3,4,5,6,7,8,9,12,16,24,32,64,100,128,1024};
        puts("GPU ms, median of 21, random order: rows, scalar steps 0..6, batched");
        for(unsigned c=0;c<sizeof counts/sizeof *counts;c++) @autoreleasepool {
            double ms[2][ROUNDS];
            unsigned n=counts[c];
            for(int r=-3;r<ROUNDS;r++){
                unsigned start=rnd()%(2049-n),first=rnd()&1;
                for(unsigned i=0;i<2;i++){
                    unsigned m=i^first;
                    double t=m?batched(start,n):scalar(start,n);
                    if(r>=0) ms[m][r]=t;
                }
            }
            for(unsigned m=0;m<2;m++) qsort(ms[m],ROUNDS,sizeof(double),order2);
            printf("%4u %8.3f %8.3f   x%.2f\n",n,ms[0][ROUNDS/2],ms[1][ROUNDS/2],ms[0][ROUNDS/2]/ms[1][ROUNDS/2]);
        }
        return failed!=0;
    }
}
