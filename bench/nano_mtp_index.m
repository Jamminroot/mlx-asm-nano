// Differential test of batched MTP index keys against bf_mv + index_key.
// Usage: test [Preview.gguf]; the path adds a pass with real blk.40 weights.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
#include "nano_mtp_sync.inc"
#include "nano_mtp_index.inc"

enum { SLOTS=160, KEY_WORDS=CTX*64, PAD=4 };
static uint64_t seed=20261225;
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
static Ref floats(size_t n,float mean,float scale){
    Ref r=buf(n);
    for(size_t j=0;j<n;j++) ((float *)r.b.contents)[j]=mean+value(scale);
    return r;
}
static double finish(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> enc){
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU failure");
    return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static Graph scalarKey;
static Ref x,pos,keys;
static double scalar(unsigned first,unsigned rows){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    for(unsigned t=first;t<first+rows;t++){
        scalarKey.steps[0].args[2].off=(size_t)t*3072*4;
        scalarKey.steps[1].args[4].off=t*8;
        encodeSteps(enc,&scalarKey,2,0,1,0);
    }
    return finish(cmd,enc);
}
static double batched(unsigned first,unsigned rows){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    mtpIndexEncode(enc,mtpSyncAt(x,(size_t)first*3072*4),mtpSyncAt(pos,first*8),rows);
    return finish(cmd,enc);
}
static void poison(void){
    uint32_t *p=keys.b.contents;
    for(unsigned j=0;j<KEY_WORDS+PAD;j++) p[j]=0x7e007e00u^j;
}
static int order2(const void *a,const void *b){
    double p=*(const double *)a,q=*(const double *)b;
    return (p>q)-(p<q);
}
static unsigned check(const char *name,Ref w,Ref norm,Ref bias){
    static uint32_t want[KEY_WORDS+PAD];
    unsigned cases=0,failed=0,*p=pos.b.contents;
    Ref y=buf(128);
    scalarKey.n=0;
    mtpMV(&scalarKey,w,x,y,3072,128);
    push(&scalarKey,@"index_key",128,128,(Ref[]){y,norm,bias,keys,pos},5);
    mtpIndexBuild(w,norm,bias,keys);
    for(unsigned rows=1;rows<=128;rows++) for(unsigned mode=0;mode<3;mode++) @autoreleasepool {
        // Start, across the 2048 boundary with gaps, and the end of CTX.
        unsigned first=rnd()%(SLOTS-rows+1),base=mode==0?0:mode==1?2048-rows:CTX-rows;
        for(unsigned t=0;t<SLOTS;t++){p[2*t]=rnd();p[2*t+1]=CTX+rnd()%1000;}
        for(unsigned t=0;t<rows;t++) p[2*(first+t)+1]=base+t*(mode==1?3:1);
        poison();scalar(first,rows);memcpy(want,keys.b.contents,sizeof want);
        const uint16_t *h=(uint16_t *)want+keys.off/2;
        for(unsigned t=0;t<rows;t++) for(unsigned j=0;j<128;j++)
            require((h[p[2*(first+t)+1]*128+j]&0x7c00)!=0x7c00,"reference is not finite");
        poison();batched(first,rows);
        cases++;
        if(memcmp(want,keys.b.contents,sizeof want)){
            failed++;printf("DIFF %s rows %u mode %u\n",name,rows,mode);
        }
    }
    printf("%s: %u cases, %u with any differing bit in %u bytes\n",name,cases,failed,(unsigned)sizeof want);
    // One changed input value must change exactly one key record.
    for(unsigned t=0;t<SLOTS;t++) p[2*t+1]=t;
    poison();batched(0,11);memcpy(want,keys.b.contents,sizeof want);
    float *v=(float *)x.b.contents+9*3072+77,old=*v;
    *v+=3;poison();batched(0,11);*v=old;
    unsigned changed=0;
    for(unsigned t=0;t<CTX;t++) if(memcmp((char *)want+keys.off+t*256,(char *)keys.b.contents+keys.off+t*256,256)){
        changed++;require(t==9,"negative control hit the wrong row");
    }
    require(changed==1,"negative control missed");
    return failed;
}
int main(int argc,char **argv){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"bench/nano_mtp_sync.metal")];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];
        x=floats(SLOTS*3072,0,1);pos=buf(2*SLOTS);
        keys=buf(KEY_WORDS+PAD);keys.off=PAD*4; // nonzero base offset
        Ref w=buf(3072*128/2);
        for(unsigned j=0;j<3072*128;j++){
            union { float f; uint32_t u; } v={value(.02f)};
            ((uint16_t *)w.b.contents)[j]=v.u>>16;
        }
        unsigned failed=check("synthetic",w,floats(128,1,.3f),floats(128,0,.2f));
        if(argc==2){
            require(!gguf_open(&file,argv[1]),"cannot open GGUF");layer=40;
            failed+=check("blk.40",weight("indexer.attn_k",30,3072,128,1),W("indexer.k_norm",128),W("indexer.k_norm.bias",128));
        }
        puts("negative control: only the altered row differs");
        enum { ROUNDS=21 };
        static const unsigned counts[]={1,2,3,4,8,9,32,128};
        puts("GPU ms, median of 21, random order: rows, scalar, batched");
        for(unsigned c=0;c<sizeof counts/sizeof *counts;c++) @autoreleasepool {
            double ms[2][ROUNDS];
            unsigned n=counts[c];
            for(int r=-3;r<ROUNDS;r++){
                unsigned first=rnd()%(SLOTS-n+1),flip=rnd()&1;
                for(unsigned i=0;i<2;i++){
                    unsigned m=i^flip;
                    double t=m?batched(first,n):scalar(first,n);
                    if(r>=0) ms[m][r]=t;
                }
            }
            for(unsigned m=0;m<2;m++) qsort(ms[m],ROUNDS,sizeof(double),order2);
            printf("%4u %8.4f %8.4f\n",n,ms[0][ROUNDS/2],ms[1][ROUNDS/2]);
        }
        return failed!=0;
    }
}
