// Column-offset 12-bit packings vs BF16 on the matrices that NANO_PACK_AUTO
// leaves unpacked. tile: raw fallback per 128 weights; esc: per four weights.
// xR: R output rows per SIMD group, also applied to BF16 as a control. Each timed pass reads all of them (604 MB),
// so no path runs from cache. Usage: test SHARD1.gguf SHARD2.gguf
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
#include "nano_fast11.inc"
enum { MAXM=32, ROUNDS=11 };
typedef struct { int layer; const char *name; unsigned k,n,raw,escapes; Ref w,cfg,lo,hi,base,col,hiEsc,colEsc; } Matrix;
static Matrix m[MAXM];
static unsigned count;
static Ref x,want,got;
typedef struct { const char *name; int format; unsigned rows; } Path; // format 0 BF16, 1 tile, 2 escape
static const Path paths[]={{"bf",0,1},{"raw16x2",0,2},{"raw16x4",0,4},{"col12",3,1},{"tile12x2",1,2},{"tile12x4",1,4},
    {"esc12x1",2,1},{"esc12x2",2,2},{"esc12x4",2,4}};
enum { PATHS=sizeof paths/sizeof *paths };
static uint64_t seed=20261231;
static uint32_t rnd(void){ // splitmix64
    uint64_t z=seed+=0x9e3779b97f4a7c15ULL;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;
    return (z^(z>>31))>>32;
}
static void encodeMatrix(id<MTLComputeCommandEncoder> enc,const Matrix *a,unsigned path,unsigned rows,Ref y){
    const Path *p=paths+path;
    int esc=p->format==2;
    Ref args[8]={a->cfg,a->w,x,y,a->lo,esc?a->hiEsc:a->hi,esc?a->colEsc:a->col,a->base};
    if(p->format==3){args[6]=a->base;args[7]=a->col;} // col12_* keeps packed_pair's order
    [enc setComputePipelineState:pipelineFor([NSString stringWithFormat:@"%s_%s",p->name,rows==4?"verify":"mv"])];
    for(unsigned j=0;j<(path?8u:4u);j++) [enc setBuffer:args[j].b offset:args[j].off atIndex:j];
    [enc dispatchThreadgroups:MTLSizeMake(a->n/4/p->rows,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}
static double finish(id<MTLCommandBuffer> cmd,id<MTLComputeCommandEncoder> enc){
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String?:"GPU failure");
    return 1e6*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static double pass(unsigned path,unsigned rows,unsigned k){
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    for(unsigned j=0;j<count;j++) if(!k || m[j].k==k) encodeMatrix(enc,m+j,path,rows,got);
    return finish(cmd,enc);
}
static int order2(const void *a,const void *b){
    double p=*(const double *)a,q=*(const double *)b;
    return (p>q)-(p<q);
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    @autoreleasepool {
        require(argc==3 && !gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"expected two shards");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"bench/nano_fast11.metal")];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];
        for(layer=0;layer<40;layer++) for(unsigned t=0;t<2;t++){
            const char *name=t?"ffn_down_shexp":"ffn_down";
            const gguf_tensor_t *q=find(name);
            if(!q) continue;
            require(q->ggml_type==30 && count<MAXM,"BF16 down matrix");
            Matrix *a=m+count;
            a->layer=layer;a->name=name;a->k=q->dims[0];a->n=q->dims[1];
            a->w=weight(name,30,a->k,a->n,1);
            // The engine's rule: 256 or more of 1024 sampled tiles would miss.
            if(nano_pack_misses((const char *)a->w.b.contents+a->w.off,(size_t)a->k*a->n/128)<256) continue;
            size_t size=(size_t)a->k*a->n;
            a->cfg=buf(3);memcpy(a->cfg.b.contents,(unsigned[]){a->k,a->n,a->n},12);
            a->lo=buf(size/4);a->hi=buf(size/8);a->base=buf(size/512);a->col=buf(a->k/4);
            a->hiEsc=buf(size/8);a->colEsc=buf(a->k/4);
            count++;
        }
        require(count,"no skipped matrices");
        double t0=NSProcessInfo.processInfo.systemUptime;
        dispatch_apply(count,DISPATCH_APPLY_AUTO,^(size_t j){
            Matrix *a=m+j;
            a->raw=col12Pack((const uint16_t *)((const char *)a->w.b.contents+a->w.off),a->k,a->n,
                             a->lo.b.contents,a->hi.b.contents,a->base.b.contents,a->col.b.contents);
            a->escapes=esc12Pack((const uint16_t *)((const char *)a->w.b.contents+a->w.off),a->k,a->n,
                                 a->hiEsc.b.contents,a->colEsc.b.contents);
        });
        double packed=NSProcessInfo.processInfo.systemUptime-t0;
        id<MTLCommandBuffer> cmd;
        id<MTLComputeCommandEncoder> enc;
        x=buf(4*12288);want=buf(4*3072+1);got=buf(4*3072+1);
        for(unsigned j=0;j<4*12288;j++) ((float *)x.b.contents)[j]=((int32_t)rnd()*0x1p-31f)*(rnd()%8?1.f:30.f);
        double bytes[3]={};
        unsigned checks=0,failed=0;
        for(unsigned j=0;j<count;j++){
            Matrix *a=m+j;
            unsigned tiles=(size_t)a->k*a->n/128;
            double size=(double)a->k*a->n;
            bytes[0]+=2*size;bytes[1]+=193./128*size+256.*a->raw;bytes[2]+=1.5*size+8.*a->escapes;
            printf("%2d %-14s %5ux%u  tile: raw %5.2f%% bits %.2f  esc: groups %.3f%% bits %.3f\n",a->layer,a->name,a->k,a->n,
                   100.*a->raw/tiles,12.0625+16.*a->raw/tiles,400.*a->escapes/size,12+64.*a->escapes/size);
            for(unsigned rows=1;rows<=4;rows*=4) for(unsigned p=0;p<PATHS;p++){
                Ref y=p?got:want;
                memset(y.b.contents,0xa5,y.b.length);
                cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];
                encodeMatrix(enc,a,p,rows,y);finish(cmd,enc);
                if(!p) continue;
                checks++;
                if(memcmp(want.b.contents,got.b.contents,want.b.length)){
                    failed++;printf("DIFF %d %s %s rows %u\n",a->layer,a->name,paths[p].name,rows);
                }
            }
        }
        // Negative control: one wrong column offset must change the output.
        cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];encodeMatrix(enc,m,0,1,want);finish(cmd,enc);
        ((uint8_t *)m[0].col.b.contents)[777]++;
        cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];encodeMatrix(enc,m,4,1,got);finish(cmd,enc);
        ((uint8_t *)m[0].col.b.contents)[777]--;
        require(memcmp(want.b.contents,got.b.contents,3072*4),"negative control missed");
        printf("%u matrices, %u output checks, %u differ; every packed weight round-trips; negative control ok\n",count,checks,failed);
        printf("useful bytes per pass: BF16 %.1f MB, tile %.1f MB, esc %.1f MB (cache lines not counted); packing %.1f s\n",bytes[0]/1e6,bytes[1]/1e6,bytes[2]/1e6,packed);
        printf("GPU us per pass, median of %d, shuffled; ratio to bf\n%-24s",ROUNDS,"");
        for(unsigned p=0;p<PATHS;p++) printf(" %14s",paths[p].name);
        puts("");
        static const unsigned sets[]={0,4096,12288};
        for(unsigned c=0;c<3;c++) for(unsigned rows=1;rows<=4;rows*=4){
            double us[PATHS][ROUNDS];
            for(int r=-3;r<ROUNDS;r++) @autoreleasepool {
                unsigned seq[PATHS];
                for(unsigned j=0;j<PATHS;j++) seq[j]=j;
                for(unsigned j=PATHS-1;j;j--){unsigned v=rnd()%(j+1),q=seq[j];seq[j]=seq[v];seq[v]=q;}
                for(unsigned j=0;j<PATHS;j++){
                    unsigned p=seq[j];
                    double t=pass(p,rows,sets[c]);
                    if(r>=0) us[p][r]=t;
                }
            }
            for(unsigned p=0;p<PATHS;p++) qsort(us[p],ROUNDS,sizeof(double),order2);
            printf("%-20s x%u ",c==0?"all skipped":c==1?"4096 ffn_down_shexp":"12288 ffn_down",rows);
            for(unsigned p=0;p<PATHS;p++) printf(" %7.1f (%.2f)",us[p][ROUNDS/2],us[p][ROUNDS/2]/us[0][ROUNDS/2]);
            puts("");
        }
        return failed!=0;
    }
}
