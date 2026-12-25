#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "nano_fast11.inc"
#pragma clang diagnostic pop
static double run(Graph *g);
enum { TRIALS=20, MODES=4 };
static Graph setup,graphs[2][MODES];
static unsigned count;
static int rowTest;
static double packUS;
static void escapeCheck(Ref w,Ref cfg,Ref low,Ref x,unsigned k,unsigned n){
    Ref high=buf(k*n/8),col=buf(k/4);
    push(&setup,@"esc12_columns",k/16*256,256,(Ref[]){cfg,w,col},3);
    push(&setup,@"esc12_pack",k*n/4,128,(Ref[]){cfg,w,low,high,col},5);
    packUS+=run(&setup);
    uint16_t *ref=malloc(k*n/2);
    uint8_t *start=malloc(k);
    const uint16_t *src=(const uint16_t *)((char *)w.b.contents+w.off);
    require(ref && start,"reference allocation");
    esc12Pack(src,k,n,ref,start);
    require(!memcmp(start,col.b.contents,k) && !memcmp(ref,high.b.contents,k*n/2),"escape metadata mismatch");
    for(unsigned j=0;j<k*n;j++){
        uint8_t v=((uint8_t *)low.b.contents)[j];
        unsigned delta=(ref[j/4]>>(4*(j%4)))&15;
        unsigned bits=(v&127)|((v&128)<<8)|((start[j%k]+delta)<<7);
        require(delta==15 || bits==src[j],"escape weight mismatch");
    }
    free(ref);free(start);
    for(unsigned a=0;a<2;a++) for(unsigned m=0;m<2;m++)
        push(&graphs[a][m],m?(a?@"esc12_verify":@"esc12_mv"):(a?@"bf_verify":@"bf_mv"),
             n*(m?16:32),128,(Ref[]){cfg,w,x,buf(n*(a?4:1)),low,high,col},m?7:4);
    count++;
}
static double run(Graph *g){
    id<MTLCommandBuffer> cmd=encodeGraph(g,g->n,0,1,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String);
    return 1e6*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void add(const char *name){
    const gguf_tensor_t *t=find(name);
    if(!t) return;
    unsigned k=t->dims[0],n=t->dims[1],size=k*n;
    Ref w=weight(name,30,k,n,1);
    const char *ptr=(const char *)w.b.contents+w.off;
    if(n<768 || (nano_pack_misses(ptr,size/128)<256)!=rowTest){[w.b release];return;}
    require(!(k%128) && !(n%32) && !(size%16384),"col12 shape");
    Ref cfg=buf(3),x=buf(k*4),low=buf(size/4);
    memcpy(cfg.b.contents,(unsigned[]){k,n,n},12);
    for(unsigned i=0;i<4*k;i++) ((float *)x.b.contents)[i]=checkValue();
    setup.n=0;
    if(getenv("ESC12")){escapeCheck(w,cfg,low,x,k,n);return;}
    Ref high=buf(size/8);
    if(rowTest){
        Ref base=buf(size/512);
        push(&setup,@"pack_bf",size/4,128,(Ref[]){w,low,high,base},4);
        run(&setup);
        NSString *kernels[][MODES]={{@"bf_mv",@"packed_mv",@"row12_mv2",@"row12_mv4"},
                                   {@"bf_verify",@"packed_verify",@"row12_verify2",@"row12_verify4"}};
        for(unsigned a=0;a<2;a++) for(unsigned m=0;m<MODES;m++)
            push(&graphs[a][m],kernels[a][m],n*(m<2?32:m==2?16:8),128,
                 (Ref[]){cfg,w,x,buf(n*(a?4:1)),low,high,base},m?7:4);
        count++;
        return;
    }
    Ref peak=buf(size/128),fix=buf(size/256);
    push(&setup,@"col12_pack",size/128,128,(Ref[]){cfg,w,low,high,peak,fix},6);
    run(&setup);
    unsigned bad=0,multi=0;
    for(unsigned i=0;i<size/128;i++){
        unsigned code=((uint16_t *)fix.b.contents)[i];
        bad+=code!=0;multi+=code==255;
    }
    printf("layer %d k %u raw fallback %.3f%% fixed %.3f%%\n",layer,k,12800.*bad/size,12800.*multi/size);
    if(getenv("COL12_MAX") && 12800.*bad/size>atof(getenv("COL12_MAX"))) return;
    NSString *kernels[][MODES]={{@"bf_mv",@"col12_mv",@"col12_fix_mv",@"col12_pair_mv"},
                               {@"bf_verify",@"col12_verify",@"col12_fix_verify",@"col12_pair_verify"}};
    for(unsigned a=0;a<2;a++) for(unsigned m=0;m<MODES;m++)
        push(&graphs[a][m],kernels[a][m],n*(m==3?16:32),128,
             (Ref[]){cfg,w,x,buf(n*(a?4:1)),low,high,peak,fix},m?8:4);
    count++;
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==3 && !gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"expected shards");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
            @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"bench/nano_col12.metal")];
        s=[s stringByAppendingFormat:@"\n%@",source(@"src/metal/nano_escape.metal")];
        NSError *err=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&err];
        require(lib!=nil,err.description.UTF8String);pipelines=[NSMutableDictionary new];
        rowTest=getenv("ROW12")!=NULL;
        unsigned modes=getenv("ESC12")?2:MODES;
        require(!rowTest || modes==MODES,"choose ROW12 or ESC12");
        const char *names[]={"ffn_down","ffn_down_shexp","attn_q","attn_k","attn_v","attn_output",
                             "ffn_up","ffn_up_shexp","ffn_latent_down","ffn_latent_up"};
        for(layer=0;layer<40;layer++) @autoreleasepool {
            for(unsigned i=0;i<(rowTest?10:2);i++) add(names[i]);
        }
        require(count && (rowTest?count==244:getenv("COL12_MAX") || count==20),"unexpected matrix count");
        printf("measuring %u matrices\n",count);
        if(modes==2) printf("GPU pack %.3f ms, all column windows and weights exact\n",packUS/1000);
        for(unsigned a=0;a<2;a++){
            double times[MODES][TRIALS];
            for(unsigned r=0;r<TRIALS+3;r++) @autoreleasepool {
                for(unsigned j=0;j<modes;j++){
                    unsigned m=(j+r)%modes;
                    double us=run(&graphs[a][m]);
                    if(r>=3) times[m][r-3]=us;
                }
                for(unsigned j=0;j<count;j++){
                    Buffer ref=graphs[a][0].steps[j].args[3].b;
                    for(unsigned m=1;m<modes;m++)
                        require(!memcmp(ref.contents,graphs[a][m].steps[j].args[3].b.contents,ref.length),"col12 mismatch");
                }
            }
            printf("rows %u %s us",a?4:1,modes==2?"BF16/escape":rowTest?"BF16/LBF12/row2/row4":"BF16/col12/fixed/pair");
            for(unsigned m=0;m<modes;m++){
                qsort(times[m],TRIALS,sizeof(double),cmp);
                printf(" %.2f",times[m][TRIALS/2]);
            }
            puts(" exact");
        }
    }
}
