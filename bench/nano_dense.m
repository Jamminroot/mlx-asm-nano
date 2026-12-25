// One real matrix at a time. Use a set larger than cache per timed pass.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main

static Graph test[7],setup;
static double runDense(Graph *g){
    id<MTLCommandBuffer> cmd=encodeGraph(g,g->n,0,1,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String);
    return 1e6*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static int cmpTime(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void denseCase(const char *name,unsigned width){
    const gguf_tensor_t *t=find(name);
    require(t && t->ggml_type==30,"expected BF16");
    unsigned k=t->dims[0],n=t->dims[1],count=k*n;
    require(k%512==0 && n%4==0,"unsupported test width");
    Ref w=weight(name,30,k,n,1),x=buf(k*width),cfg=buf(3),base=buf(count/512);
    Ref low[3],high[3],out[7];
    memcpy(cfg.b.contents,(unsigned[]){k,n,n},12);
    for(unsigned j=0;j<k*width;j++) ((float *)x.b.contents)[j]=checkValue();
    setup.n=0;
    for(unsigned j=0;j<3;j++){
        low[j]=buf(count/4);high[j]=buf(count/8);
        if(!j) push(&setup,@"pack_bf",count/4,128,(Ref[]){w,low[j],high[j],base},4);
        else push(&setup,j==1?@"zip2":@"zip4",count/4,128,(Ref[]){low[0],high[0],low[j],high[j]},4);
    }
    runDense(&setup);
    enum { rounds=21 };
    double times[7][rounds];
    for(unsigned m=0;m<7;m++){
        unsigned layout=m==3?1:m==5?2:0;
        NSString *kernel=m?[NSString stringWithFormat:@"test%u_%u",m,width]:width==1?@"packed_mv":@"packed_verify";
        out[m]=buf(width*n);test[m].n=0;
        push(test+m,kernel,n*32,128,(Ref[]){cfg,w,x,out[m],low[layout],high[layout],base},7);
    }
    for(int r=-3;r<rounds;r++) for(int i=0;i<7;i++) @autoreleasepool {
        int m=(i+3*(r+3))%7;
        double us=runDense(test+m);
        if(r>=0) times[m][r]=us;
    }
    printf("layer %d %s %u x %u rows %u us",layer,name,k,n,width);
    for(unsigned m=0;m<7;m++){
        qsort(times[m],rounds,sizeof(double),cmpTime);
        printf(" %.2f%s",times[m][rounds/2],memcmp(out[0].b.contents,out[m].b.contents,4*n*width)?"!":"");
    }
    puts("");
    for(int j=0;j<7;j++) [out[j].b release];
    for(int j=0;j<3;j++){[low[j].b release];[high[j].b release];}
    [w.b release];[x.b release];[cfg.b release];[base.b release];
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==3 && !gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"expected shards");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"bench/nano_dense.metal")];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];
        for(unsigned width=1;width<=4;width*=4){
            layer=39;
            denseCase("attn_k",width);denseCase("ffn_up",width);denseCase("ffn_down",width);
            denseCase("attn_q",width);denseCase("attn_output",width);
        }
    }
}
