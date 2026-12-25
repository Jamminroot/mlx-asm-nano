// Isolated, one real matrix at a time. Reuse nano_dense's worker helpers.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
static Graph setup,paths[3];
static double elapsed(Graph *g){
    id<MTLCommandBuffer> cmd=encodeGraph(g,g->n,0,1,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String);
    return 1e6*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static int compare(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void measure(const char *name){
    const gguf_tensor_t *tensor=find(name);
    require(tensor && tensor->ggml_type==30,"BF16 matrix");
    unsigned k=tensor->dims[0],n=tensor->dims[1],size=k*n;
    require(k%256==0 && size%512==0 && n%4==0,"matrix shape");
    Ref w=weight(name,30,k,n,1),x=buf(4*k),cfg=buf(3),a=buf(n*4),b=buf(n*4);
    Ref low=buf(size/4),high=buf(size/8),base=buf(size/512);
    Ref lo=buf(size/16),hi=buf(size/32),meta=buf(size/256),exc=buf(size/16),raw=buf(n*4);
    memcpy(cfg.b.contents,(unsigned[]){k,n,n},12);
    for(unsigned i=0;i<4*k;i++) ((float *)x.b.contents)[i]=checkValue();
    setup.n=0;
    push(&setup,@"pack_bf",size/4,128,(Ref[]){w,low,high,base},4);
    elapsed(&setup);
    unsigned fallback=0;
    for(unsigned t=0;t<size/128;t++) fallback+=((uint8_t *)base.b.contents)[t]==255;
    const uint16_t *src=(const uint16_t *)((const char *)w.b.contents+w.off);
    unsigned used=0;
    for(unsigned start=0;start<size;start+=k){
        unsigned hist[256]={},best=0,peak=0,total=0;
        for(unsigned j=0;j<k;j++) hist[(src[start+j]>>7)&255]++;
        for(unsigned e=0;e<256;e++){
            total+=hist[e];
            if(e>=7) total-=hist[e-7];
            if(e>=6 && total>peak){best=e-6;peak=total;}
        }
        for(unsigned tile=start;tile<start+k;tile+=256){
            require(used<1u<<24,"exception offset");
            ((uint32_t *)meta.b.contents)[tile/256]=(used<<8)|best;
            for(unsigned l=0;l<32;l++){
                unsigned word=0,index=tile/8+l;
                for(unsigned u=0;u<8;u++){
                    unsigned e=(src[tile+4*l+(u/4)*128+u%4]>>7)&255,code=e-best;
                    if(code>=7){
                        require(used<exc.b.length,"exception space");
                        ((uint8_t *)exc.b.contents)[used++]=e;
                        code=7;
                    }
                    word|=code<<(3*u);
                }
                ((uint16_t *)lo.b.contents)[index]=word;
                ((uint8_t *)hi.b.contents)[index]=word>>16;
            }
        }
    }
    for(unsigned rows=1;rows<=4;rows*=4){
        paths[0].n=paths[1].n=paths[2].n=0;
        push(paths,rows==1?@"packed_mv":@"packed_verify",n*32,128,(Ref[]){cfg,w,x,a,low,high,base},7);
        push(paths+1,rows==1?@"compact11_mv":@"compact11_verify",n*32,128,
             (Ref[]){cfg,low,lo,hi,meta,exc,x,b},8);
        push(paths+2,rows==1?@"bf_mv":@"bf_verify",n*32,128,(Ref[]){cfg,w,x,raw},4);
        double times[3][21];
        for(int j=-3;j<21;j++) @autoreleasepool {
            for(unsigned pass=0;pass<3;pass++){
                unsigned m=(j+3+pass)%3;
                double us=elapsed(paths+m);
                if(j>=0) times[m][j]=us;
            }
            require(!memcmp(a.b.contents,b.b.contents,4*n*rows),"LBF11 output mismatch");
            require(!memcmp(a.b.contents,raw.b.contents,4*n*rows),"BF16 output mismatch");
        }
        for(unsigned m=0;m<3;m++) qsort(times[m],21,sizeof(double),compare);
        printf("%d %s %ux%u rows %u exc %.3f%% bits %.3f fallback %.2f%% LBF12 %.2f LBF11 %.2f BF16 %.2f us exact\n",
               layer,name,k,n,rows,100.*used/size,11.125+8.*used/size,12800.*fallback/size,
               times[0][10],times[1][10],times[2][10]);
    }
    Ref refs[]={w,x,cfg,a,b,low,high,base,lo,hi,meta,exc,raw};
    for(unsigned i=0;i<sizeof refs/sizeof *refs;i++) [refs[i].b release];
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==3 && !gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"expected shards");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];
        NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
                     @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
        s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"bench/nano_lbf11.metal")];
        NSError *error=nil;
        MTLCompileOptions *opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;
        lib=[gpu newLibraryWithSource:s options:opts error:&error];
        require(lib!=nil,error.description.UTF8String);pipelines=[NSMutableDictionary new];
        for(layer=0;layer<40;layer++) @autoreleasepool {
            if(find("ffn_down")) measure("ffn_down");
            if(layer==3 || layer==15 || layer==33) measure("ffn_down_shexp");
            if(layer==1){measure("attn_k");measure("ffn_up");}
            if(layer==3){measure("ffn_up_shexp");measure("attn_q");}
        }
    }
}
