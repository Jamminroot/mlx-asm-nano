// Lossless 12-bit attn_gate against the worker's ssm_gates and ssm_verify,
// one recurrent layer at a time on real weights. x is synthetic. Every pass
// walks several copies of the layer, more than the system cache holds, as
// a decode step would. Outputs must match byte for byte. Hold the GPU lock:
// clang -O3 -Wall -Wextra -framework Foundation -framework Metal src/gguf.c \
//     bench/nano_gate.m src/aarch64/nano_*.S -o /tmp/nano-gate
// /tmp/nano-gate SHARD1 SHARD2 [layer IDs]
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main

enum { copies=12, reps=15, kIn=3072, rows=1536, count=kIn*rows, tiles=count/128, packed=count/2*3+tiles };
static NSString *names[]={@"gate_plain",@"gate_select",@"gate_branch",@"gate_branch2",@"gate_half1",@"gate_half2"};
enum { kinds=sizeof names/sizeof *names };
static double total[2][kinds][2];
static unsigned layers,wrong;
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void compileGate(void){
    NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
        @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
    s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"bench/nano_gate.metal")];
    NSError *err=nil;
    MTLCompileOptions *opts=[MTLCompileOptions new];
    opts.languageVersion=MTLLanguageVersion4_0;
    lib=[gpu newLibraryWithSource:s options:opts error:&err];
    require(lib!=nil,err.description.UTF8String);
    pipelines=[NSMutableDictionary new];
}
static double timed(Graph *g){
    id<MTLCommandBuffer> cmd=encodeGraph(g,g->n,0,1,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String);
    return (cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
}
static uint32_t seed=1;
static uint32_t rnd(void){ seed=seed*1664525+1013904223;return seed>>8; }
static float gauss(void){
    float v=0;
    for(int j=0;j<6;j++) v+=(rnd()&0xffff)*0x1p-15f-1;
    return v*.7f;
}
// Restore every weight on the CPU from the packed form alone.
static unsigned unpack(const uint16_t *w,const uint8_t *q){
    const uint8_t *low=q,*base=q+count/2*3;
    const uint16_t *high=(const uint16_t *)(q+count);
    unsigned outliers=0;
    for(unsigned t=0;t<tiles;t++){
        if(base[t]==255){ outliers++;continue; }
        for(unsigned i=t*128;i<(t+1)*128;i++){
            unsigned e=base[t]+(high[i/4]>>(i%4*4)&15);
            require(w[i]==((low[i]&128u)<<8|e<<7|(low[i]&127u)),"packed weight differs");
        }
    }
    return outliers;
}
static Ref w[copies],q[copies],alpha,beta,x[copies],cfg[2];
static void gateGraph(Graph *g,NSString *name,unsigned width,Ref out){
    // Outputs of one copy: gate, alpha, beta for all rows.
    g->n=0;
    for(unsigned c=0;c<copies;c++){
        size_t at=c*width*1632ul*4;
        Ref y={out.b,at,0},a={out.b,at+width*1536ul*4,0},b={out.b,at+width*1560ul*4,0};
        if(name) push(g,[NSString stringWithFormat:@"%@_%u",name,width],1632*32,128,
                      (Ref[]){w[c],x[c],y,alpha,a,beta,b,q[c]},8);
        else push(g,width==1?@"ssm_gates":@"ssm_verify",1632*32,128,
                  (Ref[]){cfg[width==4],w[c],x[c],y,alpha,a,beta,b},8);
    }
}
static void pack(void){
    static Graph g;
    g.n=0;
    for(unsigned c=0;c<copies;c++) push(&g,@"gate_pack",count/4,128,(Ref[]){w[c],q[c]},2);
    timed(&g);
}
static void compare(unsigned width,const char *what,int time){
    Ref ref=buf(copies*width*1632),out=buf(copies*width*1632);
    static Graph base,alt;
    gateGraph(&base,nil,width,ref);
    // Let the GPU leave its idle clocks before measuring.
    if(time) for(double end=NSProcessInfo.processInfo.systemUptime+.15;NSProcessInfo.processInfo.systemUptime<end;)
        @autoreleasepool { timed(&base); }
    for(unsigned k=0;k<kinds;k++){
        gateGraph(&alt,names[k],width,out);
        memset(out.b.contents,255,out.b.length);
        double a[reps],b[reps];
        // The original pass in between flushes the packed copies.
        for(int j=time?-3:reps-1;j<reps;j++) @autoreleasepool {
            double s=timed(&base),u=timed(&alt);
            if(j>=0){ a[j]=s/copies;b[j]=u/copies; }
        }
        unsigned diff=0,n=copies*width*1632;
        for(unsigned i=0;i<n;i++) diff+=((uint32_t *)ref.b.contents)[i]!=((uint32_t *)out.b.contents)[i];
        wrong+=diff!=0;
        if(!time){ if(diff) printf("  %s rows %u %s differ %u/%u\n",what,width,names[k].UTF8String,diff,n);continue; }
        qsort(a,reps,sizeof(double),cmp);qsort(b,reps,sizeof(double),cmp);
        total[width==4][k][0]+=a[reps/2];total[width==4][k][1]+=b[reps/2];
        printf("  rows %u %-12s base %6.2f us  new %6.2f us  ratio %.3f  differ %u/%u\n",width,
               names[k].UTF8String,a[reps/2],b[reps/2],b[reps/2]/a[reps/2],diff,n);
    }
    [ref.b release];[out.b release];
}
static void copyWeights(const uint16_t *src){
    for(unsigned c=0;c<copies;c++) memcpy(w[c].b.contents,src,count*2ul);
}
static void replay(void){
    Ref gate=weight("attn_gate",30,kIn,rows,1);
    const uint16_t *src=(const uint16_t *)((char *)gate.b.contents+gate.off);
    alpha=weight("ssm_alpha",30,kIn,24,1);beta=weight("ssm_beta",30,kIn,72,1);
    copyWeights(src);pack();
    unsigned outliers=0;
    for(unsigned c=0;c<copies;c++) outliers=unpack(src,q[c].b.contents);
    // Bytes per step: narrow projections stay BF16, outliers cost 2 B more.
    double side=(24+72)*kIn*2.,old=count*2.+side,new=(tiles-outliers)*192.+outliers*256.+tiles+side;
    printf("layer %d: %u/%u outlier tiles, %.2f -> %.2f MB\n",layer,outliers,tiles,old*1e-6,new*1e-6);
    compare(1,"real",1);compare(4,"real",1);
    // Damage a tenth of the tiles so that every fallback path runs.
    static uint16_t bad[count];
    memcpy(bad,src,sizeof bad);
    for(unsigned t=0;t<tiles;t+=1+rnd()%19){
        unsigned kind=rnd()%5;
        for(unsigned i=t*128;i<(t+1)*128;i++) switch(kind){
            case 0: if(rnd()%8==0) bad[i]&=0x8000;break;          // signed zeros
            case 1: bad[i]=rnd()&0x807f;break;                   // subnormal tile
            case 2: if(rnd()%64==0) bad[i]=(bad[i]&0x807f)|(rnd()%60+90)<<7;break;
            case 3: bad[i]=(rnd()&0x807f)|(100+rnd()%16)<<7;break; // widest packable
            default: bad[i]=(rnd()&0x807f)|(100+rnd()%17)<<7;     // one too wide at times
        }
    }
    copyWeights(bad);pack();
    unsigned hit=unpack(bad,q[0].b.contents);
    require(hit>outliers,"damage without fallback");
    compare(1,"damaged",0);compare(4,"damaged",0);
    [gate.b release];[alpha.b release];[beta.b release];
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc>=3,"usage: nano-gate shard1 shard2 [layer IDs]");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];compileGate();
        require(!gguf_open(&file,argv[1]) && !gguf_open(&second,argv[2]),"GGUF");
        setvbuf(stdout,NULL,_IOLBF,0);
        require(copies*(count*2ul+packed)<400ul<<20,"memory budget");
        cfg[0]=buf(3);memcpy(cfg[0].b.contents,(unsigned[]){3072,1536,1536},12);
        cfg[1]=buf(9);memcpy(cfg[1].b.contents,(unsigned[]){3072,1536,1536,3072,24,24,3072,72,72},36);
        for(unsigned c=0;c<copies;c++){
            w[c]=buf(count/2);q[c]=buf((packed+3)/4);x[c]=buf(4*kIn);
            // Odd copies spread x over many binades.
            for(unsigned i=0;i<4*kIn;i++) ((float *)x[c].b.contents)[i]=gauss()*(c&1?exp2f((int)(rnd()%25)-12):1);
        }
        for(layer=0;layer<40;layer++) @autoreleasepool {
            int selected=argc==3;
            for(int j=3;j<argc;j++) selected|=layer==atoi(argv[j]);
            if(selected && lookup("attn_gate",NULL)){ replay();layers++; }
        }
        for(unsigned v=0;v<2;v++) for(unsigned k=0;k<kinds;k++)
            printf("sum of %u layers, rows %u %-12s %7.1f -> %7.1f us\n",layers,v?4:1,names[k].UTF8String,
                   total[v][k][0],total[v][k][1]);
        printf("inexact comparisons: %u\n",wrong);
    }
    return wrong!=0;
}
