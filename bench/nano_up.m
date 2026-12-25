// Exact MXFP4 up projection on real weights and captured routes, one layer
// at a time. The trace has no latent inputs, so x is synthetic; every
// variant must reproduce grouped_up bit for bit. Hold the GPU lock:
// clang -O3 -Wall -Wextra -framework Foundation -framework Metal src/gguf.c \
//     bench/nano_up.m src/aarch64/nano_*.S -o /tmp/nano-up
// /tmp/nano-up TRACE SHARD1 SHARD2 [layer IDs]
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main

enum { frames=12, kUp=768, nUp=4096, blocks=kUp/32*nUp, bytes=blocks*17, reps=15 };
typedef struct { unsigned layer,ids[80]; float up[40*nUp]; } Frame;
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void compileUp(void){
    NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
        @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
    s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@",BATCH,s,source(@"bench/nano_up.metal")];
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
static float gauss(void){
    float v=0;
    for(int j=0;j<6;j++){ seed=seed*1664525+1013904223;v+=(int32_t)seed*0x1p-31f; }
    return v*.7f;
}
// raw: reads the GGUF blocks; otherwise the aligned codes and scales.
typedef struct { NSString *name;unsigned threads,raw; } Variant;
static const Variant variants[]={
    {@"up_floor",128*32,0},
    {@"up_aligned",4096*8,0},
    {@"up_half",4096*8,0},
    {@"up_share",4096*8,0},
    {@"up_bytes",4096*8,1},
    {@"up_words",4096*8,1},
    {@"paired_up",4096*8,1}, // the four-row engine kernel, order from pair_routes
};
enum { kinds=sizeof variants/sizeof *variants };
static double total[2][kinds][2];
static unsigned layers;
static void replay(Frame *data,unsigned width){
    gguf_file_t *owner;
    const gguf_tensor_t *t=lookup("ffn_up_exps",&owner);
    require(t && t->ggml_type==39 && t->dims[0]==kUp && t->dims[1]==nUp && t->dims[2]==512,"up weights");
    const uint8_t *src=gguf_tensor_data(owner,t);
    require(src && owner->data_offset+t->offset+(size_t)512*bytes<=owner->mmap_size,"truncated weights");
    unsigned count=0,remap[512]={},used[512],nr=width*10,shared=0;
    Ref ids[frames],x[frames],ord[frames],same[frames];
    for(unsigned f=0;f<frames;f++){
        Frame *r=&data[f*28];
        require(r->layer==(unsigned)layer,"trace order");
        ids[f]=buf(width*20);x[f]=buf(width*kUp);ord[f]=buf(120);same[f]=buf(nr);
        memset(same[f].b.contents,255,nr*4);
        uint8_t (*slot)[4]=same[f].b.contents;
        unsigned slots=0,where[512];
        for(unsigned i=0;i<width*kUp;i++) ((float *)x[f].b.contents)[i]=gauss();
        unsigned *p=ids[f].b.contents,*o=ord[f].b.contents;
        for(unsigned j=0;j<nr;j++){
            unsigned at=j/10*20+j%10,id=r->ids[at],rank=0,first=1;
            require(id<512,"expert index");
            if(!remap[id]){ used[count]=id;remap[id]=++count; }
            p[at]=remap[id]-1;
            for(unsigned i=0;i<nr;i++){
                unsigned v=r->ids[i/10*20+i%10];
                rank+=v<id || (v==id && i<j);
                first&=!(v==id && i<j);
            }
            unsigned before=0,next=40;
            for(unsigned i=0;i<nr;i++) if(r->ids[i/10*20+i%10]==id){
                before+=i<j;
                if(i>j && next==40) next=i;
            }
            o[rank]=j;o[80+rank]=(before&1)?41:next;shared+=!first;
            if(first){ where[id]=slots;slot[slots++][0]=j; }
            else for(unsigned i=1;i<4;i++) if(slot[where[id]][i]==255){ slot[where[id]][i]=j;break; }
        }
    }
    require((size_t)count*bytes*2<(size_t)17<<27,"memory budget"); // 2.1 GiB
    Ref w=buf(count*(size_t)bytes/4),q=buf(count*(size_t)blocks*4),ex=buf(count*(size_t)blocks/4);
    for(unsigned j=0;j<count;j++)
        memcpy((uint8_t *)w.b.contents+(size_t)j*bytes,src+(size_t)used[j]*bytes,bytes);
    Ref ref=buf(frames*nr*nUp),out=buf(frames*nr*nUp);
    printf("layer %d rows %u: %u experts, %.1f MB per step, %.1f%% repeated routes\n",
           layer,width,count,nr*(double)bytes*1e-6,100.*shared/(frames*nr));
    static Graph base,alt;
    base.n=0;
    for(unsigned f=0;f<frames;f++)
        push(&base,@"grouped_up",nr*nUp*8,128,(Ref[]){w,x[f],{ref.b,f*nr*nUp*4ul,0},ids[f],ord[f]},5);
    for(size_t i=0;i<(size_t)count*blocks;i++){
        const uint8_t *from=(uint8_t *)w.b.contents+17*i;
        size_t row=i/24,b=i%24;
        memcpy((uint8_t *)q.b.contents+16*i,from+1,16);
        ((uint8_t *)ex.b.contents)[row/4*96+b*4+row%4]=*from;
    }
    for(unsigned k=0;k<kinds;k++){
        Variant v=variants[k];
        int floor=k==0;
        if(k==6 && width!=4) continue;
        alt.n=0;
        for(unsigned f=0;f<frames;f++){
            Ref y={out.b,f*nr*nUp*4ul,0};
            if(floor) push(&alt,v.name,nr*v.threads,128,(Ref[]){q,ex,y,ids[f],ord[f]},5);
            else if(v.raw) push(&alt,v.name,nr*v.threads,128,(Ref[]){w,x[f],y,ids[f],ord[f]},5);
            else push(&alt,v.name,nr*v.threads,128,(Ref[]){q,ex,x[f],y,ids[f],k==3?same[f]:ord[f]},6);
        }
        // Let the GPU leave its idle clocks before measuring.
        for(double end=NSProcessInfo.processInfo.systemUptime+.15;NSProcessInfo.processInfo.systemUptime<end;)
            @autoreleasepool { timed(&base); }
        double a[reps],b[reps];
        for(int j=-3;j<reps;j++) @autoreleasepool {
            double s,u;
            if(j&1){ s=timed(&base);u=timed(&alt); }
            else{ u=timed(&alt);s=timed(&base); }
            if(j>=0){ a[j]=s/frames;b[j]=u/frames; }
        }
        qsort(a,reps,sizeof(double),cmp);qsort(b,reps,sizeof(double),cmp);
        double mid=b[reps/2],gb=nr*(double)bytes*1e-3;
        total[width==4][k][0]+=a[reps/2];total[width==4][k][1]+=mid;
        printf("  %-12s base %7.2f us (%3.0f GB/s)  new %7.2f us (%3.0f GB/s)  ratio %.3f",
               v.name.UTF8String,a[reps/2],gb/a[reps/2],mid,gb/mid,mid/a[reps/2]);
        if(floor){ puts("  reads only");continue; }
        unsigned diff=0,zero=0;double err=0,norm=0;
        for(size_t i=0;i<(size_t)frames*nr*nUp;i++){
            float s=((float *)ref.b.contents)[i],u=((float *)out.b.contents)[i];
            diff+=memcmp(&s,&u,4)!=0;zero+=s==0;err+=(s-u)*(s-u);norm+=s*s;
        }
        printf("  differ %u/%u (zero %.0f%%) rel %.2g\n",diff,frames*nr*nUp,100.*zero/(frames*nr*nUp),sqrt(err/norm));
    }
    [w.b release];[q.b release];[ex.b release];[ref.b release];[out.b release];
    for(unsigned f=0;f<frames;f++){ [ids[f].b release];[x[f].b release];[ord[f].b release];[same[f].b release]; }
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc>=4,"usage: nano-up trace shard1 shard2 [layer IDs]");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];compileUp();
        require(!gguf_open(&file,argv[2]) && !gguf_open(&second,argv[3]),"GGUF");
        NSData *trace=[NSData dataWithContentsOfFile:@(argv[1]) options:NSDataReadingMappedAlways error:NULL];
        require(trace.length==sizeof(Frame)*frames*28,"expected 12 cycles");
        Frame *f=(Frame *)trace.bytes;
        setvbuf(stdout,NULL,_IOLBF,0);
        for(int i=0;i<28;i++) @autoreleasepool {
            layer=f[i].layer;
            int selected=argc==4;
            for(int j=4;j<argc;j++) selected|=layer==atoi(argv[j]);
            if(selected){ replay(f+i,1);replay(f+i,4);layers++; }
        }
        for(unsigned w=0;w<2;w++) for(unsigned k=0;k<kinds;k++) if(total[w][k][0]>0)
            printf("sum of %u layers, rows %u %-11s %8.1f -> %8.1f us\n",layers,w?4:1,
                   variants[k].name.UTF8String,total[w][k][0],total[w][k][1]);
    }
    return 0;
}
