// Sparse MXFP4 down projection on real weights, captured routes and captured
// activations, one layer at a time. Times are against the worker's sp_masks,
// sp_scalar, sp_join; values must equal grouped_down bit for bit. Hold the
// GPU lock:
// clang -O3 -Wall -Wextra -framework Foundation -framework Metal src/gguf.c \
//     bench/nano_down.m src/aarch64/nano_*.S -o /tmp/nano-down
// /tmp/nano-down TRACE SHARD1 SHARD2 [layer IDs]
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main

enum { frames=12, kDown=4096, nDown=768, blocks=kDown/32*nDown, bytes=blocks*17, reps=15 };
typedef struct { unsigned layer,ids[80]; float up[40*kDown]; } Frame;
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void compileDown(void){
    NSString *s=[source(@"src/metal/nano.metal") stringByReplacingOccurrencesOfString:
        @"#include \"nano_mxfp4.metal\"" withString:source(@"src/metal/nano_mxfp4.metal")];
    s=[NSString stringWithFormat:@"#define MAX_BATCH %d\n%@\n%@\n%@",BATCH,s,
       source(@"src/metal/nano_sparse.metal"),source(@"bench/nano_down.metal")];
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
// split: how many times fewer threads than sp_scalar. NULL name: only the
// masks and join of the worker, to show what the other stages cost.
typedef struct { NSString *name;unsigned split; } Variant;
static const Variant variants[]={{nil,1},{@"sd_pairs1",1},{@"sd_lean1",1},{@"sd_lean2",2},{@"sd_lean3",3}};
enum { kinds=sizeof variants/sizeof *variants };
static double total[2][kinds][2];
static unsigned layers,wrong;
static void chain(Graph *g,Variant v,unsigned nr,Ref q,Ref ex,Ref *x,Ref *ids,Ref *ord,Ref masks,Ref tmp,Ref out){
    g->n=0;
    for(unsigned f=0;f<frames;f++){
        Ref y={out.b,f*nr*nDown*4ul,0};
        push(g,@"sp_masks",nr*kDown,256,(Ref[]){x[f],masks},2);
        if(v.name) push(g,v.name,nr*nDown*8/v.split,128,(Ref[]){q,ex,x[f],masks,ids[f],ord[f],tmp},7);
        push(g,@"sp_join",nr*nDown*32,128,(Ref[]){tmp,y},2);
    }
}
static void replay(Frame *data,unsigned width){
    gguf_file_t *owner;
    const gguf_tensor_t *t=lookup("ffn_down_exps",&owner);
    require(t && t->ggml_type==39 && t->dims[0]==kDown && t->dims[1]==nDown && t->dims[2]==512,"down weights");
    const uint8_t *src=gguf_tensor_data(owner,t);
    require(src && owner->data_offset+t->offset+(size_t)512*bytes<=owner->mmap_size,"truncated weights");
    unsigned count=0,remap[512]={},used[512],nr=width*10;
    size_t live=0,empty=0;
    Ref ids[frames],x[frames],ord[frames];
    for(unsigned f=0;f<frames;f++){
        Frame *r=&data[f*28];
        require(r->layer==(unsigned)layer,"trace order");
        ids[f]=buf(width*20);x[f]=buf(nr*kDown);ord[f]=buf(nr);
        memcpy(x[f].b.contents,r->up,nr*kDown*4ul);
        for(unsigned i=0;i<nr*kDown;i++) live+=r->up[i]!=0;
        for(unsigned i=0;i<nr*kDown;i+=32){
            unsigned any=0;
            for(unsigned j=0;j<32;j++) any|=r->up[i+j]!=0;
            empty+=!any;
        }
        unsigned *p=ids[f].b.contents,*o=ord[f].b.contents;
        for(unsigned j=0;j<nr;j++){
            unsigned at=j/10*20+j%10,id=r->ids[at],rank=0;
            require(id<512,"expert index");
            if(!remap[id]){ used[count]=id;remap[id]=++count; }
            p[at]=remap[id]-1;
            for(unsigned i=0;i<nr;i++){
                unsigned v=r->ids[i/10*20+i%10];
                rank+=v<id || (v==id && i<j);
            }
            o[rank]=j;
        }
    }
    require((size_t)count*bytes*2<(size_t)17<<27,"memory budget"); // 2.1 GiB
    Ref w=buf(count*(size_t)bytes/4),q=buf(count*(size_t)blocks*4),ex=buf(count*(size_t)blocks/4);
    for(unsigned j=0;j<count;j++)
        memcpy((uint8_t *)w.b.contents+(size_t)j*bytes,src+(size_t)used[j]*bytes,bytes);
    unsigned low=255,high=0;
    for(size_t i=0;i<(size_t)count*blocks;i++){
        unsigned e=((uint8_t *)w.b.contents)[17*i];
        low=MIN(low,e);high=MAX(high,e);
    }
    require(high<=240,"E8M0 code too large for the exponent shortcut");
    Ref masks=buf(nr*128),tmp=buf(nr*32*nDown),ref=buf(frames*nr*nDown),out=buf(frames*nr*nDown);
    // Codes read per step: two bytes per live input and four output rows.
    double mb=live*(nDown/4*2.)/frames*1e-6;
    printf("layer %d rows %u: %u experts, %.1f%% live inputs, %.1f MB codes and %.1f MB scales per step, %.2f%% empty blocks, E8M0 %u..%u\n",
           layer,width,count,100.*live/((size_t)frames*nr*kDown),mb,nr*(double)blocks*1e-6,
           100.*empty/(frames*nr*128),low,high);
    static Graph base,alt,once;
    once.n=0;push(&once,@"sp_tile_pack",count*(blocks/4),256,(Ref[]){w,q,ex},3);
    for(unsigned f=0;f<frames;f++)
        push(&once,@"grouped_down",nr*nDown*8,128,(Ref[]){w,x[f],{ref.b,f*nr*nDown*4ul,0},ids[f],ord[f]},5);
    timed(&once);
    chain(&base,(Variant){@"sp_scalar",1},nr,q,ex,x,ids,ord,masks,tmp,out);
    timed(&base);
    require(!memcmp(ref.b.contents,out.b.contents,frames*nr*nDown*4ul),"worker down mismatch");
    for(unsigned k=0;k<kinds;k++){
        Variant v=variants[k];
        chain(&alt,v,nr,q,ex,x,ids,ord,masks,tmp,out);
        // Let the GPU leave its idle clocks before measuring.
        for(double end=NSProcessInfo.processInfo.systemUptime+.1;NSProcessInfo.processInfo.systemUptime<end;)
            @autoreleasepool { timed(&base); }
        double a[reps],b[reps];
        for(int j=-3;j<reps;j++) @autoreleasepool {
            double s,u;
            if(j&1){ s=timed(&base);u=timed(&alt); }
            else{ u=timed(&alt);s=timed(&base); }
            if(j>=0){ a[j]=s/frames;b[j]=u/frames; }
        }
        qsort(a,reps,sizeof(double),cmp);qsort(b,reps,sizeof(double),cmp);
        total[width==4][k][0]+=a[reps/2];total[width==4][k][1]+=b[reps/2];
        printf("  %-9s base %7.2f us  new %7.2f us  ratio %.3f",v.name?v.name.UTF8String:"-",
               a[reps/2],b[reps/2],b[reps/2]/a[reps/2]);
        if(!v.name){ puts("  no scalar stage");continue; }
        // Both graphs share out: clear it so only this variant can fill it.
        memset(out.b.contents,255,frames*nr*nDown*4ul);
        memset(tmp.b.contents,255,nr*32*nDown*4ul);
        timed(&alt);
        unsigned diff=0;
        for(size_t i=0;i<(size_t)frames*nr*nDown;i++)
            diff+=((uint32_t *)ref.b.contents)[i]!=((uint32_t *)out.b.contents)[i];
        wrong+=diff!=0;
        printf("  differ %u/%u\n",diff,frames*nr*nDown);
    }
    [w.b release];[q.b release];[ex.b release];[masks.b release];[tmp.b release];[ref.b release];[out.b release];
    for(unsigned f=0;f<frames;f++){ [ids[f].b release];[x[f].b release];[ord[f].b release]; }
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc>=4,"usage: nano-down trace shard1 shard2 [layer IDs]");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];compileDown();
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
        for(unsigned w=0;w<2;w++) for(unsigned k=0;k<kinds;k++)
            printf("sum of %u layers, rows %u %-9s %8.1f -> %8.1f us\n",layers,w?4:1,
                   variants[k].name?variants[k].name.UTF8String:"-",
                   total[w][k][0],total[w][k][1]);
        printf("inexact variants: %u\n",wrong);
    }
    return wrong!=0;
}
