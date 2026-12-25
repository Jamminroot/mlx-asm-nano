// Standalone replay on captured route IDs and post-activation values.
// Only the experts in the trace are copied, one layer at a time.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main

enum { frames=12, routes=40, kDown=4096, nDown=768, bytes=4096*768/32*17 };
typedef struct { unsigned layer,ids[80]; float up[routes*kDown]; } Frame;
static Graph base,alt,pack;
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static double timed(Graph *g){
    id<MTLCommandBuffer> cmd=encodeGraph(g,g->n,0,1,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String);
    return (cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
}
static void replay(Frame *data,unsigned width){
    gguf_file_t *owner;
    const gguf_tensor_t *t=lookup("ffn_down_exps",&owner);
    require(t && t->ggml_type==39 && t->dims[0]==4096 && t->dims[1]==768 && t->dims[2]==512,"down weights");
    const char *src=gguf_tensor_data(owner,t);
    require(src && owner->data_offset+t->offset+(size_t)512*bytes<=owner->mmap_size,"truncated weights");
    unsigned count=0,remap[512]={},used[512];
    Ref ids[frames],up[frames],ord[frames];
    unsigned nr=width*10;
    for(unsigned f=0;f<frames;f++){
        Frame *r=&data[f*28];
        require(r->layer==(unsigned)layer,"trace order");
        ids[f]=buf(width*20);up[f]=buf(nr*kDown);ord[f]=buf(nr);
        memcpy(up[f].b.contents,r->up,nr*kDown*4);
        unsigned *p=ids[f].b.contents,*o=ord[f].b.contents;
        for(unsigned j=0;j<nr;j++){
            unsigned at=j/10*20+j%10,id=r->ids[at];
            require(id<512,"expert index");
            if(!remap[id]){used[count]=id;remap[id]=++count;}
            p[at]=remap[id]-1;
            // Match group_routes ordering, including ties.
            unsigned rank=0;
            for(unsigned i=0;i<nr;i++){
                unsigned v=r->ids[i/10*20+i%10];
                rank+=v<id || (v==id && i<j);
            }
            o[rank]=j;
        }
    }
    Ref w=buf(count*bytes/4),q=buf(count*bytes/17*4),ex=buf(count*bytes/17/4);
    for(unsigned j=0;j<count;j++)
        memcpy((char *)w.b.contents+j*bytes,src+(size_t)used[j]*bytes,bytes);
    Ref tmp=buf(nr*32*nDown),masks=buf(nr*128);
    Ref ref=buf(frames*nr*nDown),out=buf(frames*nr*nDown);
    for(unsigned mode=1;mode<=4;mode*=4){
        pack.n=base.n=alt.n=0;
        if(mode==1) push(&pack,@"sp_tile_pack",count*768*128/4,256,(Ref[]){w,q,ex},3);
        else push(&pack,@"sp_pack4",count*768*128,128,(Ref[]){w,q,ex},3);
        timed(&pack);
        for(unsigned f=0;f<frames;f++){
            Ref a={ref.b,f*nr*nDown*4,0},b={out.b,f*nr*nDown*4,0};
            push(&base,@"grouped_down",nr*768*8,128,(Ref[]){w,up[f],a,ids[f],ord[f]},5);
            push(&alt,@"sp_masks",nr*4096,256,(Ref[]){up[f],masks},2);
            push(&alt,mode==1?@"sp_scalar":@"sp_four",nr*768*8*mode,128,
                 (Ref[]){q,ex,up[f],masks,ids[f],ord[f],tmp},7);
            push(&alt,@"sp_join",nr*768*32,128,(Ref[]){tmp,b},2);
        }
        double a[21],b[21];
        for(int j=-3;j<21;j++) @autoreleasepool {
            double x,y;
            if(j&1){x=timed(&base);y=timed(&alt);}
            else {y=timed(&alt);x=timed(&base);}
            if(j>=0){a[j]=x/frames;b[j]=y/frames;}
        }
        qsort(a,21,sizeof(double),cmp);qsort(b,21,sizeof(double),cmp);
        double error=0,norm=0;unsigned diff=0;
        for(unsigned i=0;i<frames*nr*nDown;i++){
            double x=((float *)ref.b.contents)[i],y=((float *)out.b.contents)[i];
            error+=(x-y)*(x-y);norm+=x*x;diff+=x!=y;
        }
        printf("layer %d rows %u experts %u variant %u base %.2f us sparse %.2f us ratio %.3f rel %.3g diff %u\n",
               layer,width,count,mode,a[10],b[10],b[10]/a[10],sqrt(error/norm),diff);
        require(!memcmp(ref.b.contents,out.b.contents,ref.b.length),"down mismatch");
    }
    [w.b release];[q.b release];[ex.b release];
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc>=4,"usage: nano-sparse trace shard1 shard2 [layer IDs]");
        setenv("NANO_SPARSE","1",1);
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];compile(0);
        require(!gguf_open(&file,argv[2]) && !gguf_open(&second,argv[3]),"GGUF");
        NSData *trace=[NSData dataWithContentsOfFile:@(argv[1]) options:NSDataReadingMappedAlways error:NULL];
        require(trace.length==sizeof(Frame)*frames*28,"expected 12 cycles");
        Frame *f=(Frame *)trace.bytes;
        setvbuf(stdout,NULL,_IOLBF,0);
        for(int i=0;i<28;i++) @autoreleasepool {
            layer=f[i].layer;
            int selected=argc==4;
            for(int j=4;j<argc;j++) selected|=layer==atoi(argv[j]);
            if(selected){replay(f+i,1);replay(f+i,4);}
        }
    }
    return 0;
}
