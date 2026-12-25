// The worker's real main() on a fake Metal device: no GPU, no model output.
// Everything it encodes after "ready" goes to a trace: pipeline, bindings,
// offsets, sizes, barriers, encoder kinds and the CPU-written small buffers at
// each commit. The fake GPU returns tokens and logits as a function of
// position, so equal traces with and without NANO_MTP_ONLY mean equal work.
// Built from a patched copy by nano_mtp_only.sh (reserveModel is disabled:
// nothing is loaded into the GPU). argv: shard1 shard2; TRACE=file.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
#include <sys/mman.h>
#include <CommonCrypto/CommonDigest.h>
static FILE *trace;
static size_t copied,allocated,files;
static unsigned commands,dispatches,trees,buffersSeen;
@interface FakeBuffer : NSObject { @public NSUInteger length;char *contents;unsigned serial;int mapped; } @end
@implementation FakeBuffer
- (NSUInteger)length { return length; }
- (void *)contents { return contents; }
- (void)dealloc { if(!mapped) munmap(contents,length);[super dealloc]; }
@end
@interface FakeKernel : NSObject { @public NSString *name; } @end
@implementation FakeKernel
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)staticThreadgroupMemoryLength { return 0; }
@end
@interface FakeCommand : NSObject { @public NSMutableOrderedSet *small;NSMutableArray *lines;int tree,head; } @end
@interface FakeEncoder : NSObject { @public FakeCommand *cmd;FakeKernel *kernel;FakeBuffer *bound[16];NSUInteger offsets[16]; } @end
static const char *where(FakeBuffer *b,NSUInteger off){
    static char s[96];
    if(!b) return "nil";
    if(b->mapped){ // stable identity: file and position
        const gguf_file_t *f[]={&file,&second};
        for(int i=0;i<2;i++){
            size_t at=b->contents-(char *)f[i]->mmap_base;
            if(at<f[i]->mmap_size){ snprintf(s,sizeof s,"g%d+%zu",i,at+off);return s; }
        }
        snprintf(s,sizeof s,"preview:%zu+%zu",(size_t)b->length,off);return s;
    }
    if(!b->serial) b->serial=++buffersSeen;
    snprintf(s,sizeof s,"b%u:%zu+%zu",b->serial,(size_t)b->length,off);return s;
}
@implementation FakeEncoder
- (void)setComputePipelineState:(id)p { require(p!=nil,"nil pipeline");kernel=p; }
- (void)setBuffer:(FakeBuffer *)b offset:(NSUInteger)off atIndex:(NSUInteger)i { require(b!=nil && off<b->length && i<16,"bad binding");bound[i]=b;offsets[i]=off; }
- (void)setBuffers:(FakeBuffer *const *)b offsets:(const NSUInteger *)off withRange:(NSRange)r { for(NSUInteger i=0;i<r.length;i++) [self setBuffer:b[i] offset:off[i] atIndex:r.location+i]; }
- (void)memoryBarrierWithScope:(NSUInteger)s { [cmd->lines addObject:[NSString stringWithFormat:@"barrier %lu",(unsigned long)s]]; }
- (void)run:(MTLSize)a group:(MTLSize)g kind:(const char *)k {
    require(kernel && a.width && a.height && g.width,"empty dispatch");
    dispatches++;
    if(!trace) return;
    // df_tap* belongs to the target; experiments without bit 128 still write the ring.
    require((![kernel->name hasPrefix:@"df_"] || [kernel->name hasPrefix:@"df_tap"]) && ![kernel->name isEqual:@"tree_expand"] && ![kernel->name hasPrefix:@"ctx_"],"DFlash2 work in an MTP request");
    if([kernel->name isEqual:@"tree_accept"]) cmd->tree=1;
    if([kernel->name isEqual:@"read_hc"] || [kernel->name isEqual:@"mtp_linear_hc"]) cmd->head=1;
    NSMutableString *s=[NSMutableString stringWithFormat:@"%s %@ %lux%lu/%lu",k,kernel->name,(unsigned long)a.width,(unsigned long)a.height,(unsigned long)g.width];
    // Metal keeps bindings between dispatches; trace all of them.
    for(int i=0;i<16;i++) if(bound[i]){
        [s appendFormat:@" %d=%s",i,where(bound[i],offsets[i])];
        if(!bound[i]->mapped && bound[i]->length<=1<<20) [cmd->small addObject:bound[i]];
    }
    [cmd->lines addObject:s];
}
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)g { [self run:a group:g kind:"groups"]; }
- (void)dispatchThreads:(MTLSize)a threadsPerThreadgroup:(MTLSize)g { [self run:a group:g kind:"threads"]; }
- (void)dispatchThreadgroupsWithIndirectBuffer:(FakeBuffer *)b indirectBufferOffset:(NSUInteger)off threadsPerThreadgroup:(MTLSize)g {
    require(b && b->contents==(char *)yieldWords && off%12==4*YIELD_ARGS%12 && off>=4*YIELD_ARGS && off<4*(YIELD_ARGS+288),"indirect arguments");
    unsigned k=(off/4-YIELD_ARGS)/3;
    [self run:MTLSizeMake(yieldWords[64+k],1,1) group:g kind:k<48?"second":"third"];
}
- (void)endEncoding { [cmd->lines addObject:@"end"]; }
@end
// Token at a position: repetitive stretches trigger the suffix copy path.
static unsigned oracleToken(unsigned pos){
    if(pos%160<70) return 2000+pos%5;
    unsigned h=pos*2654435761u;h^=h>>15;return 2000+h%60000;
}
@implementation FakeCommand
- (id)init { self=[super init];small=[NSMutableOrderedSet new];lines=[NSMutableArray new];return self; }
- (void)dealloc { [small release];[lines release];[super dealloc]; }
- (id)encoder:(NSString *)kind { [lines addObject:kind];FakeEncoder *e=[[FakeEncoder new] autorelease];e->cmd=self;return e; }
- (id)computeCommandEncoder { return [self encoder:@"serial"]; }
- (id)computeCommandEncoderWithDispatchType:(NSUInteger)t { return [self encoder:t?@"concurrent":@"serial"]; }
- (void)commit {
    if(!trace) return;
    commands++;
    for(NSString *l in lines) fprintf(trace,"%s\n",l.UTF8String);
    for(FakeBuffer *b in small){
        unsigned char d[CC_SHA256_DIGEST_LENGTH];CC_SHA256(b->contents,(CC_LONG)b->length,d);
        fprintf(trace,"data %s %02x%02x%02x%02x%02x%02x\n",where(b,0),d[0],d[1],d[2],d[3],d[4],d[5]);
    }
    fputs("commit\n",trace);
    unsigned *p=params.b.contents,pos=p[1];
    if(tree){
        unsigned *ctl=treeCtl.b.contents,n=pos%1000>=600?1:1+(pos*2654435761u>>30); // nothing accepted: adaptive cutoff
        trees++;
        ctl[0]=ctl[24]=n;ctl[25]=ctl[29]=0;
        for(unsigned t=0;t<4;t++){ ctl[12+t]=oracleToken(pos+1+t);ctl[20+t]=t;p[2*t+2]=oracleToken(pos+1+t); }
    }else if(head){
        static unsigned set[8];
        float *z=logits.b.contents;
        for(unsigned r=0;r<8;r++){
            z[r*262144+set[r]]=0;set[r]=oracleToken(p[2*r+1]+1);z[r*262144+set[r]]=200;
        }
        // One output row for prompts: the last prompt position.
        if(p[2*BATCH]>8 || !p[2*BATCH+1]){
            unsigned last=p[2*(p[2*BATCH]-1)+1];
            z[set[0]]=0;set[0]=oracleToken(last+1);z[set[0]]=200;
        }
        if(ballots.b) memset(ballots.b.contents,255,ballots.b.length);
    }
}
- (void)waitUntilCompleted { fputs(trace?"wait\n":"",trace?trace:stderr); }
- (NSUInteger)status { return MTLCommandBufferStatusCompleted; }
- (NSError *)error { return nil; }
- (double)GPUStartTime { return 0; }
- (double)GPUEndTime { return 1e-6; }
@end
@interface FakeDevice : NSObject @end
@implementation FakeDevice // device, queue and library
- (id)add:(NSUInteger)n contents:(void *)p mapped:(int)m { FakeBuffer *b=[FakeBuffer new];b->length=n;b->contents=p;b->mapped=m;return b; }
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    (void)o;allocated+=n;
    void *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
    require(p!=MAP_FAILED,"mmap");return [self add:n contents:p mapped:0];
}
- (id)newBufferWithBytes:(const void *)s length:(NSUInteger)n options:(NSUInteger)o { (void)s;copied+=n;id b=[self newBufferWithLength:n options:o];allocated-=n;return b; }
- (id)newBufferWithBytesNoCopy:(void *)p length:(NSUInteger)n options:(NSUInteger)o deallocator:(id)d { (void)o;(void)d;files+=n;return [self add:n contents:p mapped:1]; }
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e { (void)s;(void)o;(void)e;return [self retain]; }
- (id)newFunctionWithName:(NSString *)name { FakeKernel *k=[FakeKernel new];k->name=[name copy];return k; }
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(NSUInteger)o reflection:(void *)r error:(NSError **)e { (void)o;(void)r;(void)e;return [(id)d.computeFunction retain]; }
- (id)newCommandQueue { return [self retain]; }
- (id)commandBuffer { return [[FakeCommand new] autorelease]; }
- (id)commandBufferWithUnretainedReferences { return [self commandBuffer]; }
@end
id<MTLDevice> fakeDevice(void){ return (id)[FakeDevice new]; }
void fakeReady(void){
    fprintf(stderr,"startup: %.1f MB copied from the checkpoint, %.1f MB of buffers, %u dispatches\n",copied/1e6,allocated/1e6,dispatches);
    if(getenv("TRACE")) require((trace=fopen(getenv("TRACE"),"w"))!=NULL,"trace");
    dispatches=0;
}
int main(int argc,char **argv){
    int rc=nano_worker_main(argc,argv);
    fprintf(stderr,"requests: %u command buffers, %u dispatches, %u tree cycles\n",commands,dispatches,trees);
    if(trace) fclose(trace);
    return rc;
}
