// objc_msgSend vs per-encoder method pointers on mock encoders; --metal also
// encodes into a real encoder that is never committed. See nano_imp.sh.
#import "nano_imp.h"
#include <time.h>
#pragma clang diagnostic ignored "-Wincomplete-implementation"
#pragma clang diagnostic ignored "-Wobjc-method-access"
#pragma clang diagnostic ignored "-Wundeclared-selector"
enum { DISPATCHES=2000, BINDINGS=6, ROUNDS=41 };
static void require(int ok,const char *msg){ if(!ok){fprintf(stderr,"nano_imp: %s\n",msg);exit(1);} }
static uint64_t hash;
static unsigned forwarded;
static inline void mix(uint64_t v){ hash=(hash^v)*0x100000001b3ULL; }
// Every argument reaches the hash, so a wrong register or stack slot shows up.
#define BODY(tag) \
-(void)setComputePipelineState:(id)p{mix(tag+1);mix((uintptr_t)p);} \
-(void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i{mix(tag+2);mix((uintptr_t)b);mix(o);mix(i);} \
-(void)setBuffers:(const id *)b offsets:(const NSUInteger *)o withRange:(NSRange)r{mix(tag+3);mix(r.location);mix(r.length); \
    for(NSUInteger i=0;i<r.length;i++){mix((uintptr_t)b[i]);mix(o[i]);}} \
-(void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i{mix(tag+4);mix(n);mix(i); \
    for(NSUInteger j=0;j<n;j++) mix(((const uint8_t *)p)[j]);} \
-(void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)b{mix(tag+5);mix(a.width);mix(a.height);mix(a.depth); \
    mix(b.width);mix(b.height);mix(b.depth);} \
-(void)memoryBarrierWithScope:(MTLBarrierScope)s{mix(tag+6);mix(s);}
@interface MockA : NSObject @end
@implementation MockA BODY(100) @end
@interface MockB : NSObject @end
@implementation MockB BODY(200) @end
@interface MockSub : MockA @end // inherits all but one method
@implementation MockSub
-(void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i{mix(999);[super setBuffer:b offset:o atIndex:i];}
@end
@interface MockNarrow : MockA @end // same selector, incompatible argument width
@implementation MockNarrow
-(void)setBytes:(const void *)p length:(unsigned)n atIndex:(NSUInteger)i{mix(777);mix(n);mix(i);mix(*(const uint8_t *)p);}
@end
@interface MockProxy : NSObject { @public id target; } @end // forwarding only, like a debug wrapper
@implementation MockProxy
-(NSMethodSignature *)methodSignatureForSelector:(SEL)s{return [target methodSignatureForSelector:s];}
-(void)forwardInvocation:(NSInvocation *)v{forwarded++;[v invokeWithTarget:target];}
@end
// Cheap callee for timing: the call overhead is what differs.
static volatile uintptr_t sink;
@interface MockFast : NSObject @end
@implementation MockFast
-(void)setComputePipelineState:(id)p{sink=(uintptr_t)p;}
-(void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i{sink=(uintptr_t)b+o+i;}
-(void)setBuffers:(const id *)b offsets:(const NSUInteger *)o withRange:(NSRange)r{for(NSUInteger i=0;i<r.length;i++) sink=(uintptr_t)b[i]+o[i];}
-(void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i{sink=(uintptr_t)p+n+i;}
-(void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)b{sink=a.width+b.width;}
-(void)memoryBarrierWithScope:(MTLBarrierScope)s{sink=s;}
@end
static id pipeline,buffers[BINDINGS];
static NSUInteger offsets[BINDINGS];
// mode 0 msgSend, 1 pointers; batch: one setBuffers call instead of six.
__attribute__((noinline)) static void encode(Encoder e,int direct,int batch,int bytes,unsigned count){
    uint32_t words[2]={7,9};
    if(!direct) for(unsigned j=0;j<count;j++){
        if(j) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:pipeline];
        if(batch) [e setBuffers:buffers offsets:offsets withRange:NSMakeRange(0,BINDINGS)];
        else for(unsigned i=0;i<BINDINGS;i++) [e setBuffer:buffers[i] offset:offsets[i] atIndex:i];
        if(bytes){words[0]=j;[e setBytes:words length:sizeof words atIndex:BINDINGS];}
        [e dispatchThreadgroups:MTLSizeMake(j+1,2,3) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }else{
        NanoImp f=nanoImpResolve(e);
        for(unsigned j=0;j<count;j++){
            if(j) impBarrier(&f,e,MTLBarrierScopeBuffers);
            impPipeline(&f,e,pipeline);
            if(batch) impBuffers(&f,e,buffers,offsets,NSMakeRange(0,BINDINGS));
            else for(unsigned i=0;i<BINDINGS;i++) impBuffer(&f,e,buffers[i],offsets[i],i);
            if(bytes){words[0]=j;impBytes(&f,e,words,sizeof words,BINDINGS);}
            impGroups(&f,e,MTLSizeMake(j+1,2,3),MTLSizeMake(32,1,1));
        }
    }
}
static uint64_t trace(Encoder e,int direct,int batch){ hash=0xcbf29ce484222325ULL;encode(e,direct,batch,1,50);return hash; }
static void check(const char *name,Encoder e,unsigned expected){
    unsigned got=nanoImpResolve(e).direct;
    for(int batch=0;batch<2;batch++) require(trace(e,0,batch)==trace(e,1,batch),name);
    require(got==expected && nanoImpResolve(e).direct==expected,name); // first and remembered verdict
    printf("%-12s identical calls, direct mask 0x%02x\n",name,got);
}
static double now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static int order(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void timing(const char *name,int bytes,Encoder (^make)(void),void (^finish)(Encoder)){
    double us[4][ROUNDS];
    for(int r=-5;r<ROUNDS;r++) for(unsigned k=0;k<4;k++) @autoreleasepool {
        unsigned m=(k*(r&1?1:3)+(unsigned)(r+5))%4;
        Encoder e=make();
        double t=now();
        encode(e,m&1,m>>1,bytes,DISPATCHES);
        t=(now()-t)*1e-3;
        finish(e);
        if(r>=0) us[m][r]=t;
    }
    for(unsigned m=0;m<4;m++) qsort(us[m],ROUNDS,sizeof(double),order);
    printf("%-14s %9.1f %9.1f %15.1f %9.1f\n",name,us[0][ROUNDS/2],us[1][ROUNDS/2],us[2][ROUNDS/2],us[3][ROUNDS/2]);
}
int main(int argc,char **argv){
    @autoreleasepool {
        pipeline=[NSObject new];
        for(unsigned i=0;i<BINDINGS;i++){buffers[i]=[NSObject new];offsets[i]=(NSUInteger)i<<33|i*256;}
        MockProxy *proxy=[MockProxy new];
        proxy->target=[MockA new];
        check("MockA",(Encoder)[MockA new],0x3f);
        check("MockB",(Encoder)[MockB new],0x3f);
        check("MockSub",(Encoder)[MockSub new],0x3f);
        check("MockNarrow",(Encoder)[MockNarrow new],0x37);
        check("MockProxy",(Encoder)proxy,0);
        require(forwarded>0,"proxy did not forward");
        require(!nanoImpResolve(nil).direct,"nil encoder");encode(nil,1,0,1,3);
        // Classes alternate, then a method is replaced between two encoders.
        for(unsigned i=0;i<100;i++){
            Encoder e=(Encoder)(i%3==0?[MockA new]:i%3==1?(id)[MockB new]:(id)proxy);
            require(trace(e,0,i&1)==trace(e,1,i&1),"alternating classes");
        }
        Method a=class_getInstanceMethod([MockA class],@selector(setBuffer:offset:atIndex:));
        Method b=class_getInstanceMethod([MockB class],@selector(setBuffer:offset:atIndex:));
        Encoder e=(Encoder)[MockA new];
        uint64_t before=trace(e,1,0);
        method_exchangeImplementations(a,b);
        require(trace(e,1,0)==trace(e,0,0) && trace(e,1,0)!=before,"swizzled method");
        method_exchangeImplementations(a,b);
        require(trace(e,1,0)==before,"restored method");
        puts("nil, alternating classes and swizzling between encoders: ok");

        double t=now();
        for(unsigned i=0;i<100000;i++) sink=nanoImpResolve(e).direct;
        printf("resolve, known class: %.0f ns per encoder\n",(now()-t)/100000);
        printf("us per %d dispatches, %d bindings, median of %d\n%-14s %9s %9s %15s %9s\n",DISPATCHES,BINDINGS,ROUNDS,
               "encoder","msgSend","direct","batch msgSend","direct");
        id fast=[MockFast new];
        for(int bytes=0;bytes<2;bytes++)
            timing(bytes?"Mock+setBytes":"Mock",bytes,^{return (Encoder)fast;},^(Encoder x){(void)x;});
        if(argc==2 && !strcmp(argv[1],"--metal")){
            id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
            id<MTLCommandQueue> queue=[gpu newCommandQueue];
            NSError *error=nil;
            id<MTLLibrary> lib=[gpu newLibraryWithSource:@"kernel void f(device uint *a [[buffer(0)]]){a[0]=1;}" options:nil error:&error];
            require(lib!=nil,"library");
            pipeline=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"f"] error:&error];
            require(pipeline!=nil,"pipeline");
            for(unsigned i=0;i<BINDINGS;i++){
                buffers[i]=[gpu newBufferWithLength:4096 options:MTLResourceStorageModeShared];offsets[i]=i*256;
            }
            id<MTLCommandBuffer> cmd=[queue commandBufferWithUnretainedReferences];
            Encoder real=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            printf("%s: direct mask 0x%02x\n",object_getClassName(real),nanoImpResolve(real).direct);
            [real endEncoding];
            for(int bytes=0;bytes<2;bytes++) timing(bytes?"Metal+setBytes":"Metal",bytes,^{
                id<MTLCommandBuffer> c=[queue commandBufferWithUnretainedReferences];
                return [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            },^(Encoder x){[x endEncoding];}); // never committed
        }
    }
    return 0;
}
