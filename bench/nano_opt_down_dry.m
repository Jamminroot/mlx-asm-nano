// nano_opt_down_bench.m on a fake Metal device: all host code, no GPU. Catches
// missing setup in the benchmark; timings and comparisons are meaningless.
#define MTLCreateSystemDefaultDevice fakeDevice
#include "nano_opt_down_bench.m"
#undef MTLCreateSystemDefaultDevice
#include <sys/mman.h>
unsigned long long sent;
__attribute__((destructor)) static void total(void){ printf("dry run: %llu dispatches encoded\n",sent); }
@interface FakeObject : NSObject { @public NSUInteger length;void *contents; } @end
@implementation FakeObject // device, library, function, pipeline and buffer
- (id)add:(NSUInteger)n contents:(void *)p { FakeObject *b=[FakeObject new];b->length=n;b->contents=p;return b; }
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    (void)o;void *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
    require(p!=MAP_FAILED,"mmap");return [self add:n contents:p];
}
- (id)newBufferWithBytes:(const void *)p length:(NSUInteger)n options:(NSUInteger)o { (void)o;return [self add:n contents:(void *)p]; }
- (id)newBufferWithBytesNoCopy:(void *)p length:(NSUInteger)n options:(NSUInteger)o deallocator:(id)d { (void)o;(void)d;return [self add:n contents:p]; }
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e { (void)s;(void)o;(void)e;return [self retain]; }
- (id)newFunctionWithName:(NSString *)name { (void)name;return [FakeObject new]; }
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(NSUInteger)o reflection:(void *)r error:(NSError **)e {
    (void)o;(void)r;(void)e;return [(id)d.computeFunction retain];
}
- (NSUInteger)staticThreadgroupMemoryLength { return 0; }
- (id)newCommandQueue { return [self retain]; }
- (id)commandBufferWithUnretainedReferences { return self; }
- (id)commandBuffer { return self; }
- (id)computeCommandEncoder { return self; }
- (id)computeCommandEncoderWithDispatchType:(NSUInteger)t { (void)t;return self; }
- (void)setComputePipelineState:(id)p { require(p!=nil,"nil pipeline"); }
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i { (void)off;(void)i;require(b!=nil,"nil buffer"); }
- (void)setBuffers:(const id *)b offsets:(const NSUInteger *)off withRange:(NSRange)r { (void)off;for(NSUInteger i=0;i<r.length;i++) require(b[i]!=nil,"nil buffer"); }
- (void)memoryBarrierWithScope:(NSUInteger)s { (void)s; }
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)b { extern unsigned long long sent;require(a.width && a.height && b.width,"empty dispatch");sent++; }
- (void)endEncoding {}
- (void)commit {}
- (void)waitUntilCompleted {}
- (NSUInteger)status { return MTLCommandBufferStatusCompleted; }
- (NSError *)error { return nil; }
- (double)GPUStartTime { return 0; }
- (double)GPUEndTime { return 1e-6; }
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)length { return length; }
- (void *)contents { return contents; }
@end


id<MTLDevice> fakeDevice(void){ return (id)[FakeObject new]; }
