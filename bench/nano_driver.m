// Probe the active public Metal implementation. No model or kernel extensions.
// clang -O3 -Wall -framework Metal -framework Foundation bench/nano_driver.m -o build/nano-driver
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <time.h>
static void identify(id object,SEL method){
    Dl_info info={};
    IMP imp=[object methodForSelector:method];
    dladdr((const void *)imp,&info);
    printf("%s %s: %s\n",object_getClassName(object),sel_getName(method),
           info.dli_fname?info.dli_fname:"unknown");
}
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
int main(void){ @autoreleasepool {
    id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    NSError *error=nil;
    NSString *src=@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void add(device uint *o,device const uint *a,device const uint *b,"
        "device const uint *c,device const uint *d,device const uint *e,uint i [[thread_position_in_grid]])"
        "{o[i]=a[i]+b[i]+c[i]+d[i]+e[i];}";
    id<MTLLibrary> lib=[gpu newLibraryWithSource:src options:nil error:&error];
    if(!lib){NSLog(@"%@",error);return 1;}
    id<MTLComputePipelineState> pipe=[gpu newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"add"] error:&error];
    if(!pipe){NSLog(@"%@",error);return 1;}
    id<MTLBuffer> buffers[6];
    NSUInteger offsets[6];
    for(unsigned i=0;i<6;i++){
        buffers[i]=[gpu newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        offsets[i]=i*256;
        for(unsigned j=0;j<32;j++) ((unsigned *)buffers[i].contents)[i*64+j]=i+j;
    }
    enum { N=1024, R=41 };
    double us[2][R],submit[2][R],gpuTime[2][R];
    for(int r=-3;r<R;r++) for(unsigned k=0;k<2;k++) @autoreleasepool {
        unsigned m=k^(r&1);
        id<MTLCommandBuffer> cmd=[queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if(r==-3 && !k){
            printf("%s\n",gpu.name.UTF8String);
            identify(enc,@selector(setBuffer:offset:atIndex:));
            identify(enc,@selector(setBuffers:offsets:withRange:));
            identify(enc,@selector(dispatchThreadgroups:threadsPerThreadgroup:));
            identify(cmd,@selector(commit));
            identify(cmd,@selector(waitUntilCompleted));
        }
        memset(buffers[0].contents,0,128);
        uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        for(int j=0;j<N;j++){
            if(j) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:pipe];
            if(m) [enc setBuffers:buffers offsets:offsets withRange:NSMakeRange(0,6)];
            else for(unsigned i=0;i<6;i++) [enc setBuffer:buffers[i] offset:offsets[i] atIndex:i];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        [enc endEncoding];
        uint64_t end=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cmd commit];
        uint64_t sent=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) return 2;
        for(unsigned j=0;j<32;j++) if(((unsigned *)buffers[0].contents)[j]!=15+j*5) return 3;
        if(r>=0){
            us[m][r]=(end-start)*.001;submit[m][r]=(sent-end)*.001;
            gpuTime[m][r]=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
        }
    }
    for(int m=0;m<2;m++){
        qsort(us[m],R,sizeof(double),cmp);qsort(submit[m],R,sizeof(double),cmp);
        qsort(gpuTime[m],R,sizeof(double),cmp);
        printf("%s %d dispatches median us: encode %.2f commit %.2f GPU %.2f\n",
               m?"batch":"scalar",N,us[m][R/2],submit[m][R/2],gpuTime[m][R/2]);
    }
    return 0;
}}
