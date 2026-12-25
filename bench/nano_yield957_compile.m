// Create the named pipelines of the production shader blob. No GPU commands.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
int main(int argc,char **argv){ @autoreleasepool {
    initMtpOnly();
    gpu=MTLCreateSystemDefaultDevice();
    require(gpu!=nil && argc>1,"usage: nano_yield957_compile kernels");
    compile(0);
    for(int i=1;i<argc;i++){
        id<MTLComputePipelineState> p=pipelineFor(@(argv[i]));
        require(p.threadExecutionWidth==32,"SIMD width");
        printf("%s: up to %lu threads, %lu bytes of threadgroup memory\n",argv[i],
               (unsigned long)p.maxTotalThreadsPerThreadgroup,(unsigned long)p.staticThreadgroupMemoryLength);
    }
    return 0;
} }
