// ARM64 context graph builder ABI.

typedef struct {
    id<MTLDevice> device;
    const Graph *context;
    Graph *gpuContext;
    Graph *ctxPack;
    id kernels[5]; // df_mm, df_kv, ctx_pack, ctx_dot, ctx_split
    Ref taps;
} NanoGpuContext;

_Static_assert(offsetof(NanoGpuContext, kernels) == 32 &&
               offsetof(NanoGpuContext, taps) == 72 &&
               sizeof(NanoGpuContext) == 96 &&
               sizeof(Step) == 224 &&
               offsetof(Graph, n) == 2048 * 224 &&
               sizeof(Ref) == 24,
               "ASM nano_build_gpu_context ABI mismatch");

extern int nano_build_gpu_context(const NanoGpuContext *);

static void buildGpuContextNative(void) {
    NanoGpuContext c = {
        gpu, &contextGraph, &gpuContext, &ctxPack,
        {pipelineFor(@"df_mm"), pipelineFor(@"df_kv"),
         pipelineFor(@"ctx_pack"), pipelineFor(@"ctx_dot"), pipelineFor(@"ctx_split")},
        taps
    };
    int rc = nano_build_gpu_context(&c);
    require(rc != -1, "unexpected context graph");
    require(rc != -2, "unexpected context projection");
    require(rc != -3, "unexpected context KV");
    require(rc == 0, "gpuContext build failed");
}
