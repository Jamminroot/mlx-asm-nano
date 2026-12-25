// CPU-only differential, error, guard-page, and ABI test for ARM64 ASM
// nano_build_gpu_context (bench/nano_ctx_plan.{S,inc}) against the real
// C buildGpuContext() in src/metal/nano_draft.inc, driven on the REAL
// contextGraph built by buildDraft() from dflash2/model.safetensors on a fake
// CPU MTLDevice (zero Metal/GPU calls).
#define NANO_DISPATCH_REFERENCE
#define main nano_unused_main
#include "../src/metal/nano.m"
#undef main
#include "../src/metal/nano_ctx_plan.inc"
#include <sys/mman.h>

typedef struct {
    uint64_t tag;
    uint64_t length;
    uint64_t options;
    uint64_t cfgWords; // 8-byte payload for length==8 config buffers
    unsigned isWeight;
} CtxBufSnap;

typedef struct {
    CtxBufSnap buf;
    size_t off;
    size_t stride;
} CtxRefSnap;

typedef struct {
    uint64_t pipelineTag;
    unsigned category;
    unsigned threads, group, n;
    unsigned grid;
    unsigned char skipShort, parallel;
    CtxRefSnap args[8];
} CtxStepSnap;

typedef struct {
    CtxStepSnap steps[64];
    unsigned n;
} CtxGraphSnap;

typedef struct {
    CtxGraphSnap gpuContext;
    CtxGraphSnap ctxPack;
    CtxBufSnap allocs[64];
    unsigned allocCount;
} CtxResultSnap;

@interface CtxBuffer : NSObject {
@public
    CtxBufSnap snap;
    void *mapped;
    int nullContents;
}
@end

@implementation CtxBuffer
- (void)dealloc {
    if (mapped) munmap(mapped, snap.length ? snap.length : 16);
    [super dealloc];
}
- (NSUInteger)length { return (NSUInteger)snap.length; }
- (void *)contents { return nullContents ? NULL : mapped; }
@end

@interface CtxPipeline : NSObject {
@public
    uint64_t tag;
}
@end
@implementation CtxPipeline
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
@end

@interface CtxDevice : NSObject {
@public
    uint64_t nextTag;
    unsigned allocCount;
    int failAllocAt;      // -1 = never
    int nullContentsAt;   // -1 = never
    NSMutableArray *live;
}
- (void)resetRecording;
- (id)makeSentinelWithTag:(uint64_t)t length:(NSUInteger)n;
@end

@implementation CtxDevice
- (instancetype)init {
    self = [super init];
    if (self) {
        live = [[NSMutableArray alloc] init];
        failAllocAt = -1;
        nullContentsAt = -1;
    }
    return self;
}
- (void)dealloc {
    [live release];
    [super dealloc];
}
- (void)resetRecording {
    nextTag = 0;
    allocCount = 0;
    failAllocAt = -1;
    nullContentsAt = -1;
    [live removeAllObjects];
}
- (id)makeSentinelWithTag:(uint64_t)t length:(NSUInteger)n {
    CtxBuffer *b = [[[CtxBuffer alloc] init] autorelease];
    b->snap.tag = t;
    b->snap.length = n;
    b->snap.options = MTLResourceStorageModeShared;
    return b;
}
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    int idx = (int)allocCount;
    if (failAllocAt == idx) return nil;
    void *p = mmap(NULL, n ? n : 16, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    require(p != MAP_FAILED, "fake mmap");
    CtxBuffer *b = [[CtxBuffer alloc] init];
    b->mapped = p;
    b->nullContents = (nullContentsAt == idx);
    b->snap.tag = ++nextTag;
    b->snap.length = n;
    b->snap.options = o;
    b->snap.isWeight = 0;
    allocCount++;
    [live addObject:b];
    return b;
}
- (id)newBufferWithBytes:(const void *)ptr length:(NSUInteger)n options:(NSUInteger)o {
    (void)ptr;
    CtxBuffer *b = [[CtxBuffer alloc] init];
    b->mapped = NULL;
    b->snap.tag = ++nextTag;
    b->snap.length = n;
    b->snap.options = o;
    b->snap.isWeight = 1;
    allocCount++;
    [live addObject:b];
    return b;
}
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e {
    (void)s; (void)o; (void)e;
    return [self retain];
}
- (id)newFunctionWithName:(NSString *)name {
    CtxPipeline *p = [[CtxPipeline alloc] init];
    uint64_t h = 14695981039346656037ULL;
    for (const char *s = name.UTF8String; *s; s++) h = (h ^ (unsigned char)*s) * 1099598103ULL;
    p->tag = h;
    return p;
}
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d
                                    options:(NSUInteger)o
                                 reflection:(void *)r
                                      error:(NSError **)e {
    (void)o; (void)r; (void)e;
    return [(id)d.computeFunction retain];
}
@end

static CtxBufSnap snapBuf(id b) {
    if (!b) { CtxBufSnap z = {0}; return z; }
    CtxBuffer *cb = (CtxBuffer *)b;
    CtxBufSnap s = cb->snap;
    if (!s.isWeight && cb->mapped && s.length == 8) {
        uint64_t w = 0;
        memcpy(&w, cb->mapped, 8);
        s.cfgWords = w;
    }
    return s;
}

static void snapGraph(const Graph *g, CtxGraphSnap *out) {
    require(g->n <= 64, "graph snap cap");
    out->n = g->n;
    for (unsigned i = 0; i < g->n; i++) {
        const Step *s = &g->steps[i];
        CtxStepSnap *d = &out->steps[i];
        memset(d, 0, sizeof(*d));
        d->pipelineTag = s->pipeline ? ((CtxPipeline *)s->pipeline)->tag : 0;
        d->category = s->category;
        d->threads = s->threads;
        d->group = s->group;
        d->n = s->n;
        d->grid = (unsigned)s->grid;
        d->skipShort = s->skipShort;
        d->parallel = s->parallel;
        for (unsigned k = 0; k < s->n && k < 8; k++) {
            d->args[k].buf = snapBuf(s->args[k].b);
            d->args[k].off = s->args[k].off;
            d->args[k].stride = s->args[k].stride;
        }
    }
}

static void captureResult(CtxDevice *dev, CtxResultSnap *out) {
    memset(out, 0, sizeof(*out));
    snapGraph(&gpuContext, &out->gpuContext);
    snapGraph(&ctxPack, &out->ctxPack);
    out->allocCount = dev->allocCount;
    require(dev->allocCount <= 64, "alloc snap cap");
    for (unsigned i = 0; i < dev->allocCount; i++) {
        out->allocs[i] = snapBuf(dev->live[i]);
    }
}

static int compareCtxSnaps(const CtxResultSnap *a, const CtxResultSnap *b, int fatal) {
    if (a->allocCount != b->allocCount) {
        if (fatal) { fprintf(stderr, "allocCount mismatch: ref=%u asm=%u\n", a->allocCount, b->allocCount); exit(1); }
        return 0;
    }
    for (unsigned i = 0; i < a->allocCount; i++) {
        if (memcmp(&a->allocs[i], &b->allocs[i], sizeof(CtxBufSnap)) != 0) {
            if (fatal) {
                fprintf(stderr, "alloc[%u] mismatch: ref(tag=%llu len=%llu cfg=%llx) asm(tag=%llu len=%llu cfg=%llx)\n",
                        i, (unsigned long long)a->allocs[i].tag, (unsigned long long)a->allocs[i].length,
                        (unsigned long long)a->allocs[i].cfgWords,
                        (unsigned long long)b->allocs[i].tag, (unsigned long long)b->allocs[i].length,
                        (unsigned long long)b->allocs[i].cfgWords);
                exit(1);
            }
            return 0;
        }
    }
    const char *names[2] = {"gpuContext", "ctxPack"};
    const CtxGraphSnap *ga[2] = {&a->gpuContext, &a->ctxPack};
    const CtxGraphSnap *gb[2] = {&b->gpuContext, &b->ctxPack};
    for (int gi = 0; gi < 2; gi++) {
        if (ga[gi]->n != gb[gi]->n) {
            if (fatal) { fprintf(stderr, "%s.n mismatch: ref=%u asm=%u\n", names[gi], ga[gi]->n, gb[gi]->n); exit(1); }
            return 0;
        }
        for (unsigned si = 0; si < ga[gi]->n; si++) {
            if (memcmp(&ga[gi]->steps[si], &gb[gi]->steps[si], sizeof(CtxStepSnap)) != 0) {
                if (fatal) {
                    fprintf(stderr, "%s.steps[%u] mismatch\n", names[gi], si);
                    exit(1);
                }
                return 0;
            }
        }
    }
    return 1;
}

typedef struct { uint8_t *base; size_t page, rw, total; } GuardBuf;
static GuardBuf guardAlloc(size_t n) {
    size_t page = (size_t)getpagesize();
    size_t rw = ((n + page - 1) / page) * page;
    size_t total = rw + 2 * page;
    uint8_t *p = (uint8_t *)mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require(p != MAP_FAILED, "guard mmap");
    require(mprotect(p, page, PROT_NONE) == 0 && mprotect(p + page + rw, page, PROT_NONE) == 0, "mprotect");
    return (GuardBuf){p, page, rw, total};
}
static void guardFree(GuardBuf g) { munmap(g.base, g.total); }

static uint64_t g_err_checks = 0;
static uint64_t g_abi_checks = 0;

static void testErrorsAndABI(CtxDevice *dev) {
    Graph *badCtx = (Graph *)malloc(sizeof(Graph));
    Graph *gOut   = (Graph *)malloc(sizeof(Graph));
    Graph *gPack  = (Graph *)malloc(sizeof(Graph));
    require(badCtx && gOut && gPack, "oom");

    id k[5] = {pipelineFor(@"df_mm"), pipelineFor(@"df_kv"),
               pipelineFor(@"ctx_pack"), pipelineFor(@"ctx_dot"), pipelineFor(@"ctx_split")};
    id bogusPipe = pipelineFor(@"df_norm");

    // 1. -1: context->n != 17 (0, 16, 18)
    const unsigned bad_ns[] = {0, 1, 16, 18, 2048};
    for (size_t i = 0; i < sizeof(bad_ns) / sizeof(bad_ns[0]); i++) {
        memcpy(badCtx, &contextGraph, sizeof(Graph));
        badCtx->n = bad_ns[i];
        gOut->n = gPack->n = 0;
        [dev resetRecording];
        NanoGpuContext c = {(id<MTLDevice>)dev, badCtx, gOut, gPack, {k[0], k[1], k[2], k[3], k[4]}, taps};
        require(nano_build_gpu_context(&c) == -1 && dev->allocCount == 0, "err -1");
        g_err_checks++;
    }

    // 2. -2: bad df_mm pipeline at step 0 and every stage-1 projection index (2,3,5,6,8,9,11,12,14,15)
    const unsigned proj_idx[] = {0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15};
    for (size_t i = 0; i < sizeof(proj_idx) / sizeof(proj_idx[0]); i++) {
        memcpy(badCtx, &contextGraph, sizeof(Graph));
        badCtx->steps[proj_idx[i]].pipeline = bogusPipe;
        gOut->n = gPack->n = 0;
        [dev resetRecording];
        NanoGpuContext c = {(id<MTLDevice>)dev, badCtx, gOut, gPack, {k[0], k[1], k[2], k[3], k[4]}, taps};
        require(nano_build_gpu_context(&c) == -2, "err -2");
        g_err_checks++;
    }

    // 3. -3: bad df_kv pipeline at every KV index (4, 7, 10, 13, 16)
    const unsigned kv_idx[] = {4, 7, 10, 13, 16};
    for (size_t i = 0; i < sizeof(kv_idx) / sizeof(kv_idx[0]); i++) {
        memcpy(badCtx, &contextGraph, sizeof(Graph));
        badCtx->steps[kv_idx[i]].pipeline = bogusPipe;
        gOut->n = gPack->n = 0;
        [dev resetRecording];
        NanoGpuContext c = {(id<MTLDevice>)dev, badCtx, gOut, gPack, {k[0], k[1], k[2], k[3], k[4]}, taps};
        require(nano_build_gpu_context(&c) == -3, "err -3");
        g_err_checks++;
    }

    // 4. -4: allocation failure on EVERY ONE of the 18 allocations (0..17) + NULL contents on config buffer
    for (int slot = 0; slot < 18; slot++) {
        gOut->n = gPack->n = 0;
        [dev resetRecording];
        dev->failAllocAt = slot;
        NanoGpuContext c = {(id<MTLDevice>)dev, &contextGraph, gOut, gPack, {k[0], k[1], k[2], k[3], k[4]}, taps};
        require(nano_build_gpu_context(&c) == -4, "err -4 alloc");
        g_err_checks++;
    }
    gOut->n = gPack->n = 0;
    [dev resetRecording];
    dev->nullContentsAt = 3; // first dfConfig buffer
    {
        NanoGpuContext c = {(id<MTLDevice>)dev, &contextGraph, gOut, gPack, {k[0], k[1], k[2], k[3], k[4]}, taps};
        require(nano_build_gpu_context(&c) == -4, "err -4 contents");
        g_err_checks++;
    }

    // 5. -5: graph capacity overflow on ctxPack and gpuContext (both push & copy_step paths!)
    const unsigned over_pack[] = {2048, 2047, 2040};
    for (size_t i = 0; i < sizeof(over_pack) / sizeof(over_pack[0]); i++) {
        gOut->n = 0; gPack->n = over_pack[i];
        [dev resetRecording];
        NanoGpuContext c = {(id<MTLDevice>)dev, &contextGraph, gOut, gPack, {k[0], k[1], k[2], k[3], k[4]}, taps};
        require(nano_build_gpu_context(&c) == -5, "err -5 ctxPack");
        g_err_checks++;
    }
    const unsigned over_gpu[] = {2048, 2047, 2046, 2045, 2044, 2036};
    for (size_t i = 0; i < sizeof(over_gpu) / sizeof(over_gpu[0]); i++) {
        gOut->n = over_gpu[i]; gPack->n = 0;
        [dev resetRecording];
        NanoGpuContext c = {(id<MTLDevice>)dev, &contextGraph, gOut, gPack, {k[0], k[1], k[2], k[3], k[4]}, taps};
        require(nano_build_gpu_context(&c) == -5, "err -5 gpuContext");
        g_err_checks++;
    }

    // 6. Guard page on NanoGpuContext + AAPCS64 callee-saved preservation (ok & error)
    GuardBuf g = guardAlloc(sizeof(NanoGpuContext));
    NanoGpuContext *gc = (NanoGpuContext *)(g.base + g.page + g.rw - sizeof(NanoGpuContext));
    *gc = (NanoGpuContext){(id<MTLDevice>)dev, &contextGraph, gOut, gPack, {k[0], k[1], k[2], k[3], k[4]}, taps};

    for (int mode = 0; mode < 2; mode++) {
        gOut->n = gPack->n = 0;
        [dev resetRecording];
        if (mode == 1) dev->failAllocAt = 5;
        register uint64_t r0 __asm__("x0") = (uint64_t)(uintptr_t)gc;
        register uint64_t r_ok __asm__("x9") = 0;
        __asm__ volatile(
            "stp x19, x20, [sp, #-144]!\n"
            "stp x21, x22, [sp, #16]\n stp x23, x24, [sp, #32]\n"
            "stp x25, x26, [sp, #48]\n stp x27, x28, [sp, #64]\n"
            "stp d8,  d9,  [sp, #80]\n stp d10, d11, [sp, #96]\n"
            "stp d12, d13, [sp, #112]\n stp d14, d15, [sp, #128]\n"
            "mov x19, #0x111\n mov x20, #0x222\n mov x21, #0x333\n mov x22, #0x444\n"
            "mov x23, #0x555\n mov x24, #0x666\n mov x25, #0x777\n mov x26, #0x888\n"
            "mov x27, #0x999\n mov x28, sp\n"
            "fmov d8, x19\n fmov d9, x20\n fmov d10, x21\n fmov d11, x22\n"
            "fmov d12, x23\n fmov d13, x24\n fmov d14, x25\n fmov d15, x26\n"
            "bl _nano_build_gpu_context\n"
            "mov x9, #1\n"
            "cmp x19, #0x111\n csel x9, x9, xzr, eq\n"
            "cmp x20, #0x222\n csel x9, x9, xzr, eq\n"
            "cmp x21, #0x333\n csel x9, x9, xzr, eq\n"
            "cmp x22, #0x444\n csel x9, x9, xzr, eq\n"
            "cmp x23, #0x555\n csel x9, x9, xzr, eq\n"
            "cmp x24, #0x666\n csel x9, x9, xzr, eq\n"
            "cmp x25, #0x777\n csel x9, x9, xzr, eq\n"
            "cmp x26, #0x888\n csel x9, x9, xzr, eq\n"
            "cmp x27, #0x999\n csel x9, x9, xzr, eq\n"
            "cmp sp, x28\n     csel x9, x9, xzr, eq\n"
            "fmov x10, d8\n  cmp x10, x19\n csel x9, x9, xzr, eq\n"
            "fmov x10, d9\n  cmp x10, x20\n csel x9, x9, xzr, eq\n"
            "fmov x10, d10\n cmp x10, x21\n csel x9, x9, xzr, eq\n"
            "fmov x10, d11\n cmp x10, x22\n csel x9, x9, xzr, eq\n"
            "fmov x10, d12\n cmp x10, x23\n csel x9, x9, xzr, eq\n"
            "fmov x10, d13\n cmp x10, x24\n csel x9, x9, xzr, eq\n"
            "fmov x10, d14\n cmp x10, x25\n csel x9, x9, xzr, eq\n"
            "fmov x10, d15\n cmp x10, x26\n csel x9, x9, xzr, eq\n"
            "ldp d14, d15, [sp, #128]\n ldp d12, d13, [sp, #112]\n"
            "ldp d10, d11, [sp, #96]\n  ldp d8,  d9,  [sp, #80]\n"
            "ldp x27, x28, [sp, #64]\n  ldp x25, x26, [sp, #48]\n"
            "ldp x23, x24, [sp, #32]\n  ldp x21, x22, [sp, #16]\n"
            "ldp x19, x20, [sp], #144\n"
            : "+r"(r0), "=r"(r_ok)
            :
            : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8",
              "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x30",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory");
        require(r_ok == 1, "ABI clobber");
        require((int)(uint32_t)r0 == (mode == 0 ? 0 : -4), "ABI ret");
        g_abi_checks++;
    }

    guardFree(g);
    free(gPack);
    free(gOut);
    free(badCtx);
}

static void negativeControl(const CtxResultSnap *base) {
    CtxResultSnap m = *base;
    require(compareCtxSnaps(base, &m, 0) == 1, "neg base");
    m.ctxPack.steps[3].args[3].buf.cfgWords ^= 1;
    require(compareCtxSnaps(base, &m, 0) == 0, "neg cfg");
    m = *base; m.gpuContext.steps[1].pipelineTag ^= 1;
    require(compareCtxSnaps(base, &m, 0) == 0, "neg pipe");
    m = *base; m.gpuContext.steps[5].args[2].buf.tag += 1;
    require(compareCtxSnaps(base, &m, 0) == 0, "neg arg");
    m = *base; m.allocs[0].length += 4;
    require(compareCtxSnaps(base, &m, 0) == 0, "neg len");
    m = *base; m.ctxPack.n -= 1;
    require(compareCtxSnaps(base, &m, 0) == 0, "neg n");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) {
            fprintf(stderr, "usage: %s dflash2/model.safetensors\n", argv[0]);
            return 2;
        }
        CtxDevice *dev = [[CtxDevice alloc] init];
        gpu = (id<MTLDevice>)dev;
        draftPath = argv[1];
        compile(0);

        params = (Ref){[dev makeSentinelWithTag:0xE001ULL length:BATCH * 8 + 16], 0, 0};
        Ref emb    = {[dev makeSentinelWithTag:0xE002ULL length:3072ULL * 262144 * 2], 0, 0};
        Ref output = {[dev makeSentinelWithTag:0xE003ULL length:3072ULL * 262144 * 2], 0, 0};

        // Build REAL contextGraph (17 steps) and taps from dflash2/model.safetensors!
        buildDraft(emb, output);
        require(contextGraph.n == 17, "expected 17 contextGraph steps from buildDraft");

        // Snapshot contextGraph immutability check
        Graph *ctxBefore = (Graph *)malloc(sizeof(Graph));
        require(ctxBefore != NULL, "oom");
        memcpy(ctxBefore, &contextGraph, sizeof(Graph));

        // 1. Run REAL C buildGpuContext() from nano_draft.inc
        CtxDevice *devRef = [[CtxDevice alloc] init];
        gpu = (id<MTLDevice>)devRef;
        gpuContext.n = 0;
        ctxPack.n = 0;
        buildGpuContext();
        CtxResultSnap refSnap;
        captureResult(devRef, &refSnap);

        // 2. Run ARM64 ASM buildGpuContextNative() (using nano_ctx_plan.S + .inc)
        CtxDevice *devAsm = [[CtxDevice alloc] init];
        gpu = (id<MTLDevice>)devAsm;
        // Poison step memory first to confirm ASM zeroes category & sets all fields!
        memset(gpuContext.steps, 0xCC, 32 * sizeof(Step));
        memset(ctxPack.steps, 0xCC, 32 * sizeof(Step));
        gpuContext.n = 0;
        ctxPack.n = 0;
        buildGpuContextNative();
        CtxResultSnap asmSnap;
        captureResult(devAsm, &asmSnap);

        // Verify contextGraph was NOT mutated
        require(memcmp(ctxBefore, &contextGraph, sizeof(Graph)) == 0, "contextGraph mutated");
        compareCtxSnaps(&refSnap, &asmSnap, 1);

        require(asmSnap.gpuContext.n == 13 && asmSnap.ctxPack.n == 11 && asmSnap.allocCount == 18,
                "unexpected gpuContext/ctxPack counts");

        testErrorsAndABI(devAsm);
        negativeControl(&asmSnap);

        printf("buildGpuContext differential (on real buildDraft graph): PASS (0 mismatches)\n");
        printf("  gpuContext=%u steps, ctxPack=%u steps, allocs=%u (5 scratch + 13 dfConfig)\n",
               asmSnap.gpuContext.n, asmSnap.ctxPack.n, asmSnap.allocCount);
        printf("  error paths (-1..-5): %llu checks passed\n", (unsigned long long)g_err_checks);
        printf("  guard page + ABI preservation: %llu checks passed\n", (unsigned long long)g_abi_checks);
        printf("  negative control: ok (5/5 perturbations caught)\n");

        free(ctxBefore);
        [devAsm release];
        [devRef release];
        [dev release];
    }
    return 0;
}
