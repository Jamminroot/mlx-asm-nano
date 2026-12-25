// CPU-only differential, error, guard-page, and ABI test for ARM64 ASM
// buildTree() (bench/nano_tree_plan.{S,inc}) against the real C buildTree()
// in src/metal/nano.m across nstates = {0, 1, 2, 64, 79}, pre-populated
// commitTree (16 KV cache entries), and optional NANO_LIVE / NANO_PREFETCH.
// Zero Metal/GPU calls.
#define NANO_TREE_REFERENCE
#define main nano_unused_main
#include "../src/metal/nano.m"
#undef main
#include "../src/metal/nano_tree_plan.inc"
#include <sys/mman.h>

typedef struct {
    uint64_t tag;
    uint64_t length;
    uint64_t options;
    uint64_t cfgWords;
} TpBufSnap;

typedef struct {
    TpBufSnap buf;
    size_t off;
    size_t stride;
} TpRefSnap;

typedef struct {
    uint64_t pipelineTag;
    unsigned category;
    unsigned threads, group, n;
    unsigned grid;
    unsigned char skipShort, parallel;
    TpRefSnap args[8];
} TpStepSnap;

typedef struct {
    TpStepSnap steps[128];
    unsigned n;
} TpGraphSnap;

typedef struct {
    TpGraphSnap expand, draw, single, copy, commit, advance;
    TpBufSnap allocs[128];
    unsigned allocCount;
} TpSnap;

@interface TpBuffer : NSObject {
@public
    TpBufSnap snap;
    void *mapped;
    int nullContents;
}
@end
@implementation TpBuffer
- (void)dealloc {
    if (mapped) munmap(mapped, snap.length ? snap.length : 16);
    [super dealloc];
}
- (NSUInteger)length { return (NSUInteger)snap.length; }
- (void *)contents { return nullContents ? NULL : mapped; }
@end

@interface TpPipeline : NSObject {
@public
    uint64_t tag;
}
@end
@implementation TpPipeline
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
@end

@interface TpDevice : NSObject {
@public
    uint64_t nextTag;
    unsigned allocCount;
    int failAllocAt;
    int nullContentsAt;
    NSMutableArray *live;
}
- (void)reset;
- (id)sentinel:(uint64_t)t len:(NSUInteger)n;
@end

@implementation TpDevice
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
- (void)reset {
    nextTag = 0;
    allocCount = 0;
    failAllocAt = -1;
    nullContentsAt = -1;
    [live removeAllObjects];
}
- (id)sentinel:(uint64_t)t len:(NSUInteger)n {
    TpBuffer *b = [[[TpBuffer alloc] init] autorelease];
    b->snap = (TpBufSnap){t, n, MTLResourceStorageModeShared, 0};
    return b;
}
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    int idx = (int)allocCount;
    if (failAllocAt == idx) return nil;
    void *p = mmap(NULL, n ? n : 16, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    require(p != MAP_FAILED, "fake mmap");
    TpBuffer *b = [[TpBuffer alloc] init];
    b->mapped = p;
    b->nullContents = (nullContentsAt == idx);
    b->snap = (TpBufSnap){++nextTag, n, o, 0};
    allocCount++;
    [live addObject:b];
    return b;
}
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e {
    (void)s; (void)o; (void)e;
    return [self retain];
}
- (id)newFunctionWithName:(NSString *)name {
    TpPipeline *p = [[TpPipeline alloc] init];
    uint64_t h = 14695981039346656037ULL;
    for (const char *s = name.UTF8String; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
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

static TpBufSnap snapBuf(id b) {
    if (!b) { TpBufSnap z = {0}; return z; }
    TpBuffer *tb = (TpBuffer *)b;
    TpBufSnap s = tb->snap;
    if (tb->mapped && s.length == 8) {
        uint64_t w = 0;
        memcpy(&w, tb->mapped, 8);
        s.cfgWords = w;
    }
    return s;
}

static void snapGraph(const Graph *g, TpGraphSnap *out) {
    require(g->n <= 128, "tree graph snap cap");
    out->n = g->n;
    for (unsigned i = 0; i < g->n; i++) {
        const Step *s = &g->steps[i];
        TpStepSnap *d = &out->steps[i];
        memset(d, 0, sizeof(*d));
        d->pipelineTag = s->pipeline ? ((TpPipeline *)s->pipeline)->tag : 0;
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

static void captureSnap(TpDevice *dev, TpSnap *out) {
    memset(out, 0, sizeof(*out));
    snapGraph(&expandTree, &out->expand);
    snapGraph(&drawTree, &out->draw);
    snapGraph(&drawSingle, &out->single);
    snapGraph(&drawCopy, &out->copy);
    snapGraph(&commitTree, &out->commit);
    snapGraph(&advanceTree, &out->advance);
    out->allocCount = dev->allocCount;
    require(dev->allocCount <= 128, "alloc cap");
    for (unsigned i = 0; i < dev->allocCount; i++) out->allocs[i] = snapBuf(dev->live[i]);
}

static int compareSnaps(const TpSnap *a, const TpSnap *b, const char *ctx, int checkAllocOrder, int fatal) {
    if (checkAllocOrder) {
        if (a->allocCount != b->allocCount || memcmp(a->allocs, b->allocs, a->allocCount * sizeof(TpBufSnap)) != 0) {
            if (fatal) { fprintf(stderr, "ALLOC MISMATCH (%s): ref=%u asm=%u\n", ctx, a->allocCount, b->allocCount); exit(1); }
            return 0;
        }
    }
    const char *names[6] = {"expandTree", "drawTree", "drawSingle", "drawCopy", "commitTree", "advanceTree"};
    const TpGraphSnap *ga[6] = {&a->expand, &a->draw, &a->single, &a->copy, &a->commit, &a->advance};
    const TpGraphSnap *gb[6] = {&b->expand, &b->draw, &b->single, &b->copy, &b->commit, &b->advance};
    for (int gi = 0; gi < 6; gi++) {
        if (ga[gi]->n != gb[gi]->n) {
            if (fatal) { fprintf(stderr, "%s.n MISMATCH (%s): ref=%u asm=%u\n", names[gi], ctx, ga[gi]->n, gb[gi]->n); exit(1); }
            return 0;
        }
        for (unsigned si = 0; si < ga[gi]->n; si++) {
            const TpStepSnap *sa = &ga[gi]->steps[si], *sb = &gb[gi]->steps[si];
            if (checkAllocOrder) {
                if (memcmp(sa, sb, sizeof(TpStepSnap)) != 0) {
                    if (fatal) { fprintf(stderr, "%s.steps[%u] MISMATCH (%s)\n", names[gi], si, ctx); exit(1); }
                    return 0;
                }
            } else {
                // When NANO_LIVE is on, buf(4*2048) allocates after nano_build_tree's dfConfigs
                // instead of before them; compare everything except tag numbering!
                if (sa->pipelineTag != sb->pipelineTag || sa->category != sb->category ||
                    sa->threads != sb->threads || sa->group != sb->group || sa->n != sb->n ||
                    sa->grid != sb->grid || sa->skipShort != sb->skipShort || sa->parallel != sb->parallel) {
                    if (fatal) { fprintf(stderr, "%s.steps[%u] HEADER MISMATCH (%s)\n", names[gi], si, ctx); exit(1); }
                    return 0;
                }
                for (unsigned k = 0; k < sa->n; k++) {
                    if (sa->args[k].buf.length != sb->args[k].buf.length ||
                        sa->args[k].buf.cfgWords != sb->args[k].buf.cfgWords ||
                        sa->args[k].off != sb->args[k].off || sa->args[k].stride != sb->args[k].stride) {
                        if (fatal) { fprintf(stderr, "%s.steps[%u].args[%u] MISMATCH (%s)\n", names[gi], si, k, ctx); exit(1); }
                        return 0;
                    }
                }
            }
        }
    }
    return 1;
}

static void resetGraphs(int poison, unsigned preCommitSteps, id prePipe, Ref preArg) {
    Graph *gs[6] = {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree};
    for (int i = 0; i < 6; i++) {
        memset(gs[i]->steps, poison ? 0xCC : 0, 128 * sizeof(Step));
        gs[i]->n = 0;
    }
    // Pre-populate commitTree with synthetic KV treeCache steps (just like build() does for 8 attn layers!)
    for (unsigned i = 0; i < preCommitSteps; i++) {
        Step *s = &commitTree.steps[commitTree.n++];
        memset(s, 0, sizeof(*s));
        s->pipeline = prePipe;
        s->threads = 256; s->group = 256; s->n = 1; s->args[0] = preArg;
    }
#ifndef NANO_DISPATCH_REFERENCE
    memset(kernelCache, 0, sizeof(kernelCache));
#endif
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

static uint64_t g_diff_checks = 0;
static uint64_t g_err_checks = 0;
static uint64_t g_abi_checks = 0;

static void testErrorsAndABI(TpDevice *dev, id prePipe, Ref preArg) {
    [dev reset];
    gpu = (id<MTLDevice>)dev; lib = (id<MTLLibrary>)dev; pipelines = [NSMutableDictionary new];
    id k[9] = {
        pipelineFor(@"tree_ranges"), pipelineFor(@"tree_merge"), pipelineFor(@"tree_expand"),
        pipelineFor(@"tree_peaks"), pipelineFor(@"tree_sample"), pipelineFor(@"tree_accept"),
        pipelineFor(@"tree_cache"), pipelineFor(@"tree_state"), pipelineFor(@"tree_advance"),
    };

    // 2 valid states (conv + gdp)
    Buffer st2[2] = {
        (Buffer)[dev sentinel:0xF001ULL len:8ULL * 16896 * 3 * 4],
        (Buffer)[dev sentinel:0xF002ULL len:8ULL * 1536 * 128 * 4],
    };

    // 1. -1: allocation failure on EVERY slot (4 scratch + 1 taps cfg + 2 state cfgs = 7 slots) + NULL contents
    for (int slot = 0; slot < 7; slot++) {
        resetGraphs(1, 0, prePipe, preArg);
        [dev reset];
        dev->failAllocAt = slot;
        NanoTreePlan p = {(id<MTLDevice>)dev,
            {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree},
            {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]},
            {proposals, selector, predBook, succBook, params, treeCtl, logits, taps},
            st2, 2u};
        require(nano_build_tree(&p) == -1, "err -1 alloc");
        g_err_checks++;
    }
    for (int slot = 4; slot < 7; slot++) {
        resetGraphs(1, 0, prePipe, preArg);
        [dev reset];
        dev->nullContentsAt = slot;
        NanoTreePlan p = {(id<MTLDevice>)dev,
            {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree},
            {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]},
            {proposals, selector, predBook, succBook, params, treeCtl, logits, taps},
            st2, 2u};
        require(nano_build_tree(&p) == -1, "err -1 contents");
        g_err_checks++;
    }

    // 2. -3: nil kernel on EVERY ONE of the 9 kernel slots + nil states array / nil state element
    for (int ki = 0; ki < 9; ki++) {
        resetGraphs(1, 0, prePipe, preArg);
        [dev reset];
        NanoTreePlan p = {(id<MTLDevice>)dev,
            {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree},
            {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]},
            {proposals, selector, predBook, succBook, params, treeCtl, logits, taps},
            st2, 2u};
        p.kernels[ki] = nil;
        require(nano_build_tree(&p) == -3, "err -3 nil kernel");
        g_err_checks++;
    }
    {
        resetGraphs(1, 0, prePipe, preArg);
        [dev reset];
        Buffer badSt[2] = {st2[0], nil};
        NanoTreePlan p = {(id<MTLDevice>)dev,
            {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree},
            {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]},
            {proposals, selector, predBook, succBook, params, treeCtl, logits, taps},
            badSt, 2u};
        require(nano_build_tree(&p) == -3, "err -3 nil state");
        p.states = NULL;
        resetGraphs(1, 0, prePipe, preArg);
        require(nano_build_tree(&p) == -3, "err -3 NULL states ptr");
        g_err_checks += 2;
    }

    // 3. -2: misaligned state size (not divisible by 96) + graph capacity overflow on each graph
    {
        Buffer badLen[1] = {(Buffer)[dev sentinel:0xF003ULL len:128 * 97]}; // size=97, 97%96!=0!
        resetGraphs(1, 0, prePipe, preArg);
        [dev reset];
        NanoTreePlan p = {(id<MTLDevice>)dev,
            {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree},
            {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]},
            {proposals, selector, predBook, succBook, params, treeCtl, logits, taps},
            badLen, 1u};
        require(nano_build_tree(&p) == -2, "err -2 misaligned state");
        g_err_checks++;
    }
    Graph *capGraphs[4] = {&expandTree, &drawTree, &commitTree, &advanceTree};
    for (int gi = 0; gi < 4; gi++) {
        resetGraphs(0, 0, prePipe, preArg);
        capGraphs[gi]->n = 2048;
        [dev reset];
        NanoTreePlan p = {(id<MTLDevice>)dev,
            {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree},
            {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]},
            {proposals, selector, predBook, succBook, params, treeCtl, logits, taps},
            st2, 2u};
        require(nano_build_tree(&p) == -2, "err -2 graph full");
        g_err_checks++;
    }

    // 4. Guard page on NanoTreePlan + AAPCS64 callee-saved preservation (ok & error)
    GuardBuf g = guardAlloc(sizeof(NanoTreePlan));
    NanoTreePlan *gp = (NanoTreePlan *)(g.base + g.page + g.rw - sizeof(NanoTreePlan));
    *gp = (NanoTreePlan){(id<MTLDevice>)dev,
        {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree},
        {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8]},
        {proposals, selector, predBook, succBook, params, treeCtl, logits, taps},
        st2, 2u};

    for (int mode = 0; mode < 2; mode++) {
        resetGraphs(1, 0, prePipe, preArg);
        [dev reset];
        if (mode == 1) dev->failAllocAt = 5;
        register uint64_t r0 __asm__("x0") = (uint64_t)(uintptr_t)gp;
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
            "bl _nano_build_tree\n"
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
        require((int)(uint32_t)r0 == (mode == 0 ? 0 : -1), "ABI ret");
        g_abi_checks++;
    }
    guardFree(g);
}

static void negativeControl(const TpSnap *base) {
    TpSnap *m = (TpSnap *)malloc(sizeof(TpSnap));
    require(m != NULL, "oom");
    *m = *base;
    require(compareSnaps(base, m, "neg_base", 1, 0) == 1, "neg base");
    m->single.steps[0].threads += 1;
    require(compareSnaps(base, m, "neg_single_t", 1, 0) == 0, "neg single threads");
    *m = *base; m->copy.steps[1].threads += 1;
    require(compareSnaps(base, m, "neg_copy_t", 1, 0) == 0, "neg copy threads");
    *m = *base; m->commit.steps[m->commit.n - 1].args[3].buf.cfgWords ^= 1;
    require(compareSnaps(base, m, "neg_cfg", 1, 0) == 0, "neg state cfg");
    *m = *base; m->expand.steps[2].args[6].off += 4;
    require(compareSnaps(base, m, "neg_off", 1, 0) == 0, "neg arg off");
    *m = *base; m->advance.steps[0].pipelineTag ^= 1;
    require(compareSnaps(base, m, "neg_adv", 1, 0) == 0, "neg advance pipe");
    free(m);
}

int main(void) {
    @autoreleasepool {
        TpDevice *devRef = [[TpDevice alloc] init];
        TpDevice *devAsm = [[TpDevice alloc] init];

        // Sentinel inputs with varied non-zero offsets/strides to verify exact Ref preservation
        proposals = (Ref){[devRef sentinel:0xE001ULL len:16ULL * DRAFT_VOCAB * 2], 16, 0};
        selector  = (Ref){[devRef sentinel:0xE002ULL len:16ULL * 128 * 4], 32, 0};
        predBook  = (Ref){[devRef sentinel:0xE003ULL len:262144ULL * 256 * 2], 48, 0};
        succBook  = (Ref){[devRef sentinel:0xE004ULL len:262144ULL * 256 * 2], 64, 0};
        params    = (Ref){[devRef sentinel:0xE005ULL len:(2 * BATCH + 2) * 4], 0, 0};
        treeCtl   = (Ref){[devRef sentinel:0xE006ULL len:48 * 4], 0, 0};
        logits    = (Ref){[devRef sentinel:0xE007ULL len:8ULL * 262144 * 4], 80, 0};
        taps      = (Ref){[devRef sentinel:0xE008ULL len:BATCH * 15360 * 2], 96, 0};

        // Dummy contextGraph.steps[0].args[1] for NANO_PREFETCH test
        contextGraph.n = 1;
        contextGraph.steps[0].args[1] = (Ref){[devRef sentinel:0xE009ULL len:15360ULL * 3072 * 2], 0, 0};

        id prePipe = [devRef newFunctionWithName:@"tree_cache"];
        Ref preArg = {[devRef sentinel:0xE00AULL len:65536ULL * 256 * 4], 0, 0};

        // Build realistic state buffers (alternating conv and gdp state sizes, up to 79)
        Buffer poolStates[79];
        for (unsigned i = 0; i < 79; i++) {
            NSUInteger bytes = (i & 1) ? (8ULL * 1536 * 128 * 4) : (8ULL * 16896 * 3 * 4);
            poolStates[i] = (Buffer)[devRef sentinel:0xF100ULL + i len:bytes];
        }

        TpSnap *refSnap = (TpSnap *)calloc(1, sizeof(TpSnap));
        TpSnap *asmSnap = (TpSnap *)calloc(1, sizeof(TpSnap));
        TpSnap *full64  = (TpSnap *)calloc(1, sizeof(TpSnap));
        require(refSnap && asmSnap && full64, "oom");

        // 1. Differential across nstates = {0, 1, 2, 64, 79} x preCommitSteps = {0, 16} (strict alloc order!)
        unsetenv("NANO_LIVE");
        unsetenv("NANO_PREFETCH");
        const unsigned ns_list[] = {0, 1, 2, 64, 79};
        const unsigned pre_list[] = {0, 16};
        for (size_t ni = 0; ni < sizeof(ns_list) / sizeof(ns_list[0]); ni++) {
            for (size_t pi = 0; pi < sizeof(pre_list) / sizeof(pre_list[0]); pi++) {
                nstates = ns_list[ni];
                for (unsigned k = 0; k < nstates; k++) states[k] = poolStates[k];

                // Reference C buildTree()
                resetGraphs(0, pre_list[pi], prePipe, preArg);
                [devRef reset]; gpu = (id<MTLDevice>)devRef; lib = (id<MTLLibrary>)devRef;
                pipelines = [NSMutableDictionary new];
                buildTree();
                captureSnap(devRef, refSnap);

                // ASM buildTreeNative() on poisoned 0xCC step arrays!
                resetGraphs(1, pre_list[pi], prePipe, preArg);
                [devAsm reset]; gpu = (id<MTLDevice>)devAsm; lib = (id<MTLLibrary>)devAsm;
                pipelines = [NSMutableDictionary new];
                buildTreeNative();
                captureSnap(devAsm, asmSnap);

                char ctx[64];
                snprintf(ctx, sizeof(ctx), "nstates=%u pre=%u", nstates, pre_list[pi]);
                compareSnaps(refSnap, asmSnap, ctx, 1, 1);

                require(asmSnap->expand.n == 3 && asmSnap->draw.n == 3 &&
                        asmSnap->single.n == 3 && asmSnap->copy.n == 3 &&
                        asmSnap->advance.n == 1 &&
                        asmSnap->commit.n == pre_list[pi] + 1 + nstates, "counts");
                require(asmSnap->single.steps[0].threads == 65536 && asmSnap->single.steps[1].threads == 256, "drawSingle");
                require(asmSnap->copy.steps[0].threads == 524288 && asmSnap->copy.steps[1].threads == 2048, "drawCopy");
                if (nstates == 64 && pre_list[pi] == 16) *full64 = *asmSnap;
                g_diff_checks++;
            }
        }

        // 2. Also verify NANO_LIVE and NANO_PREFETCH glue combos in .inc!
        for (unsigned fl = 1; fl <= 3; fl++) {
            if (fl & 1) setenv("NANO_LIVE", "1", 1); else unsetenv("NANO_LIVE");
            if (fl & 2) setenv("NANO_PREFETCH", "1", 1); else unsetenv("NANO_PREFETCH");
            nstates = 4;
            for (unsigned k = 0; k < nstates; k++) states[k] = poolStates[k];

            resetGraphs(0, 16, prePipe, preArg);
            [devRef reset]; gpu = (id<MTLDevice>)devRef; lib = (id<MTLLibrary>)devRef;
            pipelines = [NSMutableDictionary new];
            buildTree();
            captureSnap(devRef, refSnap);

            // Use zeroed Graph here because NANO_PREFETCH delegates to nano.m's C push(),
            // which relies on BSS-zeroed Step.category when profile == 0.
            resetGraphs(0, 16, prePipe, preArg);
            [devAsm reset]; gpu = (id<MTLDevice>)devAsm; lib = (id<MTLLibrary>)devAsm;
            pipelines = [NSMutableDictionary new];
            buildTreeNative();
            captureSnap(devAsm, asmSnap);

            char ctx[64];
            snprintf(ctx, sizeof(ctx), "live=%u prefetch=%u", fl & 1, (fl >> 1) & 1);
            compareSnaps(refSnap, asmSnap, ctx, (fl & 1) == 0, 1);
            g_diff_checks++;
        }
        unsetenv("NANO_LIVE"); unsetenv("NANO_PREFETCH");

        testErrorsAndABI(devAsm, prePipe, preArg);
        negativeControl(full64);

        printf("buildTree differential: %llu configs passed, 0 mismatches "
               "(nstates 0/1/2/64/79 x preCommit 0/16 + LIVE/PREFETCH)\n",
               (unsigned long long)g_diff_checks);
        printf("error paths (-1..-3): %llu checks passed\n", (unsigned long long)g_err_checks);
        printf("guard page + ABI preservation: %llu checks passed\n", (unsigned long long)g_abi_checks);
        printf("negative control: ok (5/5 perturbations caught)\n");

        free(full64); free(asmSnap); free(refSnap);
        [prePipe release];
        [devAsm release];
        [devRef release];
    }
    return 0;
}
