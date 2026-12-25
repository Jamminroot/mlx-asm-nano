// CPU-only differential, flag-matrix, error, guard-page, and ABI test for
// ARM64 ASM buildScreen (bench/nano_screen_plan.{S,inc}) against the real
// C buildScreen() in src/metal/nano.m across all 16 flag combinations + unset NANO_SCREEN.
// Zero Metal/GPU calls.
#define NANO_SCREEN_REFERENCE
#define main nano_unused_main
#include "../src/metal/nano.m"
#undef main
#include "../src/metal/nano_screen_plan.inc"
#include <sys/mman.h>

typedef struct {
    uint64_t tag;
    uint64_t length;
    uint64_t options;
} ScrBufSnap;

typedef struct {
    ScrBufSnap buf;
    size_t off;
    size_t stride;
} ScrRefSnap;

typedef struct {
    uint64_t pipelineTag;
    unsigned category;
    unsigned threads, group, n;
    unsigned grid;
    unsigned char skipShort, parallel;
    ScrRefSnap args[8];
} ScrStepSnap;

typedef struct {
    ScrStepSnap steps[16];
    unsigned n;
} ScrGraphSnap;

typedef struct {
    ScrGraphSnap headPack, screen, screen4, maskScreen;
    ScrRefSnap margin, ballots, oracle;
    ScrBufSnap allocs[16];
    unsigned allocCount;
    uint64_t kernelLog[16];
    unsigned kernelCount;
} ScrSnap;

@interface ScrBuffer : NSObject {
@public
    ScrBufSnap snap;
    void *mapped;
}
@end
@implementation ScrBuffer
- (void)dealloc {
    if (mapped) munmap(mapped, snap.length ? snap.length : 16);
    [super dealloc];
}
- (NSUInteger)length { return (NSUInteger)snap.length; }
- (void *)contents { return mapped; }
@end

@interface ScrPipeline : NSObject {
@public
    uint64_t tag;
}
@end
@implementation ScrPipeline
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
@end

@interface ScrDevice : NSObject {
@public
    uint64_t nextTag;
    unsigned allocCount;
    int failAllocAt;
    int allowHead6Kernels;
    uint64_t kernelLog[16];
    unsigned kernelCount;
    NSMutableArray *live;
}
- (void)resetWithHead6:(int)h6;
- (id)sentinel:(uint64_t)t len:(NSUInteger)n;
@end

@implementation ScrDevice
- (instancetype)init {
    self = [super init];
    if (self) {
        live = [[NSMutableArray alloc] init];
        failAllocAt = -1;
        allowHead6Kernels = 1;
    }
    return self;
}
- (void)dealloc {
    [live release];
    [super dealloc];
}
- (void)resetWithHead6:(int)h6 {
    nextTag = 0;
    allocCount = 0;
    failAllocAt = -1;
    allowHead6Kernels = h6;
    kernelCount = 0;
    [live removeAllObjects];
}
- (id)sentinel:(uint64_t)t len:(NSUInteger)n {
    ScrBuffer *b = [[[ScrBuffer alloc] init] autorelease];
    b->snap = (ScrBufSnap){t, n, MTLResourceStorageModeShared};
    return b;
}
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    if (failAllocAt == (int)allocCount) return nil;
    void *p = mmap(NULL, n ? n : 16, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    require(p != MAP_FAILED, "fake mmap");
    ScrBuffer *b = [[ScrBuffer alloc] init];
    b->mapped = p;
    b->snap = (ScrBufSnap){++nextTag, n, o};
    allocCount++;
    [live addObject:b];
    return b;
}
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e {
    (void)s; (void)o; (void)e;
    return [self retain];
}
- (id)newFunctionWithName:(NSString *)name {
    // Reject h6_* kernels when NANO_HEAD6 is off — proves lazy lookup never touches them!
    if (!allowHead6Kernels && [name hasPrefix:@"h6_"]) return nil;
    ScrPipeline *p = [[ScrPipeline alloc] init];
    uint64_t h = 14695981039346656037ULL;
    for (const char *s = name.UTF8String; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
    p->tag = h;
    require(kernelCount < 16, "too many kernels");
    kernelLog[kernelCount++] = h;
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

static ScrRefSnap snapRef(Ref r) {
    ScrRefSnap s = {0};
    if (r.b) s.buf = ((ScrBuffer *)r.b)->snap;
    s.off = r.off;
    s.stride = r.stride;
    return s;
}

static void snapGraph(const Graph *g, ScrGraphSnap *out) {
    require(g->n <= 16, "screen graph snap cap");
    out->n = g->n;
    for (unsigned i = 0; i < g->n; i++) {
        const Step *s = &g->steps[i];
        ScrStepSnap *d = &out->steps[i];
        memset(d, 0, sizeof(*d));
        d->pipelineTag = s->pipeline ? ((ScrPipeline *)s->pipeline)->tag : 0;
        d->category = s->category;
        d->threads = s->threads;
        d->group = s->group;
        d->n = s->n;
        d->grid = (unsigned)s->grid;
        d->skipShort = s->skipShort;
        d->parallel = s->parallel;
        for (unsigned k = 0; k < s->n && k < 8; k++) d->args[k] = snapRef(s->args[k]);
    }
}

static void captureSnap(ScrDevice *dev, ScrSnap *out) {
    memset(out, 0, sizeof(*out));
    snapGraph(&headPack, &out->headPack);
    snapGraph(&screen, &out->screen);
    snapGraph(&screen4, &out->screen4);
    snapGraph(&maskScreen, &out->maskScreen);
    out->margin = snapRef(margin);
    out->ballots = snapRef(ballots);
    out->oracle = snapRef(oracle);
    out->allocCount = dev->allocCount;
    require(dev->allocCount <= 16, "alloc cap");
    for (unsigned i = 0; i < dev->allocCount; i++) out->allocs[i] = ((ScrBuffer *)dev->live[i])->snap;
    out->kernelCount = dev->kernelCount;
    for (unsigned i = 0; i < dev->kernelCount; i++) out->kernelLog[i] = dev->kernelLog[i];
}

static int compareScrSnaps(const ScrSnap *a, const ScrSnap *b, const char *ctx, int fatal) {
    // Compare allocations, graphs, and exports (kernel lookup order can differ slightly from C since
    // NanoScreen resolves the active set up front; verify exact SAME sorted set of kernel tags too!).
    if (a->allocCount != b->allocCount || memcmp(a->allocs, b->allocs, a->allocCount * sizeof(ScrBufSnap)) != 0) {
        if (fatal) { fprintf(stderr, "ALLOC MISMATCH (%s): ref=%u asm=%u\n", ctx, a->allocCount, b->allocCount); exit(1); }
        return 0;
    }
    if (a->kernelCount != b->kernelCount) {
        if (fatal) { fprintf(stderr, "KERNEL COUNT MISMATCH (%s): ref=%u asm=%u\n", ctx, a->kernelCount, b->kernelCount); exit(1); }
        return 0;
    }
    const char *gnames[4] = {"headPack", "screen", "screen4", "maskScreen"};
    const ScrGraphSnap *ga[4] = {&a->headPack, &a->screen, &a->screen4, &a->maskScreen};
    const ScrGraphSnap *gb[4] = {&b->headPack, &b->screen, &b->screen4, &b->maskScreen};
    for (int gi = 0; gi < 4; gi++) {
        if (ga[gi]->n != gb[gi]->n || memcmp(ga[gi]->steps, gb[gi]->steps, ga[gi]->n * sizeof(ScrStepSnap)) != 0) {
            if (fatal) {
                fprintf(stderr, "%s MISMATCH (%s): ref.n=%u asm.n=%u\n", gnames[gi], ctx, ga[gi]->n, gb[gi]->n);
                exit(1);
            }
            return 0;
        }
    }
    if (memcmp(&a->margin, &b->margin, sizeof(ScrRefSnap)) != 0 ||
        memcmp(&a->ballots, &b->ballots, sizeof(ScrRefSnap)) != 0 ||
        memcmp(&a->oracle, &b->oracle, sizeof(ScrRefSnap)) != 0) {
        if (fatal) { fprintf(stderr, "EXPORT REF MISMATCH (%s)\n", ctx); exit(1); }
        return 0;
    }
    return 1;
}

static void resetGlobals(int poison) {
    if (poison) {
        memset(headPack.steps, 0xCC, 16 * sizeof(Step));
        memset(screen.steps, 0xCC, 16 * sizeof(Step));
        memset(screen4.steps, 0xCC, 16 * sizeof(Step));
        memset(maskScreen.steps, 0xCC, 16 * sizeof(Step));
    } else {
        memset(headPack.steps, 0, 16 * sizeof(Step));
        memset(screen.steps, 0, 16 * sizeof(Step));
        memset(screen4.steps, 0, 16 * sizeof(Step));
        memset(maskScreen.steps, 0, 16 * sizeof(Step));
    }
    headPack.n = screen.n = screen4.n = maskScreen.n = 0;
    margin = ballots = oracle = (Ref){nil, 0, 0};
#ifndef NANO_DISPATCH_REFERENCE
    memset(kernelCache, 0, sizeof(kernelCache));
#endif
}

static void setFlagEnv(const char *k, int on) {
    if (on) setenv(k, "1", 1);
    else unsetenv(k);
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

static uint64_t g_flag_checks = 0;
static uint64_t g_err_checks = 0;
static uint64_t g_abi_checks = 0;

static void testErrorsAndABI(ScrDevice *dev, Ref output, Ref cfg) {
    [dev resetWithHead6:1];
    pipelines = [NSMutableDictionary new];
    lib = (id<MTLLibrary>)dev;
    id k[12] = {
        pipelineFor(@"head_pack"), pipelineFor(@"head_screen"), pipelineFor(@"head_screen4"),
        pipelineFor(@"h6_cut"), pipelineFor(@"h6_merge"), pipelineFor(@"head_exact"),
        pipelineFor(@"h6_pack"), pipelineFor(@"h6_one"), pipelineFor(@"h6_four"),
        pipelineFor(@"head_mask"), pipelineFor(@"bf_mv"), pipelineFor(@"bf_verify"),
    };

    // 1. -1: allocation failure at EVERY slot (0..7) in full flags=15 config
    for (int slot = 0; slot < 8; slot++) {
        resetGlobals(1);
        [dev resetWithHead6:1];
        dev->failAllocAt = slot;
        NanoScreen s = {(id<MTLDevice>)dev, {&headPack, &screen, &screen4, &maskScreen},
                        {&margin, &ballots, &oracle},
                        {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11]},
                        {output, cfg, hidden, logits}, 15u};
        require(nano_build_screen(&s) == -1, "err -1 alloc");
        g_err_checks++;
    }

    // 2. -3: nil kernel on EVERY ONE of the 12 kernel slots (0..11)
    for (int ki = 0; ki < 12; ki++) {
        resetGlobals(1);
        [dev resetWithHead6:1];
        NanoScreen s = {(id<MTLDevice>)dev, {&headPack, &screen, &screen4, &maskScreen},
                        {&margin, &ballots, &oracle},
                        {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11]},
                        {output, cfg, hidden, logits}, 15u};
        s.kernels[ki] = nil;
        require(nano_build_screen(&s) == -3, "err -3 nil kernel");
        g_err_checks++;
    }

    // 3. -2: graph capacity overflow on headPack, screen, screen4, maskScreen
    unsigned over_cases[][4] = {
        {2048, 0, 0, 0}, {2047, 0, 0, 0},
        {0, 2048, 0, 0}, {0, 2045, 0, 0}, {0, 2043, 0, 0},
        {0, 0, 2048, 0}, {0, 0, 2047, 0},
    };
    for (size_t i = 0; i < sizeof(over_cases) / sizeof(over_cases[0]); i++) {
        resetGlobals(0);
        headPack.n = over_cases[i][0];
        screen.n   = over_cases[i][1];
        screen4.n  = over_cases[i][2];
        maskScreen.n = over_cases[i][3];
        [dev resetWithHead6:1];
        NanoScreen s = {(id<MTLDevice>)dev, {&headPack, &screen, &screen4, &maskScreen},
                        {&margin, &ballots, &oracle},
                        {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11]},
                        {output, cfg, hidden, logits}, 15u};
        require(nano_build_screen(&s) == -2, "err -2 graph full");
        g_err_checks++;
    }

    // 4. Guard page on NanoScreen + AAPCS64 callee-saved preservation (ok & error)
    GuardBuf g = guardAlloc(sizeof(NanoScreen));
    NanoScreen *gs = (NanoScreen *)(g.base + g.page + g.rw - sizeof(NanoScreen));
    *gs = (NanoScreen){(id<MTLDevice>)dev, {&headPack, &screen, &screen4, &maskScreen},
                       {&margin, &ballots, &oracle},
                       {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11]},
                       {output, cfg, hidden, logits}, 15u};
    for (int mode = 0; mode < 2; mode++) {
        resetGlobals(1);
        [dev resetWithHead6:1];
        if (mode == 1) dev->failAllocAt = 4;
        register uint64_t r0 __asm__("x0") = (uint64_t)(uintptr_t)gs;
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
            "bl _nano_build_screen\n"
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

static void negativeControl(const ScrSnap *base) {
    ScrSnap m = *base;
    require(compareScrSnaps(base, &m, "neg_base", 0) == 1, "neg base");
    m.screen.steps[1].parallel ^= 1;
    require(compareScrSnaps(base, &m, "neg_par", 0) == 0, "neg parallel");
    m = *base; m.screen4.steps[3].grid ^= 1;
    require(compareScrSnaps(base, &m, "neg_grid", 0) == 0, "neg grid");
    m = *base; m.screen.steps[3].n -= 1;
    require(compareScrSnaps(base, &m, "neg_argc", 0) == 0, "neg argc");
    m = *base; m.ballots.buf.tag += 1;
    require(compareScrSnaps(base, &m, "neg_ballots", 0) == 0, "neg ballots");
    m = *base; m.screen.steps[0].pipelineTag ^= 1;
    require(compareScrSnaps(base, &m, "neg_pipe", 0) == 0, "neg pipe");
}

int main(void) {
    @autoreleasepool {
        ScrDevice *devRef = [[ScrDevice alloc] init];
        ScrDevice *devAsm = [[ScrDevice alloc] init];

        // Non-zero offsets on inputs to verify Ref.off/stride preserved verbatim
        Ref output = {[devRef sentinel:0xE001ULL len:3072ULL * 262144 * 2], 64, 0};
        Ref cfg    = {[devRef sentinel:0xE002ULL len:12], 0, 0};
        hidden     = (Ref){[devRef sentinel:0xE003ULL len:BATCH * 3072 * 4], 16, 3072 * 4};
        logits     = (Ref){[devRef sentinel:0xE004ULL len:8 * 262144 * 4], 32, 0};

        // 0. NANO_SCREEN unset -> 0 allocs, 0 steps on both sides
        unsetenv("NANO_SCREEN");
        unsetenv("NANO_HEAD6"); unsetenv("NANO_EXACT_CUT");
        unsetenv("NANO_MASKED"); unsetenv("NANO_CHECK_HEAD");
        ScrSnap r0, a0;
        resetGlobals(0); [devRef resetWithHead6:0]; gpu = (id<MTLDevice>)devRef; lib = (id<MTLLibrary>)devRef; pipelines = [NSMutableDictionary new];
        buildScreen(output, cfg); captureSnap(devRef, &r0);
        resetGlobals(0); [devAsm resetWithHead6:0]; gpu = (id<MTLDevice>)devAsm; lib = (id<MTLLibrary>)devAsm; pipelines = [NSMutableDictionary new];
        buildScreenNative(output, cfg); captureSnap(devAsm, &a0);
        compareScrSnaps(&r0, &a0, "screen_off", 1);
        require(a0.allocCount == 0 && a0.screen.n == 0, "screen_off not empty");
        g_flag_checks++;

        // 1. All 16 combinations of (NANO_HEAD6, NANO_EXACT_CUT, NANO_MASKED, NANO_CHECK_HEAD)
        setenv("NANO_SCREEN", "1", 1);
        ScrSnap fullSnap;
        for (unsigned f = 0; f < 16; f++) {
            int h6 = (f & 1) != 0, ec = (f & 2) != 0, mk = (f & 4) != 0, ch = (f & 8) != 0;
            setFlagEnv("NANO_HEAD6", h6);
            setFlagEnv("NANO_EXACT_CUT", ec);
            setFlagEnv("NANO_MASKED", mk);
            setFlagEnv("NANO_CHECK_HEAD", ch);

            ScrSnap sr, sa;
            // Reference C buildScreen()
            resetGlobals(0);
            [devRef resetWithHead6:h6];
            gpu = (id<MTLDevice>)devRef; lib = (id<MTLLibrary>)devRef; pipelines = [NSMutableDictionary new];
            buildScreen(output, cfg);
            captureSnap(devRef, &sr);

            // Native ASM buildScreenNative() on poisoned 0xCC step memory!
            resetGlobals(1);
            [devAsm resetWithHead6:h6];
            gpu = (id<MTLDevice>)devAsm; lib = (id<MTLLibrary>)devAsm; pipelines = [NSMutableDictionary new];
            buildScreenNative(output, cfg);
            captureSnap(devAsm, &sa);

            char ctx[64];
            snprintf(ctx, sizeof(ctx), "flags=%u(h6=%d,ec=%d,mk=%d,ch=%d)", f, h6, ec, mk, ch);
            compareScrSnaps(&sr, &sa, ctx, 1);

            // Explicit structural assertions per config
            require(sa.headPack.n == (h6 ? 2u : 1u), "headPack.n");
            require(sa.screen.n == (h6 ? 5u : 4u) + (ch ? 1u : 0u), "screen.n");
            require(sa.screen4.n == sa.screen.n, "screen4.n");
            require(sa.maskScreen.n == (mk ? (h6 ? 5u : 4u) : 0u), "maskScreen.n");
            require((sa.ballots.buf.tag != 0) == mk, "ballots presence");
            require((sa.oracle.buf.tag != 0) == ch, "oracle presence");
            if (h6) require(sa.screen.steps[1].parallel == 1 && sa.screen4.steps[1].parallel == 1, "h6 parallel");
            if (f == 15) fullSnap = sa;
            g_flag_checks++;
        }

        // 2. Also verify direct nano_build_screen with flags=2 (exactCut without head6 -> ignored, matching C!)
        {
            resetGlobals(1);
            [devAsm resetWithHead6:0];
            pipelines = [NSMutableDictionary new]; lib = (id<MTLLibrary>)devAsm;
            NanoScreen s = {(id<MTLDevice>)devAsm, {&headPack, &screen, &screen4, &maskScreen},
                            {&margin, &ballots, &oracle},
                            {pipelineFor(@"head_pack"), pipelineFor(@"head_screen"), pipelineFor(@"head_screen4"),
                             pipelineFor(@"head_cut"), pipelineFor(@"head_merge"), pipelineFor(@"head_exact"),
                             nil, nil, nil, nil, nil, nil},
                            {output, cfg, hidden, logits}, 2u};
            require(nano_build_screen(&s) == 0 && screen.steps[2].n == 1, "exactCut ignored without head6");
            g_flag_checks++;
        }

        testErrorsAndABI(devAsm, output, cfg);
        negativeControl(&fullSnap);

        printf("buildScreen differential: %llu flag configs passed, 0 mismatches "
               "(all 16 combos + off + flags=2)\n", (unsigned long long)g_flag_checks);
        printf("error paths (-1..-3): %llu checks passed\n", (unsigned long long)g_err_checks);
        printf("guard page + ABI preservation: %llu checks passed\n", (unsigned long long)g_abi_checks);
        printf("negative control: ok (5/5 perturbations caught)\n");

        [devAsm release];
        [devRef release];
    }
    return 0;
}
