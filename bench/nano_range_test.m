// CPU-only differential test for nano_range & nano_dispatch (src/aarch64/nano_dispatch.S).
// Uses a pure-CPU fake ObjC encoder (zero Metal device/GPU calls) to record every
// barrier, pipeline, buffer binding/offset, grid and threadgroup dispatch, and compares
// ASM against an independent C reference matching src/metal/nano.m:971-1098.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define BATCH 512

typedef id<MTLBuffer> Buffer;
typedef struct { Buffer b; size_t off, stride; } Ref;
typedef enum {
    ONE = 0,
    ROWS = 1,
    DENSE_TILES = 2,
    EXPERT_TILES = 3,
    DRAFT_TILES = 4,
    FOUR = 5,
    ROUTE_ROWS = 6,
    EXPERT_ROWS = 7,
} Grid;

typedef struct {
    id<MTLComputePipelineState> pipeline;
    unsigned category;
    unsigned threads, group, n;
    Grid grid;
    unsigned char skipShort, parallel;
    Ref args[8];
} Step;

typedef struct {
    Step *start, *stop, *filter, *filterEnd;
    id<MTLComputePipelineState> score, tap;
    unsigned end, width, scope, skipIndex, paused, probe;
} NanoRange;

_Static_assert(sizeof(Ref) == 24 && offsetof(Step, args) == 32 &&
               offsetof(Step, threads) == 12 && offsetof(Step, n) == 20 &&
               offsetof(Step, grid) == 24 && offsetof(Step, skipShort) == 28 &&
               offsetof(Step, parallel) == 29 && sizeof(Step) == 224 &&
               offsetof(NanoRange, end) == 48 && offsetof(NanoRange, probe) == 68 &&
               BATCH == 512,
               "ASM Metal / NanoRange ABI mismatch");

extern void nano_dispatch(id<MTLComputeCommandEncoder>, const Step *,
                          unsigned width, unsigned scoreGroups,
                          unsigned barrierScope, size_t firstOffset,
                          size_t tapOffset, unsigned repeats);
extern int nano_range(id<MTLComputeCommandEncoder>, const NanoRange *);

// Pure-CPU stand-in objects for pipelines and buffers (never touches Metal).
@interface FakeObj : NSObject {
@public
    unsigned tag;
}
+ (instancetype)withTag:(unsigned)t;
@end

@implementation FakeObj
+ (instancetype)withTag:(unsigned)t {
    FakeObj *o = [[FakeObj alloc] init];
    o->tag = t;
    return o;
}
@end

typedef enum {
    EV_BARRIER = 1,
    EV_PIPELINE = 2,
    EV_BIND = 3,
    EV_DISPATCH = 4,
} EventKind;

typedef struct {
    EventKind kind;
    NSUInteger scope;
    const void *obj;      // pipeline or buffer pointer
    NSUInteger index;     // bind index
    NSUInteger offset;    // bind offset
    MTLSize grid;
    MTLSize tpg;
} Event;

@interface FakeEncoder : NSObject {
@public
    Event *events;
    size_t count;
    size_t cap;
    size_t rangedBindCalls;
    size_t singleBindCalls;
    int clobberMTLSize;
}
- (void)reset;
@end

@implementation FakeEncoder
- (instancetype)init {
    self = [super init];
    if (self) {
        cap = 4096;
        events = (Event *)calloc(cap, sizeof(Event));
        assert(events != NULL);
        clobberMTLSize = 1;
    }
    return self;
}
- (void)dealloc {
    free(events);
    [super dealloc];
}
- (void)reset {
    count = 0;
    rangedBindCalls = 0;
    singleBindCalls = 0;
}
- (void)pushEvent:(Event)ev {
    if (count == cap) {
        cap *= 2;
        events = (Event *)realloc(events, cap * sizeof(Event));
        assert(events != NULL);
    }
    events[count++] = ev;
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope {
    Event ev = {0};
    ev.kind = EV_BARRIER;
    ev.scope = scope;
    [self pushEvent:ev];
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    Event ev = {0};
    ev.kind = EV_PIPELINE;
    ev.obj = (__bridge const void *)state;
    [self pushEvent:ev];
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    singleBindCalls++;
    Event ev = {0};
    ev.kind = EV_BIND;
    ev.obj = (__bridge const void *)buffer;
    ev.index = index;
    ev.offset = offset;
    [self pushEvent:ev];
}
- (void)setBuffers:(const id<MTLBuffer> *)buffers
           offsets:(const NSUInteger *)offsets
         withRange:(NSRange)range {
    rangedBindCalls++;
    assert(range.location == 0 && range.length <= 8);
    assert(buffers != NULL && offsets != NULL);
    for (NSUInteger i = 0; i < range.length; i++) {
        Event ev = {0};
        ev.kind = EV_BIND;
        ev.obj = (__bridge const void *)buffers[i];
        ev.index = range.location + i;
        ev.offset = offsets[i];
        [self pushEvent:ev];
    }
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    Event ev = {0};
    ev.kind = EV_DISPATCH;
    ev.grid = threadgroupsPerGrid;
    ev.tpg = threadsPerThreadgroup;
    [self pushEvent:ev];
    // Actively mutate by-value >16B structs on stack to verify ASM rebuilds them on repeats > 1.
    if (clobberMTLSize) {
        threadgroupsPerGrid = MTLSizeMake(0xdead, 0xbeef, 99);
        threadsPerThreadgroup = MTLSizeMake(0xcafe, 0xbabe, 77);
        (void)threadgroupsPerGrid;
        (void)threadsPerThreadgroup;
    }
}
@end

// Independent C reference for nano_dispatch (src/metal/nano.m:1058-1097).
static void ref_dispatch(FakeEncoder *enc, const Step *s,
                         unsigned width, unsigned scoreGroups,
                         unsigned barrierScope, size_t firstOffset,
                         size_t tapOffset, unsigned repeats) {
    if (barrierScope) {
        [enc memoryBarrierWithScope:(MTLBarrierScope)barrierScope];
    }
    [enc setComputePipelineState:s->pipeline];
    for (unsigned b = 0; b < s->n; b++) {
        size_t off = s->args[b].off;
        if (b == 0) off += firstOffset;
        if (b == 2) off += tapOffset;
        [enc setBuffer:s->args[b].b offset:off atIndex:b];
    }
    unsigned group = s->group;
    unsigned groups = s->threads / group;
    if (scoreGroups) groups = scoreGroups;
    unsigned batch = 1;
    switch (s->grid) {
        case ONE: break;
        case ROWS: batch = width; break;
        case DENSE_TILES: batch = (width + 31u) / 32u; break;
        case EXPERT_TILES: {
            unsigned m = 10u * width;
            batch = (m < 512u ? m : 512u) + m / 16u;
            break;
        }
        case DRAFT_TILES: batch = (width + 15u) / 16u; break;
        case FOUR: batch = 4; break;
        case ROUTE_ROWS: group = 10u * width; break;
        case EXPERT_ROWS: groups = (groups / 8u) * width; break;
    }
    for (unsigned r = 0; r < repeats; r++) {
        [enc dispatchThreadgroups:MTLSizeMake(groups, batch, 1)
            threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    }
}

// Independent C reference for nano_range (src/metal/nano.m:971-1098).
static int ref_range(FakeEncoder *enc, const NanoRange *r) {
    unsigned barrier = 0;
    const Step *cur = r->start;
    const Step *stop = r->stop;
    const Step *nextFilter = r->filter;

    for (;;) {
        if (cur >= stop) {
            if (!nextFilter) return 1;
            cur = nextFilter;
            stop = r->filterEnd;
            nextFilter = NULL;
            continue;
        }
        const Step *s = cur++;
        if (!s->threads) continue;
        if (!s->parallel) barrier = r->scope;

        unsigned scoreGroups = 0;
        if (r->end <= 2048u) {
            if (s->pipeline == r->score) continue;
            if (s->skipShort && r->skipIndex) continue;
        } else if (s->pipeline == r->score) {
            scoreGroups = (r->end + 3u) / 4u;
        }

        size_t tapOffset = 0;
        if (r->paused && s->pipeline == r->tap) {
            if (r->end < r->paused) return 0;
            unsigned delta = r->end - r->paused;
            if (delta > BATCH || delta < r->width || s->n < 3u) return 0;
            tapOffset = (size_t)(delta - r->width) * 15360u * 2u;
        }

        unsigned repeats = 1u + (unsigned)(r->probe != 0u && s->category == r->probe);
        ref_dispatch(enc, s, r->width, scoreGroups, barrier, 0, tapOffset, repeats);
        barrier = 0;
    }
}

static int compare_logs(const FakeEncoder *a, const FakeEncoder *b, const char *ctx, int fatal) {
    if (a->count != b->count) {
        if (fatal) {
            fprintf(stderr, "COUNT MISMATCH (%s): ref=%zu asm=%zu\n", ctx, a->count, b->count);
            exit(1);
        }
        return 0;
    }
    for (size_t i = 0; i < a->count; i++) {
        if (memcmp(&a->events[i], &b->events[i], sizeof(Event)) != 0) {
            if (fatal) {
                const Event *ea = &a->events[i], *eb = &b->events[i];
                fprintf(stderr,
                        "EVENT MISMATCH (%s) at #%zu: ref(kind=%d scope=%lu obj=%p idx=%lu off=%lu "
                        "grid=%lux%lux%lu tpg=%lux%lux%lu) vs asm(kind=%d scope=%lu obj=%p idx=%lu "
                        "off=%lu grid=%lux%lux%lu tpg=%lux%lux%lu)\n",
                        ctx, i,
                        ea->kind, (unsigned long)ea->scope, ea->obj,
                        (unsigned long)ea->index, (unsigned long)ea->offset,
                        (unsigned long)ea->grid.width, (unsigned long)ea->grid.height, (unsigned long)ea->grid.depth,
                        (unsigned long)ea->tpg.width, (unsigned long)ea->tpg.height, (unsigned long)ea->tpg.depth,
                        eb->kind, (unsigned long)eb->scope, eb->obj,
                        (unsigned long)eb->index, (unsigned long)eb->offset,
                        (unsigned long)eb->grid.width, (unsigned long)eb->grid.height, (unsigned long)eb->grid.depth,
                        (unsigned long)eb->tpg.width, (unsigned long)eb->tpg.height, (unsigned long)eb->tpg.depth);
                exit(1);
            }
            return 0;
        }
    }
    return 1;
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint32_t next_u32(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 32);
}

static FakeObj *g_pipes[8];
static FakeObj *g_bufs[12];
static uint64_t g_dispatch_checks = 0;
static uint64_t g_range_checks = 0;
static uint64_t g_total_events = 0;

static Step make_step(id<MTLComputePipelineState> pipe, Grid grid, unsigned threads,
                      unsigned group, unsigned n, unsigned cat,
                      unsigned char skipShort, unsigned char parallel) {
    Step s;
    memset(&s, 0, sizeof(s));
    s.pipeline = pipe;
    s.category = cat;
    s.threads = threads;
    s.group = group;
    s.n = n;
    s.grid = grid;
    s.skipShort = skipShort;
    s.parallel = parallel;
    for (unsigned b = 0; b < 8; b++) {
        // Leave occasional nil buffers too; ASM and C must bind nil identically.
        FakeObj *obj = ((b + cat) % 7 == 0) ? nil : g_bufs[(b * 3 + cat) % 12];
        s.args[b].b = (id<MTLBuffer>)obj;
        s.args[b].off = (size_t)((b + 1) * 256u + (cat & 7u) * 16u);
        s.args[b].stride = (size_t)(4096u * (b + 1));
    }
    return s;
}

static void check_one_dispatch(FakeEncoder *eref, FakeEncoder *easm, const Step *s,
                               unsigned width, unsigned scoreGroups, unsigned scope,
                               size_t firstOff, size_t tapOff, unsigned repeats, const char *ctx) {
    Step copy = *s;
    [eref reset];
    [easm reset];
    ref_dispatch(eref, s, width, scoreGroups, scope, firstOff, tapOff, repeats);
    nano_dispatch((id<MTLComputeCommandEncoder>)easm, s, width, scoreGroups, scope, firstOff, tapOff, repeats);
    // Step must not be mutated by nano_dispatch.
    assert(memcmp(&copy, s, sizeof(Step)) == 0);
    // Verify ASM actually used ranged binding whenever n > 0 and never single setBuffer.
    assert(easm->singleBindCalls == 0);
    assert(easm->rangedBindCalls == (s->n > 0 ? 1u : 0u));
    compare_logs(eref, easm, ctx, 1);
    g_dispatch_checks++;
    g_total_events += easm->count;
}

static void check_one_range(FakeEncoder *eref, FakeEncoder *easm, const NanoRange *r, const char *ctx) {
    [eref reset];
    [easm reset];
    int ok_ref = ref_range(eref, r);
    int ok_asm = nano_range((id<MTLComputeCommandEncoder>)easm, r);
    if (ok_ref != ok_asm) {
        fprintf(stderr, "RET MISMATCH (%s): ref=%d asm=%d end=%u width=%u paused=%u\n",
                ctx, ok_ref, ok_asm, r->end, r->width, r->paused);
        exit(1);
    }
    compare_logs(eref, easm, ctx, 1);
    g_range_checks++;
    g_total_events += easm->count;
}

static void test_direct_dispatch(FakeEncoder *eref, FakeEncoder *easm) {
    const unsigned widths[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 51, 52, 63, 64, 128, 255, 256, 511, 512};
    const unsigned groups_cfg[][2] = {
        {256, 256}, {1024, 128}, {6144, 128}, {16384, 256}, {32768, 32}, {32, 32}, {1, 1}, {8192, 64}
    };

    // 1. Exhaustive sweep over all 8 Grid modes x all boundary widths x n=0..8
    for (unsigned g = 0; g <= EXPERT_ROWS; g++) {
        for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
            unsigned w = widths[wi];
            unsigned threads = groups_cfg[g][0];
            unsigned grp = groups_cfg[g][1];
            unsigned n = (unsigned)((g + wi) % 9); // 0..8
            Step s = make_step((id<MTLComputePipelineState>)g_pipes[g], (Grid)g, threads, grp, n, (unsigned)(g + 1), 0, 0);
            unsigned scoreGroups = (wi % 5 == 0) ? (512u + (unsigned)wi * 37u) : 0u;
            unsigned scope = (unsigned)(wi % 4); // 0, 1, 2, 3
            size_t firstOff = (wi % 3 == 0) ? ((size_t)1 << 33) + w * 12288u : 0;
            size_t tapOff = (n >= 3 && (wi % 2 == 0)) ? (size_t)(wi * 30720u) : 0;
            unsigned repeats = (wi % 4 == 0) ? 3u : (wi % 2 == 0) ? 2u : 1u;
            check_one_dispatch(eref, easm, &s, w, scoreGroups, scope, firstOff, tapOff, repeats, "direct_grid_sweep");
        }
    }

    // 2. Explicit n=0..8 with large 64-bit offsets and repeats 1..5
    for (unsigned n = 0; n <= 8; n++) {
        Step s = make_step((id<MTLComputePipelineState>)g_pipes[0], ROWS, 4096, 128, n, 7, 0, 1);
        for (unsigned b = 0; b < n; b++) s.args[b].off = ((size_t)b << 32) + 4096u * b;
        for (unsigned rep = 1; rep <= 5; rep++) {
            size_t fOff = 0x100000040ULL;
            size_t tOff = (n >= 3) ? 0x0000f0000ULL : 0;
            check_one_dispatch(eref, easm, &s, 4, 0, MTLBarrierScopeBuffers, fOff, tOff, rep, "direct_n_64bit");
        }
    }
}

typedef struct {
    uint8_t *base;
    size_t page;
    size_t rw_bytes;
    size_t total_bytes;
} GuardBuf;

static GuardBuf guard_alloc(size_t min_bytes) {
    size_t page = (size_t)getpagesize();
    size_t rw = ((min_bytes + page - 1) / page) * page;
    size_t total = rw + 2 * page;
    uint8_t *p = (uint8_t *)mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(p != MAP_FAILED);
    assert(mprotect(p, page, PROT_NONE) == 0);
    assert(mprotect(p + page + rw, page, PROT_NONE) == 0);
    return (GuardBuf){p, page, rw, total};
}

static void guard_free(GuardBuf g) {
    assert(munmap(g.base, g.total_bytes) == 0);
}

static Step *guard_steps_at_end(GuardBuf g, size_t n) {
    size_t bytes = n * sizeof(Step);
    assert(bytes <= g.rw_bytes);
    return (Step *)(g.base + g.page + g.rw_bytes - bytes);
}

static void test_nano_range_targeted(FakeEncoder *eref, FakeEncoder *easm) {
    id<MTLComputePipelineState> scoreP = (id<MTLComputePipelineState>)g_pipes[6];
    id<MTLComputePipelineState> tapP   = (id<MTLComputePipelineState>)g_pipes[7];
    id<MTLComputePipelineState> p0     = (id<MTLComputePipelineState>)g_pipes[0];
    id<MTLComputePipelineState> p1     = (id<MTLComputePipelineState>)g_pipes[1];
    id<MTLComputePipelineState> p2     = (id<MTLComputePipelineState>)g_pipes[2];

    GuardBuf gmain = guard_alloc(64 * sizeof(Step));
    GuardBuf gfilt = guard_alloc(16 * sizeof(Step));

    // 1. Empty ranges: empty main + NULL filter, empty main + empty filter, empty main + non-empty filter
    {
        Step *f = guard_steps_at_end(gfilt, 2);
        f[0] = make_step(p0, ONE, 256, 256, 3, 1, 0, 0);
        f[1] = make_step(p1, FOUR, 1024, 128, 4, 2, 0, 1);

        NanoRange r1 = {f, f, NULL, NULL, scoreP, tapP, 100, 1, MTLBarrierScopeBuffers, 1, 0, 0};
        check_one_range(eref, easm, &r1, "empty_both");

        NanoRange r2 = {f, f, f, f, scoreP, tapP, 100, 1, MTLBarrierScopeBuffers, 1, 0, 0};
        check_one_range(eref, easm, &r2, "empty_filter");

        NanoRange r3 = {f, f, f, f + 2, scoreP, tapP, 100, 1, MTLBarrierScopeBuffers, 1, 0, 0};
        check_one_range(eref, easm, &r3, "empty_main_with_filter");
    }

    // 2. Barrier carryover across: threads==0, score skip, skipShort skip, and stop->filter boundary
    {
        Step *m = guard_steps_at_end(gmain, 8);
        Step *f = guard_steps_at_end(gfilt, 3);
        m[0] = make_step(p0, ONE, 0, 256, 2, 1, 0, 0);        // threads==0, parallel==0 -> MUST NOT latch barrier!
        m[1] = make_step(p1, ROWS, 512, 128, 3, 2, 0, 1);     // parallel==1 -> NO barrier!
        m[2] = make_step(scoreP, ONE, 1024, 128, 4, 3, 0, 0); // non-parallel, elided at end<=2048 -> latches barrier!
        m[3] = make_step(p2, ONE, 0, 128, 1, 4, 0, 1);        // threads==0 -> skipped, barrier stays latched
        m[4] = make_step(p0, FOUR, 256, 256, 2, 5, 1, 1);     // skipShort=1, parallel=1 -> elided if skipIndex && end<=2048
        m[5] = make_step(p1, DENSE_TILES, 1024, 128, 5, 6, 0, 1); // parallel==1 -> consumes carried barrier!
        m[6] = make_step(p2, EXPERT_TILES, 2048, 128, 6, 7, 1, 0); // non-parallel skipShort -> carries into filter!
        m[7] = make_step(scoreP, ONE, 512, 128, 2, 8, 0, 0);  // non-parallel score -> carries into filter!

        f[0] = make_step(p0, DRAFT_TILES, 512, 128, 3, 9, 0, 1); // parallel==1 -> MUST receive carried barrier from m[6]/m[7]!
        f[1] = make_step(p1, ROUTE_ROWS, 1024, 128, 0, 10, 0, 0); // n==0, non-parallel
        f[2] = make_step(p2, EXPERT_ROWS, 8192, 128, 8, 0, 0, 1); // category==0 (must NOT repeat when probe==0!)

        const unsigned ends[] = {0, 1, 4, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 4096, 65536};
        for (size_t ei = 0; ei < sizeof(ends) / sizeof(ends[0]); ei++) {
            for (unsigned skipIdx = 0; skipIdx <= 1; skipIdx++) {
                for (unsigned scope = 0; scope <= 1; scope++) {
                    for (unsigned probe = 0; probe <= 10; probe += 5) {
                        for (unsigned useFilt = 0; useFilt <= 1; useFilt++) {
                            NanoRange r = {
                                m, m + 8,
                                useFilt ? f : NULL, useFilt ? f + 3 : NULL,
                                scoreP, tapP,
                                ends[ei], (ei & 1) ? 4u : 1u,
                                scope ? (unsigned)MTLBarrierScopeBuffers : 0u,
                                skipIdx, 0u, probe
                            };
                            check_one_range(eref, easm, &r, "barrier_skip_filter_matrix");
                        }
                    }
                }
            }
        }
    }

    // 3. Trailing elided non-parallel step at end of range must NOT emit a dangling barrier
    {
        Step *m = guard_steps_at_end(gmain, 2);
        m[0] = make_step(p0, ONE, 256, 256, 2, 1, 0, 1);
        m[1] = make_step(scoreP, ONE, 256, 256, 2, 2, 0, 0); // elided at end=2048
        NanoRange r = {m, m + 2, NULL, NULL, scoreP, tapP, 2048, 1, MTLBarrierScopeBuffers, 1, 0, 0};
        check_one_range(eref, easm, &r, "trailing_elided_no_dangling_barrier");
    }

    // 4. pausedAt: valid boundary cases + ALL invalid error cases (must return 0!)
    {
        Step *m = guard_steps_at_end(gmain, 4);
        Step *f = guard_steps_at_end(gfilt, 2);
        m[0] = make_step(p0, ONE, 256, 256, 1, 1, 0, 0);    // n=1, non-tap (must stay valid!)
        m[1] = make_step(tapP, ROWS, 256, 256, 3, 2, 0, 0); // tap, n=3
        m[2] = make_step(tapP, ROWS, 256, 256, 5, 3, 0, 1); // tap, n=5
        m[3] = make_step(p1, FOUR, 1024, 128, 4, 4, 0, 1);
        f[0] = make_step(tapP, ONE, 256, 256, 4, 5, 0, 1);  // tap inside filter!
        f[1] = make_step(p2, ONE, 256, 256, 2, 6, 0, 1);

        // Valid pausedAt cases (including delta == width -> tapOffset=0, delta == 512 -> max valid)
        struct { unsigned end, width, paused; } good_cases[] = {
            {100, 1, 0},     // paused=0 (disabled)
            {101, 1, 100},   // delta=1 == width -> tapOffset=0
            {104, 4, 100},   // delta=4 == width -> tapOffset=0
            {110, 4, 100},   // delta=10, tapOffset=6*30720
            {612, 1, 100},   // delta=512 (exact BATCH limit), width=1 -> 511*30720
            {612, 4, 100},   // delta=512, width=4 -> 508*30720
            {612, 512, 100}, // delta=512 == width -> tapOffset=0
            {2560, 8, 2048}, // long ctx + exact BATCH=512
        };
        for (size_t i = 0; i < sizeof(good_cases) / sizeof(good_cases[0]); i++) {
            NanoRange r = {
                m, m + 4, f, f + 2, scoreP, tapP,
                good_cases[i].end, good_cases[i].width, MTLBarrierScopeBuffers, 1,
                good_cases[i].paused, 2u
            };
            check_one_range(eref, easm, &r, "paused_valid");
        }

        // Invalid pausedAt cases: MUST return 0, and preceding step m[0] must match!
        struct { unsigned end, width, paused; } bad_cases[] = {
            {100, 1, 100},   // delta=0 < width=1
            {103, 4, 100},   // delta=3 < width=4
            {99,  1, 100},   // end < paused (underflow)
            {50,  4, 200},   // end << paused
            {613, 1, 100},   // delta=513 > BATCH(512)
            {613, 4, 100},   // delta=513 > BATCH(512)
            {2000, 1, 100},  // delta=1900 > BATCH(512)
        };
        for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
            NanoRange r = {
                m, m + 4, f, f + 2, scoreP, tapP,
                bad_cases[i].end, bad_cases[i].width, MTLBarrierScopeBuffers, 1,
                bad_cases[i].paused, 0u
            };
            check_one_range(eref, easm, &r, "paused_bad_range");
        }

        // Invalid tap n < 3 (n = 0, 1, 2) when paused > 0, vs valid when paused == 0!
        for (unsigned n = 0; n < 3; n++) {
            m[1] = make_step(tapP, ROWS, 256, 256, n, 2, 0, 0);
            NanoRange r_bad = {m, m + 4, NULL, NULL, scoreP, tapP, 110, 4, MTLBarrierScopeBuffers, 1, 100, 0};
            check_one_range(eref, easm, &r_bad, "paused_bad_n_lt_3");
            NanoRange r_ok  = {m, m + 4, NULL, NULL, scoreP, tapP, 110, 4, MTLBarrierScopeBuffers, 1, 0, 0};
            check_one_range(eref, easm, &r_ok, "unpaused_n_lt_3_ok");
        }
    }

    guard_free(gfilt);
    guard_free(gmain);
}

static void test_nano_range_fuzz(FakeEncoder *eref, FakeEncoder *easm) {
    id<MTLComputePipelineState> scoreP = (id<MTLComputePipelineState>)g_pipes[6];
    id<MTLComputePipelineState> tapP   = (id<MTLComputePipelineState>)g_pipes[7];
    GuardBuf gmain = guard_alloc(64 * sizeof(Step));
    GuardBuf gfilt = guard_alloc(16 * sizeof(Step));

    const unsigned widths[] = {1, 2, 4, 8, 15, 16, 31, 32, 48, 64, 128, 512};
    const unsigned groups[] = {1, 32, 64, 128, 256};

    for (unsigned trial = 0; trial < 500; trial++) {
        unsigned n_main = next_u32() % 25;
        unsigned n_filt = (next_u32() % 3 == 0) ? (next_u32() % 6) : 0;
        Step *m = guard_steps_at_end(gmain, n_main ? n_main : 1);
        Step *f = guard_steps_at_end(gfilt, n_filt ? n_filt : 1);

        for (unsigned i = 0; i < n_main; i++) {
            unsigned grp = groups[next_u32() % 5];
            unsigned mult = (next_u32() % 10 == 0) ? 0u : (1u + next_u32() % 32u) * 8u;
            unsigned n = next_u32() % 9;
            id<MTLComputePipelineState> pipe = (id<MTLComputePipelineState>)g_pipes[next_u32() % 8];
            m[i] = make_step(pipe, (Grid)(next_u32() % 8), mult * grp, grp, n,
                             next_u32() % 6, (unsigned char)(next_u32() % 2), (unsigned char)(next_u32() % 2));
        }
        for (unsigned i = 0; i < n_filt; i++) {
            unsigned grp = groups[next_u32() % 5];
            unsigned mult = (next_u32() % 12 == 0) ? 0u : (1u + next_u32() % 16u) * 8u;
            unsigned n = next_u32() % 9;
            id<MTLComputePipelineState> pipe = (id<MTLComputePipelineState>)g_pipes[next_u32() % 8];
            f[i] = make_step(pipe, (Grid)(next_u32() % 8), mult * grp, grp, n,
                             next_u32() % 6, (unsigned char)(next_u32() % 2), (unsigned char)(next_u32() % 2));
        }

        unsigned width = widths[next_u32() % (sizeof(widths) / sizeof(widths[0]))];
        unsigned end;
        switch (next_u32() % 4) {
            case 0: end = next_u32() % 2049u; break;
            case 1: end = 2048u + (next_u32() % 12u); break;
            default: end = 2049u + (next_u32() % 63000u); break;
        }
        unsigned paused = 0;
        if (next_u32() % 3 == 0) {
            unsigned mode = next_u32() % 4;
            if (mode == 0 && end >= width) {
                unsigned span = width + (next_u32() % (BATCH - width + 1u));
                paused = (end >= span) ? (end - span) : 0u;
            } else if (mode == 1) {
                paused = end + 1u; // underflow invalid
            } else if (mode == 2 && end > 600u) {
                paused = end - 513u; // > BATCH invalid
            } else {
                paused = end; // delta=0 < width invalid
            }
        }
        unsigned scope = (next_u32() % 2) ? (unsigned)MTLBarrierScopeBuffers : 0u;
        unsigned skipIdx = next_u32() % 2;
        unsigned probe = (next_u32() % 2) ? (next_u32() % 6) : 0u;

        NanoRange r = {
            m, m + n_main,
            (n_filt || (trial & 1)) ? f : NULL,
            (n_filt || (trial & 1)) ? f + n_filt : NULL,
            scoreP, tapP, end, width, scope, skipIdx, paused, probe
        };
        check_one_range(eref, easm, &r, "fuzz_range");
    }

    guard_free(gfilt);
    guard_free(gmain);
}

static void test_negative_control(FakeEncoder *eref, FakeEncoder *easm) {
    Step s = make_step((id<MTLComputePipelineState>)g_pipes[0], ROWS, 1024, 128, 4, 3, 0, 0);
    [eref reset];
    [easm reset];
    ref_dispatch(eref, &s, 4, 0, MTLBarrierScopeBuffers, 128, 30720, 2);
    nano_dispatch((id<MTLComputeCommandEncoder>)easm, &s, 4, 0, MTLBarrierScopeBuffers, 128, 30720, 2);
    assert(compare_logs(eref, easm, "neg_base", 0) == 1);

    // 1. Perturb barrier scope
    easm->events[0].scope ^= 1;
    assert(compare_logs(eref, easm, "neg_barrier", 0) == 0);
    easm->events[0].scope ^= 1;

    // 2. Perturb pipeline
    const void *orig_pipe = easm->events[1].obj;
    easm->events[1].obj = (__bridge const void *)g_pipes[1];
    assert(compare_logs(eref, easm, "neg_pipe", 0) == 0);
    easm->events[1].obj = orig_pipe;

    // 3. Perturb binding offset
    easm->events[4].offset += 1;
    assert(compare_logs(eref, easm, "neg_off", 0) == 0);
    easm->events[4].offset -= 1;

    // 4. Perturb grid height
    easm->events[easm->count - 1].grid.height += 1;
    assert(compare_logs(eref, easm, "neg_grid", 0) == 0);
    easm->events[easm->count - 1].grid.height -= 1;

    // 5. Perturb repeat count
    easm->count -= 1;
    assert(compare_logs(eref, easm, "neg_count", 0) == 0);
    easm->count += 1;

    assert(compare_logs(eref, easm, "neg_restored", 0) == 1);
}

int main(void) {
    @autoreleasepool {
        for (unsigned i = 0; i < 8; i++) g_pipes[i] = [FakeObj withTag:100 + i];
        for (unsigned i = 0; i < 12; i++) g_bufs[i] = [FakeObj withTag:200 + i];

        FakeEncoder *eref = [[FakeEncoder alloc] init];
        FakeEncoder *easm = [[FakeEncoder alloc] init];

        test_direct_dispatch(eref, easm);
        test_nano_range_targeted(eref, easm);
        test_nano_range_fuzz(eref, easm);
        test_negative_control(eref, easm);

        printf("nano_dispatch direct: %llu checks passed, 0 mismatches\n",
               (unsigned long long)g_dispatch_checks);
        printf("nano_range differential: %llu checks passed, 0 mismatches (guard pages clean)\n",
               (unsigned long long)g_range_checks);
        printf("total recorded encoder events verified: %llu\n",
               (unsigned long long)g_total_events);
        printf("negative control: ok (5/5 perturbations caught)\n");

        [eref release];
        [easm release];
        for (unsigned i = 0; i < 8; i++) [g_pipes[i] release];
        for (unsigned i = 0; i < 12; i++) [g_bufs[i] release];
    }
    return 0;
}
