// CPU-only differential, lifecycle, failure, guard-page, and ABI test for
// nano_tree_run (src/aarch64/nano_tree.S) against treeCycle/runTree semantics
// from src/metal/nano.m:1239-1333, 1732-1804. Zero Metal/GPU calls.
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
#define VERIFY 4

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

_Static_assert(sizeof(Ref) == 24 && sizeof(Step) == 224 &&
               sizeof(NanoRange) == 72 &&
               offsetof(NanoRange, end) == 48 &&
               offsetof(NanoRange, probe) == 68 &&
               MTLDispatchTypeSerial == 0 &&
               MTLDispatchTypeConcurrent == 1 &&
               MTLCommandBufferStatusCompleted == 4 &&
               BATCH == 512 && VERIFY == 4,
               "ARM64 tree / range ABI mismatch");

extern int nano_tree_run(id<MTLCommandQueue>, NanoRange *, unsigned pos,
                         unsigned cycles, unsigned flags);

// Pure-CPU stand-in objects for pipelines and buffers.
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
    const void *obj;
    NSUInteger index;
    NSUInteger offset;
    MTLSize grid;
    MTLSize tpg;
} Event;

@class FakeCommandBuffer;
@class FakeQueue;

@interface FakeEncoder : NSObject {
@public
    FakeCommandBuffer *owner;
    MTLDispatchType dispatchType;
    int ended;
    Event *events;
    size_t count;
    size_t cap;
}
- (instancetype)initWithOwner:(FakeCommandBuffer *)cmd dispatchType:(MTLDispatchType)dt;
@end

@implementation FakeEncoder
- (instancetype)initWithOwner:(FakeCommandBuffer *)cmd dispatchType:(MTLDispatchType)dt {
    self = [super init];
    if (self) {
        owner = cmd;
        dispatchType = dt;
        ended = 0;
        cap = 64;
        events = (Event *)calloc(cap, sizeof(Event));
        assert(events != NULL);
    }
    return self;
}
- (void)dealloc {
    free(events);
    [super dealloc];
}
- (void)pushEvent:(Event)ev {
    assert(!ended);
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
    assert(!ended && range.location == 0 && range.length <= 8);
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
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)tpg {
    Event ev = {0};
    ev.kind = EV_DISPATCH;
    ev.grid = grid;
    ev.tpg = tpg;
    [self pushEvent:ev];
}
- (void)endEncoding {
    assert(!ended);
    ended = 1;
}
@end

@interface FakeCommandBuffer : NSObject {
@public
    FakeQueue *queue;
    unsigned createIdx;
    int commitSeq;
    int waitSeq;
    int statusSeq;
    MTLCommandBufferStatus mockStatus;
    NSMutableArray<FakeEncoder *> *encoders;
}
- (instancetype)initWithQueue:(FakeQueue *)q index:(unsigned)idx status:(MTLCommandBufferStatus)st;
@end

@interface FakeQueue : NSObject {
@public
    NSMutableArray<FakeCommandBuffer *> *created;
    NSMutableArray<FakeCommandBuffer *> *committed;
    NSMutableArray<FakeCommandBuffer *> *waited;
    int commitCounter;
    int waitCounter;
    int statusCounter;
    int failCmdAt;           // -1 = never; >=0 returns nil on that 0-based cmd creation
    int failEncAt;           // -1 = never; >=0 returns nil on that 0-based encoder creation
    int encCreateCount;
    MTLCommandBufferStatus statuses[8];
}
- (void)reset;
@end

@implementation FakeCommandBuffer
- (instancetype)initWithQueue:(FakeQueue *)q index:(unsigned)idx status:(MTLCommandBufferStatus)st {
    self = [super init];
    if (self) {
        queue = q;
        createIdx = idx;
        commitSeq = -1;
        waitSeq = -1;
        statusSeq = -1;
        mockStatus = st;
        encoders = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc {
    [encoders release];
    [super dealloc];
}
- (id<MTLComputeCommandEncoder>)newEncoderWithType:(MTLDispatchType)dt {
    // Previous encoder on this command buffer MUST already be ended before opening a new one.
    assert(commitSeq < 0);
    if (encoders.count > 0) {
        assert(encoders.lastObject->ended == 1);
    }
    int cur = queue->encCreateCount++;
    if (queue->failEncAt == cur) return nil;
    FakeEncoder *e = [[[FakeEncoder alloc] initWithOwner:self dispatchType:dt] autorelease];
    [encoders addObject:e];
    return (id<MTLComputeCommandEncoder>)e;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self newEncoderWithType:MTLDispatchTypeSerial];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)dt {
    assert(dt == MTLDispatchTypeSerial || dt == MTLDispatchTypeConcurrent);
    return [self newEncoderWithType:dt];
}
- (void)commit {
    assert(commitSeq < 0);
    // Every encoder on this command buffer MUST be ended before commit.
    for (FakeEncoder *e in encoders) assert(e->ended == 1);
    commitSeq = queue->commitCounter++;
    [queue->committed addObject:self];
}
- (void)waitUntilCompleted {
    assert(commitSeq >= 0);
    waitSeq = queue->waitCounter++;
    [queue->waited addObject:self];
}
- (MTLCommandBufferStatus)status {
    // status() must be inspected only after waitUntilCompleted.
    assert(waitSeq >= 0);
    statusSeq = queue->statusCounter++;
    return mockStatus;
}
@end

@implementation FakeQueue
- (instancetype)init {
    self = [super init];
    if (self) {
        created = [[NSMutableArray alloc] init];
        committed = [[NSMutableArray alloc] init];
        waited = [[NSMutableArray alloc] init];
        [self reset];
    }
    return self;
}
- (void)dealloc {
    [created release];
    [committed release];
    [waited release];
    [super dealloc];
}
- (void)reset {
    [created removeAllObjects];
    [committed removeAllObjects];
    [waited removeAllObjects];
    commitCounter = 0;
    waitCounter = 0;
    statusCounter = 0;
    failCmdAt = -1;
    failEncAt = -1;
    encCreateCount = 0;
    for (int i = 0; i < 8; i++) statuses[i] = MTLCommandBufferStatusCompleted;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
    unsigned idx = (unsigned)created.count;
    if (failCmdAt == (int)idx) return nil;
    MTLCommandBufferStatus st = idx < 8 ? statuses[idx] : MTLCommandBufferStatusCompleted;
    FakeCommandBuffer *cb = [[[FakeCommandBuffer alloc] initWithQueue:self index:idx status:st] autorelease];
    [created addObject:cb];
    return (id<MTLCommandBuffer>)cb;
}
@end

// Independent C reference for nano_range + treeCycle/runTree semantics (src/metal/nano.m).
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

        if (barrier) {
            [enc memoryBarrierWithScope:(MTLBarrierScope)barrier];
            barrier = 0;
        }
        [enc setComputePipelineState:s->pipeline];
        for (unsigned b = 0; b < s->n; b++) {
            size_t off = s->args[b].off;
            if (b == 2) off += tapOffset;
            [enc setBuffer:s->args[b].b offset:off atIndex:b];
        }
        unsigned group = s->group;
        unsigned groups = s->threads / group;
        if (scoreGroups) groups = scoreGroups;
        unsigned batch = 1;
        switch (s->grid) {
            case ONE: break;
            case ROWS: batch = r->width; break;
            case DENSE_TILES: batch = (r->width + 31u) / 32u; break;
            case EXPERT_TILES: {
                unsigned m = 10u * r->width;
                batch = (m < 512u ? m : 512u) + m / 16u;
                break;
            }
            case DRAFT_TILES: batch = (r->width + 15u) / 16u; break;
            case FOUR: batch = 4; break;
            case ROUTE_ROWS: group = 10u * r->width; break;
            case EXPERT_ROWS: groups = (groups / 8u) * r->width; break;
        }
        unsigned repeats = 1u + (unsigned)(r->probe != 0u && s->category == r->probe);
        for (unsigned k = 0; k < repeats; k++) {
            [enc dispatchThreadgroups:MTLSizeMake(groups, batch, 1)
                threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        }
    }
}

// Faithful treeCycle + runTree C reference matching src/metal/nano.m:1239-1333, 1774-1804.
// Note: when earlyDraft=1, C creates `mainCmd` before `earlyCmd`, whereas ASM creates
// `earlyCmd` first and skips the empty serial encoder on `mainCmd` when waves=1.
// Both commit the exact same command buffers in the exact same order with identical
// non-empty encoder streams!
static int ref_tree_run(FakeQueue *queue, NanoRange ranges[7], unsigned pos,
                        unsigned cycles, unsigned flags) {
    if (cycles < 1 || cycles > 2) return 0;
    int earlyDraft = (flags & 1u) != 0;
    int waves      = (flags & 2u) != 0;
    int overlap    = (flags & 4u) != 0;

    FakeCommandBuffer *earlyCmds[2] = {nil, nil};
    unsigned earlyCount = 0;
    FakeCommandBuffer *mainCmds[2] = {nil, nil};

    for (unsigned c = 0; c < cycles; c++) {
        unsigned bound = pos + (c + 1u) * VERIFY;
        for (unsigned i = 0; i < 7; i++) ranges[i].end = bound;

        FakeCommandBuffer *cmd = (FakeCommandBuffer *)[queue commandBufferWithUnretainedReferences];
        if (!cmd) return 0;
        FakeEncoder *enc = (FakeEncoder *)[cmd computeCommandEncoder];
        if (!enc) return 0;

        if (earlyDraft) {
            FakeCommandBuffer *ecmd = (FakeCommandBuffer *)[queue commandBufferWithUnretainedReferences];
            if (!ecmd) return 0;
            FakeEncoder *first = (FakeEncoder *)[ecmd computeCommandEncoder];
            if (!first) return 0;
            if (!ref_range(first, &ranges[0])) return 0;
            if (!ref_range(first, &ranges[1])) return 0;
            [first endEncoding];
            earlyCmds[earlyCount++] = ecmd;
            [ecmd commit];
        } else {
            if (!ref_range(enc, &ranges[0])) return 0;
            if (!ref_range(enc, &ranges[1])) return 0;
        }

        if (waves) {
            [enc endEncoding];
            enc = (FakeEncoder *)[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return 0;
        }
        if (!ref_range(enc, &ranges[2])) return 0;
        if (waves) {
            [enc endEncoding];
            enc = (FakeEncoder *)[cmd computeCommandEncoder];
            if (!enc) return 0;
        }
        if (!ref_range(enc, &ranges[3])) return 0;
        if (overlap) {
            [enc endEncoding];
            enc = (FakeEncoder *)[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) return 0;
        }
        if (!ref_range(enc, &ranges[4])) return 0;
        if (overlap) {
            [enc endEncoding];
            enc = (FakeEncoder *)[cmd computeCommandEncoder];
            if (!enc) return 0;
        }
        if (!ref_range(enc, &ranges[5])) return 0;
        if (!ref_range(enc, &ranges[6])) return 0;
        [enc endEncoding];

        mainCmds[c] = cmd;
        [cmd commit];
    }

    // Wait on newest main command first, then check every committed command status.
    [mainCmds[cycles - 1] waitUntilCompleted];
    for (unsigned j = 0; j < earlyCount; j++) {
        [earlyCmds[j] waitUntilCompleted];
        if ([earlyCmds[j] status] != MTLCommandBufferStatusCompleted) return 0;
    }
    for (unsigned j = 0; j < cycles; j++) {
        if (j < cycles - 1) [mainCmds[j] waitUntilCompleted];
        if ([mainCmds[j] status] != MTLCommandBufferStatusCompleted) return 0;
    }
    return 1;
}

// Compare committed command-buffer streams between C treeCycle and ASM nano_tree_run.
// Compares in COMMIT order:
//   - exact number of committed command buffers
//   - on each committed command buffer, exact ordered sequence of non-empty encoders
//     (exact MTLDispatchType Serial vs Concurrent, and byte-identical Event streams)
//   - plus asserts ASM never leaves any empty encoder and never commits out of order.
static int compare_committed_streams(FakeQueue *qref, FakeQueue *qasm, const char *ctx, int fatal) {
    if (qref->committed.count != qasm->committed.count) {
        if (fatal) {
            fprintf(stderr, "CMD COUNT MISMATCH (%s): ref=%lu asm=%lu\n",
                    ctx, (unsigned long)qref->committed.count, (unsigned long)qasm->committed.count);
            exit(1);
        }
        return 0;
    }
    for (NSUInteger ci = 0; ci < qref->committed.count; ci++) {
        FakeCommandBuffer *cr = qref->committed[ci];
        FakeCommandBuffer *ca = qasm->committed[ci];

        // Collect non-empty encoders (C creates an empty serial encoder on mainCmd when earlyDraft && waves).
        NSMutableArray<FakeEncoder *> *er = [NSMutableArray array];
        NSMutableArray<FakeEncoder *> *ea = [NSMutableArray array];
        for (FakeEncoder *e in cr->encoders) {
            assert(e->ended == 1);
            if (e->count > 0) [er addObject:e];
        }
        for (FakeEncoder *e in ca->encoders) {
            assert(e->ended == 1);
            if (e->count > 0) [ea addObject:e];
        }
        if (er.count != ea.count) {
            if (fatal) {
                fprintf(stderr, "ENC COUNT MISMATCH (%s) cmd#%lu: ref=%lu asm=%lu\n",
                        ctx, (unsigned long)ci, (unsigned long)er.count, (unsigned long)ea.count);
                exit(1);
            }
            return 0;
        }
        for (NSUInteger ei = 0; ei < er.count; ei++) {
            FakeEncoder *a = er[ei];
            FakeEncoder *b = ea[ei];
            if (a->dispatchType != b->dispatchType) {
                if (fatal) {
                    fprintf(stderr, "ENC TYPE MISMATCH (%s) cmd#%lu enc#%lu: ref=%lu asm=%lu\n",
                            ctx, (unsigned long)ci, (unsigned long)ei,
                            (unsigned long)a->dispatchType, (unsigned long)b->dispatchType);
                    exit(1);
                }
                return 0;
            }
            if (a->count != b->count) {
                if (fatal) {
                    fprintf(stderr, "EVENT COUNT MISMATCH (%s) cmd#%lu enc#%lu: ref=%zu asm=%zu\n",
                            ctx, (unsigned long)ci, (unsigned long)ei, a->count, b->count);
                    exit(1);
                }
                return 0;
            }
            for (size_t k = 0; k < a->count; k++) {
                if (memcmp(&a->events[k], &b->events[k], sizeof(Event)) != 0) {
                    if (fatal) {
                        fprintf(stderr, "EVENT MISMATCH (%s) cmd#%lu enc#%lu ev#%zu\n",
                                ctx, (unsigned long)ci, (unsigned long)ei, k);
                        exit(1);
                    }
                    return 0;
                }
            }
        }
    }
    return 1;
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
static void guard_free(GuardBuf g) { assert(munmap(g.base, g.total_bytes) == 0); }
static void *guard_at_end(GuardBuf g, size_t bytes) {
    assert(bytes <= g.rw_bytes);
    return g.base + g.page + g.rw_bytes - bytes;
}
static void *guard_at_start(GuardBuf g) { return g.base + g.page; }

static FakeObj *g_pipes[10];
static FakeObj *g_bufs[12];
static uint64_t g_stream_checks = 0;
static uint64_t g_failure_checks = 0;
static uint64_t g_abi_checks = 0;
static uint64_t g_total_cmds = 0;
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
        s.args[b].b = (id<MTLBuffer>)g_bufs[(b + cat) % 12];
        s.args[b].off = (size_t)((b + 1) * 128u + cat * 16u);
        s.args[b].stride = 4096u;
    }
    return s;
}

typedef struct {
    GuardBuf g_steps[7];
    GuardBuf g_filt;
    Step *steps[7];
    unsigned step_n[7];
    Step *filt;
    unsigned filt_n;
} TreeFixture;

static void fixture_init(TreeFixture *fx) {
    id<MTLComputePipelineState> scoreP = (id<MTLComputePipelineState>)g_pipes[8];
    id<MTLComputePipelineState> tapP   = (id<MTLComputePipelineState>)g_pipes[9];

    // 7 distinct ranges mirroring planTreeRanges():
    //   0: proposal (width=16)
    //   1: expandTree (width=1)
    //   2: verify (width=4, has score, skipShort, wave barriers, replacement filter head!)
    //   3: drawTree (width=1)
    //   4: commitTree (width=1, concurrent when overlap=1)
    //   5: contextGraph (width=4, has tap)
    //   6: advanceTree (width=1)
    unsigned counts[7] = {2, 2, 5, 2, 3, 2, 1};
    for (unsigned i = 0; i < 7; i++) {
        fx->step_n[i] = counts[i];
        fx->g_steps[i] = guard_alloc(counts[i] * sizeof(Step));
        fx->steps[i] = (Step *)guard_at_end(fx->g_steps[i], counts[i] * sizeof(Step));
    }
    fx->filt_n = 2;
    fx->g_filt = guard_alloc(fx->filt_n * sizeof(Step));
    fx->filt = (Step *)guard_at_end(fx->g_filt, fx->filt_n * sizeof(Step));

    // Range 0: proposal
    fx->steps[0][0] = make_step((id<MTLComputePipelineState>)g_pipes[0], DRAFT_TILES, 1024, 128, 4, 1, 0, 0);
    fx->steps[0][1] = make_step((id<MTLComputePipelineState>)g_pipes[1], ROWS, 512, 128, 3, 2, 0, 0);
    // Range 1: expandTree
    fx->steps[1][0] = make_step((id<MTLComputePipelineState>)g_pipes[2], ONE, 256, 256, 2, 3, 0, 0);
    fx->steps[1][1] = make_step((id<MTLComputePipelineState>)g_pipes[3], FOUR, 32, 32, 7, 4, 0, 0);
    // Range 2: verify (includes threads=0 placeholder, skipShort, score, wave parallel/serial, filter head)
    fx->steps[2][0] = make_step((id<MTLComputePipelineState>)g_pipes[4], ONE, 0, 128, 2, 5, 0, 0);        // skipped threads==0
    fx->steps[2][1] = make_step((id<MTLComputePipelineState>)g_pipes[5], DENSE_TILES, 2048, 128, 5, 6, 1, 0); // skipShort + non-parallel
    fx->steps[2][2] = make_step(scoreP, ONE, 512, 128, 4, 7, 0, 0);                                       // score + non-parallel
    fx->steps[2][3] = make_step((id<MTLComputePipelineState>)g_pipes[6], EXPERT_TILES, 1024, 128, 6, 8, 0, 1); // parallel (gets carried barrier!)
    fx->steps[2][4] = make_step((id<MTLComputePipelineState>)g_pipes[7], EXPERT_ROWS, 8192, 128, 3, 9, 0, 0);
    // Filter head for verify
    fx->filt[0] = make_step((id<MTLComputePipelineState>)g_pipes[1], ROWS, 1024, 128, 4, 10, 0, 1);
    fx->filt[1] = make_step((id<MTLComputePipelineState>)g_pipes[2], ONE, 256, 256, 3, 11, 0, 0);
    // Range 3: drawTree
    fx->steps[3][0] = make_step((id<MTLComputePipelineState>)g_pipes[3], ONE, 262144, 256, 2, 12, 0, 0);
    fx->steps[3][1] = make_step((id<MTLComputePipelineState>)g_pipes[4], ONE, 1, 1, 2, 13, 0, 0);
    // Range 4: commitTree
    fx->steps[4][0] = make_step((id<MTLComputePipelineState>)g_pipes[5], ONE, 1024, 128, 4, 14, 0, 1);
    fx->steps[4][1] = make_step((id<MTLComputePipelineState>)g_pipes[6], ONE, 2048, 128, 4, 15, 0, 1);
    fx->steps[4][2] = make_step((id<MTLComputePipelineState>)g_pipes[7], ROUTE_ROWS, 1024, 128, 2, 16, 0, 1);
    // Range 5: contextGraph (includes tap)
    fx->steps[5][0] = make_step(tapP, ROWS, 256, 256, 4, 17, 0, 0);
    fx->steps[5][1] = make_step((id<MTLComputePipelineState>)g_pipes[0], ROWS, 1024, 128, 5, 18, 0, 0);
    // Range 6: advanceTree
    fx->steps[6][0] = make_step((id<MTLComputePipelineState>)g_pipes[1], ONE, 1, 1, 2, 19, 0, 0);
}

static void fixture_free(TreeFixture *fx) {
    for (unsigned i = 0; i < 7; i++) guard_free(fx->g_steps[i]);
    guard_free(fx->g_filt);
}

static void fill_ranges(NanoRange out[7], const TreeFixture *fx, unsigned flags,
                        unsigned skipIndex, int useFilter, unsigned probe) {
    id<MTLComputePipelineState> scoreP = (id<MTLComputePipelineState>)g_pipes[8];
    id<MTLComputePipelineState> tapP   = (id<MTLComputePipelineState>)g_pipes[9];
    const unsigned widths[7] = {16, 1, VERIFY, 1, 1, VERIFY, 1};
    int waves = (flags & 2u) != 0;
    for (unsigned i = 0; i < 7; i++) {
        int hasF = (i == 2 && useFilter);
        out[i] = (NanoRange){
            fx->steps[i],
            fx->steps[i] + fx->step_n[i] - (hasF ? 1u : 0u),
            hasF ? fx->filt : NULL,
            hasF ? fx->filt + fx->filt_n : NULL,
            scoreP,
            tapP,
            0u,
            widths[i],
            (i == 2 && waves) ? (unsigned)MTLBarrierScopeBuffers : 0u,
            skipIndex,
            0u,
            probe,
        };
    }
}

static void test_all_flags_and_cycles(const TreeFixture *fx) {
    FakeQueue *qref = [[FakeQueue alloc] init];
    FakeQueue *qasm = [[FakeQueue alloc] init];

    GuardBuf gr_end   = guard_alloc(7 * sizeof(NanoRange));
    GuardBuf gr_start = guard_alloc(7 * sizeof(NanoRange));

    // Positions: short ctx (100), exact 2048 boundary crossing (2044: cycle1=2048 short, cycle2=2052 long!), long ctx (4096).
    const unsigned positions[] = {0, 100, 2044, 2048, 4096};

    for (unsigned flags = 0; flags < 8; flags++) {
        for (unsigned cycles = 1; cycles <= 2; cycles++) {
            for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); pi++) {
                for (unsigned skipIdx = 0; skipIdx <= 1; skipIdx++) {
                    for (int useFilt = 0; useFilt <= 1; useFilt++) {
                        unsigned pos = positions[pi];
                        unsigned probe = ((flags + cycles + (unsigned)pi) % 3 == 0) ? 8u : 0u;

                        NanoRange ref_r[7];
                        // Alternate guarding ranges[7] at end vs start of RW page!
                        NanoRange *asm_r = (NanoRange *)(((flags + pi) & 1)
                            ? guard_at_end(gr_end, 7 * sizeof(NanoRange))
                            : guard_at_start(gr_start));
                        fill_ranges(ref_r, fx, flags, skipIdx, useFilt, probe);
                        fill_ranges(asm_r, fx, flags, skipIdx, useFilt, probe);

                        [qref reset];
                        [qasm reset];

                        int ok_ref = ref_tree_run(qref, ref_r, pos, cycles, flags);
                        int ok_asm = nano_tree_run((id<MTLCommandQueue>)qasm, asm_r, pos, cycles, flags);
                        assert(ok_ref == 1 && ok_asm == 1);

                        // 1. Committed command count & creation order in ASM:
                        unsigned exp_cmds = cycles * ((flags & 1u) ? 2u : 1u);
                        assert(qasm->created.count == exp_cmds);
                        assert(qasm->committed.count == exp_cmds);
                        // In ASM, early command is created AND committed first -> createIdx == commitSeq!
                        for (unsigned k = 0; k < exp_cmds; k++) {
                            FakeCommandBuffer *cb = qasm->committed[k];
                            assert(cb->createIdx == k && cb->commitSeq == (int)k);
                            // Every ASM encoder must be non-empty and ended.
                            for (FakeEncoder *e in cb->encoders) {
                                assert(e->ended == 1 && e->count > 0);
                            }
                        }

                        // 2. ASM waits newest-first across ALL committed commands and inspects every status.
                        assert(qasm->waited.count == exp_cmds);
                        for (unsigned k = 0; k < exp_cmds; k++) {
                            FakeCommandBuffer *w = qasm->waited[k];
                            assert(w == qasm->committed[exp_cmds - 1u - k]);
                            assert(w->waitSeq == (int)k && w->statusSeq == (int)k);
                        }

                        // 3. ranges[0..6].end updated to pos + cycles * 4.
                        for (unsigned i = 0; i < 7; i++) {
                            assert(asm_r[i].end == pos + cycles * VERIFY);
                            assert(asm_r[i].end == ref_r[i].end);
                        }

                        // 4. Exact committed command / encoder / event stream match against C treeCycle!
                        char ctx[128];
                        snprintf(ctx, sizeof(ctx), "flags=%u cycles=%u pos=%u skip=%u filt=%d",
                                 flags, cycles, pos, skipIdx, useFilt);
                        compare_committed_streams(qref, qasm, ctx, 1);

                        g_stream_checks++;
                        g_total_cmds += exp_cmds;
                        for (FakeCommandBuffer *cb in qasm->committed)
                            for (FakeEncoder *e in cb->encoders)
                                g_total_events += e->count;
                    }
                }
            }
        }
    }

    guard_free(gr_start);
    guard_free(gr_end);
    [qref release];
    [qasm release];
}

static void test_failures_and_status(const TreeFixture *fx) {
    FakeQueue *q = [[FakeQueue alloc] init];
    GuardBuf gr = guard_alloc(7 * sizeof(NanoRange));
    NanoRange *ranges = (NanoRange *)guard_at_end(gr, 7 * sizeof(NanoRange));

    // 1. Invalid cycles: 0, 3, 4, 0xffffffff -> MUST return 0 with ZERO ObjC calls
    const unsigned bad_cycles[] = {0u, 3u, 4u, 100u, 0xffffffffu};
    for (size_t i = 0; i < sizeof(bad_cycles) / sizeof(bad_cycles[0]); i++) {
        fill_ranges(ranges, fx, 7, 1, 1, 0);
        [q reset];
        int ok = nano_tree_run((id<MTLCommandQueue>)q, ranges, 100, bad_cycles[i], 7);
        assert(ok == 0 && q->created.count == 0 && q->committed.count == 0);
        g_failure_checks++;
    }

    // 2. Command buffer status failures on EVERY slot of EVERY (flags, cycles) configuration!
    const MTLCommandBufferStatus bad_statuses[] = {
        MTLCommandBufferStatusNotEnqueued, // 0
        MTLCommandBufferStatusEnqueued,    // 1
        MTLCommandBufferStatusCommitted,   // 2
        MTLCommandBufferStatusScheduled,   // 3
        MTLCommandBufferStatusError,       // 5
    };
    for (unsigned flags = 0; flags < 8; flags++) {
        for (unsigned cycles = 1; cycles <= 2; cycles++) {
            unsigned ncmds = cycles * ((flags & 1u) ? 2u : 1u);
            for (unsigned bad_idx = 0; bad_idx < ncmds; bad_idx++) {
                for (size_t si = 0; si < sizeof(bad_statuses) / sizeof(bad_statuses[0]); si++) {
                    fill_ranges(ranges, fx, flags, 1, 1, 0);
                    [q reset];
                    q->statuses[bad_idx] = bad_statuses[si];
                    int ok = nano_tree_run((id<MTLCommandQueue>)q, ranges, 2044, cycles, flags);
                    assert(ok == 0);
                    assert(q->committed.count == ncmds);
                    // Wait order is newest-first: failure at bad_idx stops right after checking bad_idx!
                    assert(q->waited.count == (NSUInteger)(ncmds - bad_idx));
                    assert(q->waited.lastObject == q->committed[bad_idx]);
                    g_failure_checks++;
                }
            }
        }
    }

    // 3. nil commandBufferWithUnretainedReferences on every possible slot (0..3)
    for (unsigned flags = 0; flags < 8; flags += 3) {
        unsigned ncmds = 2u * ((flags & 1u) ? 2u : 1u);
        for (int fail_at = 0; fail_at < (int)ncmds; fail_at++) {
            fill_ranges(ranges, fx, flags, 1, 1, 0);
            [q reset];
            q->failCmdAt = fail_at;
            int ok = nano_tree_run((id<MTLCommandQueue>)q, ranges, 100, 2, flags);
            assert(ok == 0);
            assert(q->created.count == (NSUInteger)fail_at);
            g_failure_checks++;
        }
    }

    // 4. nil computeCommandEncoder / computeCommandEncoderWithDispatchType: on EVERY encoder slot
    for (unsigned flags = 0; flags < 8; flags++) {
        // First measure total encoder count in a clean 2-cycle run
        fill_ranges(ranges, fx, flags, 1, 1, 0);
        [q reset];
        assert(nano_tree_run((id<MTLCommandQueue>)q, ranges, 100, 2, flags) == 1);
        int total_encs = q->encCreateCount;
        assert(total_encs >= 2);
        for (int fail_enc = 0; fail_enc < total_encs; fail_enc++) {
            fill_ranges(ranges, fx, flags, 1, 1, 0);
            [q reset];
            q->failEncAt = fail_enc;
            int ok = nano_tree_run((id<MTLCommandQueue>)q, ranges, 100, 2, flags);
            assert(ok == 0);
            g_failure_checks++;
        }
    }

    // 5. _nano_range returning 0 (bad paused tap in range 5, cycle 1 vs cycle 2)
    for (unsigned flags = 0; flags < 8; flags += 2) {
        fill_ranges(ranges, fx, flags, 1, 1, 0);
        // Set paused=100 at pos=600 -> cycle 1 end=604 (delta=504 <= 512 ok!), cycle 2 end=608 (delta=508 ok),
        // vs paused=100 at pos=608 -> cycle 1 end=612 (delta=512 ok!), cycle 2 end=616 (delta=516 > 512 -> FAIL!).
        ranges[5].paused = 100;
        [q reset];
        assert(nano_tree_run((id<MTLCommandQueue>)q, ranges, 608, 1, flags) == 1);
        [q reset];
        assert(nano_tree_run((id<MTLCommandQueue>)q, ranges, 608, 2, flags) == 0);
        // Immediate fail on cycle 1 (end=104 < paused=200)
        ranges[5].paused = 200;
        [q reset];
        assert(nano_tree_run((id<MTLCommandQueue>)q, ranges, 100, 1, flags) == 0);
        g_failure_checks += 3;
    }

    guard_free(gr);
    [q release];
}

// Verify AAPCS64 callee-saved registers (x19..x28, d8..d15, sp) + dirty upper 32 bits in x2/x3/x4
// on BOTH success and failure paths of nano_tree_run.
static void test_abi_preservation(const TreeFixture *fx) {
    FakeQueue *q = [[FakeQueue alloc] init];
    NanoRange ranges[7];

    struct { unsigned pos, cycles, flags; int failStatus; int expRet; } cases[] = {
        {100,  1, 0, 0, 1},
        {2044, 2, 7, 0, 1},
        {2044, 2, 3, 1, 0}, // status failure path
        {100,  0, 7, 0, 0}, // invalid cycles fast-fail path
        {100,  3, 5, 0, 0}, // invalid cycles > 2 fast-fail path
    };

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        fill_ranges(ranges, fx, cases[i].flags, 1, 1, 0);
        [q reset];
        if (cases[i].failStatus) q->statuses[0] = MTLCommandBufferStatusError;

        register uint64_t r0 __asm__("x0") = (uint64_t)(uintptr_t)q;
        register uint64_t r1 __asm__("x1") = (uint64_t)(uintptr_t)ranges;
        register uint64_t r2 __asm__("x2") = 0xdeadbeef00000000ULL | (uint64_t)cases[i].pos;
        register uint64_t r3 __asm__("x3") = 0xcafebabe00000000ULL | (uint64_t)cases[i].cycles;
        register uint64_t r4 __asm__("x4") = 0xfeedface00000000ULL | (uint64_t)cases[i].flags;
        register uint64_t r_ok __asm__("x9") = 0;

        __asm__ volatile(
            "stp x19, x20, [sp, #-144]!\n"
            "stp x21, x22, [sp, #16]\n"
            "stp x23, x24, [sp, #32]\n"
            "stp x25, x26, [sp, #48]\n"
            "stp x27, x28, [sp, #64]\n"
            "stp d8,  d9,  [sp, #80]\n"
            "stp d10, d11, [sp, #96]\n"
            "stp d12, d13, [sp, #112]\n"
            "stp d14, d15, [sp, #128]\n"
            "mov x19, #0x111\n"
            "mov x20, #0x222\n"
            "mov x21, #0x333\n"
            "mov x22, #0x444\n"
            "mov x23, #0x555\n"
            "mov x24, #0x666\n"
            "mov x25, #0x777\n"
            "mov x26, #0x888\n"
            "mov x27, #0x999\n"
            "mov x28, sp\n"
            "fmov d8,  x19\n"
            "fmov d9,  x20\n"
            "fmov d10, x21\n"
            "fmov d11, x22\n"
            "fmov d12, x23\n"
            "fmov d13, x24\n"
            "fmov d14, x25\n"
            "fmov d15, x26\n"
            "bl _nano_tree_run\n"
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
            "ldp d14, d15, [sp, #128]\n"
            "ldp d12, d13, [sp, #112]\n"
            "ldp d10, d11, [sp, #96]\n"
            "ldp d8,  d9,  [sp, #80]\n"
            "ldp x27, x28, [sp, #64]\n"
            "ldp x25, x26, [sp, #48]\n"
            "ldp x23, x24, [sp, #32]\n"
            "ldp x21, x22, [sp, #16]\n"
            "ldp x19, x20, [sp], #144\n"
            : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4), "=r"(r_ok)
            :
            : "x5", "x6", "x7", "x8", "x10", "x11", "x12", "x13",
              "x14", "x15", "x16", "x17", "x30", "v0", "v1", "v2", "v3",
              "v4", "v5", "v6", "v7", "cc", "memory");
        assert(r_ok == 1);
        assert((int)(uint32_t)r0 == cases[i].expRet);
        g_abi_checks++;
    }

    [q release];
}

static void test_negative_control(const TreeFixture *fx) {
    FakeQueue *qref = [[FakeQueue alloc] init];
    FakeQueue *qasm = [[FakeQueue alloc] init];
    NanoRange r1[7], r2[7];
    fill_ranges(r1, fx, 7, 1, 1, 0);
    fill_ranges(r2, fx, 7, 1, 1, 0);
    assert(ref_tree_run(qref, r1, 2044, 2, 7) == 1);
    assert(nano_tree_run((id<MTLCommandQueue>)qasm, r2, 2044, 2, 7) == 1);
    assert(compare_committed_streams(qref, qasm, "neg_base", 0) == 1);

    // 1. Flip dispatchType of one encoder
    FakeEncoder *enc = qasm->committed[1]->encoders[0];
    enc->dispatchType = MTLDispatchTypeSerial;
    assert(compare_committed_streams(qref, qasm, "neg_enc_type", 0) == 0);
    enc->dispatchType = MTLDispatchTypeConcurrent;

    // 2. Flip one event offset
    enc->events[2].offset += 1;
    assert(compare_committed_streams(qref, qasm, "neg_ev_off", 0) == 0);
    enc->events[2].offset -= 1;

    // 3. Swap commit order of two command buffers
    [qasm->committed exchangeObjectAtIndex:0 withObjectAtIndex:1];
    assert(compare_committed_streams(qref, qasm, "neg_commit_order", 0) == 0);
    [qasm->committed exchangeObjectAtIndex:0 withObjectAtIndex:1];

    // 4. Drop last committed command buffer
    FakeCommandBuffer *last = [qasm->committed.lastObject retain];
    [qasm->committed removeLastObject];
    assert(compare_committed_streams(qref, qasm, "neg_cmd_count", 0) == 0);
    [qasm->committed addObject:last];
    [last release];

    assert(compare_committed_streams(qref, qasm, "neg_restored", 0) == 1);
    [qref release];
    [qasm release];
}

int main(void) {
    @autoreleasepool {
        for (unsigned i = 0; i < 10; i++) g_pipes[i] = [FakeObj withTag:100 + i];
        for (unsigned i = 0; i < 12; i++) g_bufs[i] = [FakeObj withTag:200 + i];

        TreeFixture fx;
        fixture_init(&fx);

        test_all_flags_and_cycles(&fx);
        test_failures_and_status(&fx);
        test_abi_preservation(&fx);
        test_negative_control(&fx);

        printf("nano_tree_run differential: %llu stream checks passed, 0 mismatches "
               "(%llu cmds, %llu events, flags 0..7 x cycles 1..2, guard pages clean)\n",
               (unsigned long long)g_stream_checks,
               (unsigned long long)g_total_cmds,
               (unsigned long long)g_total_events);
        printf("failure/status/nil/range checks: %llu passed\n",
               (unsigned long long)g_failure_checks);
        printf("ABI preservation + dirty upper-32 checks: %llu passed\n",
               (unsigned long long)g_abi_checks);
        printf("negative control: ok (4/4 perturbations caught)\n");

        fixture_free(&fx);
        for (unsigned i = 0; i < 10; i++) [g_pipes[i] release];
        for (unsigned i = 0; i < 12; i++) [g_bufs[i] release];
    }
    return 0;
}
