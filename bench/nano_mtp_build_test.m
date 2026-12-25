// CPU-only differential, negative-path, and ABI test for nano_mtp_build.S + nano_mtp_build.inc.
// No GPU, no Metal runtime, header-only GGUF open on real Unsloth + Preview MXFP4 shards.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#define main nano_unused_main
#include "../src/metal/nano.m"
#undef main
#ifndef NANO_MTP_BUILD_INC
#include "../src/metal/nano_mtp_build.inc"
#endif

// =========================================================================
// Fake Metal objects (100% CPU, zero GPU interaction)
// =========================================================================

static int gFailAllocAt = -1;
static int gNullContentsAt = -1;
static int gShrinkKeysBuf = 0;
static int gAllocSeq = 0;
static int gNoCopySeq = 0;
static int gContentsSeq = 0;
static int gResolveSeq = 0;
static int gFailResolveAt = -1;

typedef struct {
    int serial;       // >= 0 for newBufferWithLength, -1000-idx for noCopy, -1..-99 for pre-existing
    int isNoCopy;
    size_t length;
    size_t mmapRelOff;
    int mmapSource;   // 0=none, 1=file, 2=shard1, 3=preview
} FakeBufInfo;

@interface FakeBuffer : NSObject {
@public
    void *_ptr;
    size_t _len;
    int _isMmap;
    int _isNoCopy;
    int _serial;
    int _mmapSource;
    size_t _mmapRelOff;
}
- (NSUInteger)length;
- (void *)contents;
@end

@implementation FakeBuffer
- (NSUInteger)length { return (NSUInteger)_len; }
- (void *)contents {
    int seq = gContentsSeq++;
    if (gNullContentsAt >= 0 && seq == gNullContentsAt) return NULL;
    return _ptr;
}
- (void)dealloc {
    if (!_isNoCopy && _ptr) {
        if (_isMmap) munmap(_ptr, _len);
        else free(_ptr);
        _ptr = NULL;
    }
    [super dealloc];
}
@end

@interface FakePipeline : NSObject {
@public
    NSString *_name;
    NSUInteger _tew;
    NSUInteger _maxThreads;
}
- (NSUInteger)threadExecutionWidth;
- (NSUInteger)maxTotalThreadsPerThreadgroup;
@end

@implementation FakePipeline
- (NSUInteger)threadExecutionWidth { return _tew; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return _maxThreads; }
- (void)dealloc {
    [_name release];
    [super dealloc];
}
@end

// Keep track of all FakeBuffers created in a run so we can release them cleanly
static NSMutableArray *gTrackedBuffers = nil;

// Base pointers of mapped GGUF files so we can compute stable mmap-relative offsets
static const void *gMainBase = NULL;
static size_t gMainSize = 0;
static const void *gShard1Base = NULL;
static size_t gShard1Size = 0;
static const void *gPreviewBase = NULL;
static size_t gPreviewSize = 0;

static void classifyNoCopyPtr(const void *p, int *srcOut, size_t *relOut) {
    uintptr_t u = (uintptr_t)p;
    if (gMainBase && u >= (uintptr_t)gMainBase && u < (uintptr_t)gMainBase + gMainSize) {
        *srcOut = 1; *relOut = u - (uintptr_t)gMainBase; return;
    }
    if (gShard1Base && u >= (uintptr_t)gShard1Base && u < (uintptr_t)gShard1Base + gShard1Size) {
        *srcOut = 2; *relOut = u - (uintptr_t)gShard1Base; return;
    }
    // Check live `file` (which holds preview during layer==40)
    if (file.mmap_base && u >= (uintptr_t)file.mmap_base && u < (uintptr_t)file.mmap_base + file.mmap_size) {
        *srcOut = 3; *relOut = u - (uintptr_t)file.mmap_base; return;
    }
    if (gPreviewBase && u >= (uintptr_t)gPreviewBase && u < (uintptr_t)gPreviewBase + gPreviewSize) {
        *srcOut = 3; *relOut = u - (uintptr_t)gPreviewBase; return;
    }
    *srcOut = 0; *relOut = 0;
}

@interface FakeDevice : NSObject
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (id)newBufferWithBytesNoCopy:(void *)pointer length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                   deallocator:(void (^)(void *, NSUInteger))deallocator;
@end

@implementation FakeDevice
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    int seq = gAllocSeq++;
    if (gFailAllocAt >= 0 && seq == gFailAllocAt) return nil;
    size_t actualLen = (size_t)length;
    if (gShrinkKeysBuf && actualLen == (size_t)CTX * 64 * 4) {
        actualLen = (size_t)CTX * 256 - 4;
    }
    FakeBuffer *fb = [[FakeBuffer alloc] init];
    fb->_len = actualLen;
    fb->_isNoCopy = 0;
    fb->_serial = seq;
    fb->_mmapSource = 0;
    fb->_mmapRelOff = 0;
    if (actualLen > 65536) {
        void *p = mmap(NULL, actualLen, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) { [fb release]; return nil; }
        fb->_ptr = p;
        fb->_isMmap = 1;
    } else {
        fb->_ptr = calloc(1, actualLen ? actualLen : 1);
        if (!fb->_ptr) { [fb release]; return nil; }
        fb->_isMmap = 0;
    }
    [gTrackedBuffers addObject:fb];
    return fb; // +1 retained (matching Metal API)
}
- (id)newBufferWithBytesNoCopy:(void *)pointer length:(NSUInteger)length
                       options:(MTLResourceOptions)options
                   deallocator:(void (^)(void *, NSUInteger))deallocator {
    (void)options; (void)deallocator;
    int seq = gNoCopySeq++;
    FakeBuffer *fb = [[FakeBuffer alloc] init];
    fb->_ptr = pointer;
    fb->_len = (size_t)length;
    fb->_isMmap = 0;
    fb->_isNoCopy = 1;
    fb->_serial = -1000 - seq;
    classifyNoCopyPtr(pointer, &fb->_mmapSource, &fb->_mmapRelOff);
    [gTrackedBuffers addObject:fb];
    return fb;
}
@end

static FakeBuffer *makePreBuffer(int sentinelSerial, size_t len) {
    FakeBuffer *fb = [[FakeBuffer alloc] init];
    fb->_len = len;
    fb->_isNoCopy = 0;
    fb->_isMmap = 0;
    fb->_serial = sentinelSerial;
    fb->_ptr = calloc(1, len ? len : 1);
    return fb;
}

static id<MTLComputePipelineState> failingResolve(NSString *name) {
    int seq = gResolveSeq++;
    if (gFailResolveAt >= 0 && seq == gFailResolveAt) return nil;
    return pipelineFor(name);
}

// =========================================================================
// Full structural snapshot for exact differential comparison
// =========================================================================

typedef struct {
    int present;
    int serial;
    int isNoCopy;
    int mmapSource;
    size_t length;
    size_t mmapRelOff;
    size_t off;
    size_t stride;
    size_t contentLen;
    uint8_t content[1024];
} RefSnap;

typedef struct {
    id pipeline;
    unsigned category;
    unsigned threads;
    unsigned group;
    unsigned n;
    unsigned grid;
    unsigned skipShort;
    unsigned parallel;
    RefSnap args[8];
} StepSnap;

typedef struct {
    unsigned n;
    StepSnap steps[32];
} GraphSnap;

typedef struct {
    int totalAllocs;
    int totalNoCopy;
    size_t allocSizes[128];
    int noCopySrc[64];
    size_t noCopyOff[64];
    size_t noCopyLen[64];
    GraphSnap graphs[14];
    StepSnap gatherStep;
    StepSnap linearStep;
    RefSnap refs[20];
    id syncInput;
    id syncNorm;
    id syncProj[9];
    id syncKV[9];
    id indexProj[9];
    id indexKey;
    unsigned mtpCapacity;
    size_t mtpSyncCapacity;
    size_t mtpParamCapacity;
    unsigned mtpForkTrace;
    unsigned mtpHighCount;
    unsigned mtpHighLastPos;
    uint32_t mtpHighLastTok;
    unsigned mtpHighIdsWord0;
    int ringMatch;
    int hiddenMatch;
    int argsMatch;
    int idxWordsMatch[3];
    int forkStateMatch;
    int forkCfgMatch;
    int highIdsMatch;
    int layerAfter;
    int fileRestored;
} BuildSnap;

static RefSnap snapRef(Ref r) {
    RefSnap s;
    memset(&s, 0, sizeof(s));
    if (!r.b) return s;
    FakeBuffer *fb = (FakeBuffer *)r.b;
    s.present = 1;
    s.serial = fb->_serial;
    s.isNoCopy = fb->_isNoCopy;
    s.mmapSource = fb->_mmapSource;
    s.length = fb->_len;
    s.mmapRelOff = fb->_mmapRelOff;
    s.off = r.off;
    s.stride = r.stride;
    if (!fb->_isNoCopy && fb->_ptr && fb->_len <= sizeof(s.content)) {
        s.contentLen = fb->_len;
        memcpy(s.content, fb->_ptr, fb->_len);
    }
    return s;
}

static StepSnap snapStep(const Step *st) {
    StepSnap s;
    memset(&s, 0, sizeof(s));
    s.pipeline = st->pipeline;
    s.category = st->category;
    s.threads = st->threads;
    s.group = st->group;
    s.n = st->n;
    s.grid = st->grid;
    s.skipShort = st->skipShort;
    s.parallel = st->parallel;
    for (unsigned i = 0; i < st->n && i < 8; i++) s.args[i] = snapRef(st->args[i]);
    return s;
}

static GraphSnap snapGraph(const Graph *g) {
    GraphSnap s;
    memset(&s, 0, sizeof(s));
    s.n = g->n;
    for (unsigned i = 0; i < g->n && i < 32; i++) s.steps[i] = snapStep(&g->steps[i]);
    return s;
}

static void captureSnap(BuildSnap *out, const gguf_file_t *origFile) {
    memset(out, 0, sizeof(*out));
    out->totalAllocs = gAllocSeq;
    out->totalNoCopy = gNoCopySeq;
    int ai = 0, ni = 0;
    for (FakeBuffer *fb in gTrackedBuffers) {
        if (!fb->_isNoCopy && ai < 128) out->allocSizes[ai++] = fb->_len;
        if (fb->_isNoCopy && ni < 64) {
            out->noCopySrc[ni] = fb->_mmapSource;
            out->noCopyOff[ni] = fb->_mmapRelOff;
            out->noCopyLen[ni] = fb->_len;
            ni++;
        }
    }
    Graph *gs[14] = {
        &mtpRead, &mtpBody, &mtpHead, &mtpShort, &mtpHigh,
        &mtpChoose, &mtpFork, &mtpKey, &mtpQuery,
        &mtpForkSel1, &mtpForkSel2, &mtpHighDot, &mtpForkHigh1, &mtpForkHigh2
    };
    for (int i = 0; i < 14; i++) out->graphs[i] = snapGraph(gs[i]);
    out->gatherStep = snapStep(&mtpGatherStep);
    out->linearStep = snapStep(&mtpLinearStep);
    Ref *rs[20] = {
        &mtpInput, &mtpParams, &mtpScores,
        &mtpIndexParams[0], &mtpIndexParams[1], &mtpIndexParams[2],
        &mtpSyncA, &mtpSyncBase, &mtpSyncX,
        &mtpForkStats, &mtpForkState, &mtpForkCfg,
        &mtpHighIds, &mtpHighScores,
        &mtpIndexW, &mtpIndexNorm, &mtpIndexBias, &mtpIndexKeys, &mtpIndexCfg, &mtpIndexY
    };
    for (int i = 0; i < 20; i++) out->refs[i] = snapRef(*rs[i]);
    out->syncInput = mtpSyncInput;
    out->syncNorm = mtpSyncNorm;
    for (int i = 1; i <= 8; i++) {
        out->syncProj[i] = mtpSyncProj[i];
        out->syncKV[i] = mtpSyncKV[i];
        out->indexProj[i] = mtpIndexProj[i];
    }
    out->indexKey = mtpIndexKey;
    out->mtpCapacity = mtpCapacity;
    out->mtpSyncCapacity = mtpSyncCapacity;
    out->mtpParamCapacity = mtpParamCapacity;
    out->mtpForkTrace = mtpForkTrace;
    out->mtpHighCount = mtpHighCount;
    out->mtpHighLastPos = mtpHighLastPos;
    out->mtpHighLastTok = mtpHighLastTok;
    out->mtpHighIdsWord0 = mtpHighIdsWords ? mtpHighIdsWords[0] : 0xdeadbeefu;
    out->ringMatch = (mtpRing == ((FakeBuffer *)mtpInput.b)->_ptr);
    out->hiddenMatch = (mtpHidden == ((FakeBuffer *)hidden.b)->_ptr);
    out->argsMatch = (mtpArgs == ((FakeBuffer *)mtpParams.b)->_ptr);
    for (int j = 0; j < 3; j++)
        out->idxWordsMatch[j] = (mtpIndexWords[j] == ((FakeBuffer *)mtpIndexParams[j].b)->_ptr);
    out->forkStateMatch = (mtpForkStateWords == ((FakeBuffer *)mtpForkState.b)->_ptr);
    out->forkCfgMatch = (mtpForkCfgWords == ((FakeBuffer *)mtpForkCfg.b)->_ptr);
    out->highIdsMatch = (mtpHighIdsWords == ((FakeBuffer *)mtpHighIds.b)->_ptr);
    out->layerAfter = layer;
    out->fileRestored = (memcmp(&file, origFile, sizeof(gguf_file_t)) == 0);
}

static int compareRef(const char *ctx, const RefSnap *a, const RefSnap *b) {
    if (a->present != b->present || a->serial != b->serial || a->isNoCopy != b->isNoCopy ||
        a->mmapSource != b->mmapSource || a->length != b->length || a->mmapRelOff != b->mmapRelOff ||
        a->off != b->off || a->stride != b->stride || a->contentLen != b->contentLen ||
        memcmp(a->content, b->content, a->contentLen) != 0) {
        fprintf(stderr, "MISMATCH %s: ref (serial %d/%d nocopy %d/%d src %d/%d len %zu/%zu moff %zu/%zu off %zu/%zu clen %zu/%zu)\n",
                ctx, a->serial, b->serial, a->isNoCopy, b->isNoCopy, a->mmapSource, b->mmapSource,
                a->length, b->length, a->mmapRelOff, b->mmapRelOff, a->off, b->off, a->contentLen, b->contentLen);
        return 1;
    }
    return 0;
}

static int compareStep(const char *ctx, const StepSnap *a, const StepSnap *b) {
    if (a->pipeline != b->pipeline || a->category != b->category ||
        a->threads != b->threads || a->group != b->group || a->n != b->n ||
        a->grid != b->grid || a->skipShort != b->skipShort || a->parallel != b->parallel) {
        fprintf(stderr, "MISMATCH %s: step hdr (pipe %p/%p cat %u/%u thr %u/%u grp %u/%u n %u/%u grid %u/%u skip %u/%u par %u/%u)\n",
                ctx, a->pipeline, b->pipeline, a->category, b->category, a->threads, b->threads,
                a->group, b->group, a->n, b->n, a->grid, b->grid, a->skipShort, b->skipShort, a->parallel, b->parallel);
        return 1;
    }
    for (unsigned i = 0; i < a->n; i++) {
        char buf[128];
        snprintf(buf, sizeof(buf), "%s.arg[%u]", ctx, i);
        if (compareRef(buf, &a->args[i], &b->args[i])) return 1;
    }
    return 0;
}

static int compareSnaps(const BuildSnap *a, const BuildSnap *b, int quiet) {
    int diffs = 0;
    if (a->totalAllocs != b->totalAllocs || a->totalNoCopy != b->totalNoCopy) {
        if (!quiet) fprintf(stderr, "MISMATCH alloc counts: %d/%d nocopy %d/%d\n",
                            a->totalAllocs, b->totalAllocs, a->totalNoCopy, b->totalNoCopy);
        diffs++;
    }
    for (int i = 0; i < a->totalAllocs && i < 128; i++) {
        if (a->allocSizes[i] != b->allocSizes[i]) {
            if (!quiet) fprintf(stderr, "MISMATCH alloc[%d] size %zu/%zu\n", i, a->allocSizes[i], b->allocSizes[i]);
            diffs++;
        }
    }
    for (int i = 0; i < a->totalNoCopy && i < 64; i++) {
        if (a->noCopySrc[i] != b->noCopySrc[i] || a->noCopyOff[i] != b->noCopyOff[i] || a->noCopyLen[i] != b->noCopyLen[i]) {
            if (!quiet) fprintf(stderr, "MISMATCH nocopy[%d] src %d/%d off %zu/%zu len %zu/%zu\n",
                                i, a->noCopySrc[i], b->noCopySrc[i], a->noCopyOff[i], b->noCopyOff[i], a->noCopyLen[i], b->noCopyLen[i]);
            diffs++;
        }
    }
    static const char *const gnames[14] = {
        "mtpRead","mtpBody","mtpHead","mtpShort","mtpHigh","mtpChoose","mtpFork",
        "mtpKey","mtpQuery","mtpForkSel1","mtpForkSel2","mtpHighDot","mtpForkHigh1","mtpForkHigh2"
    };
    for (int g = 0; g < 14; g++) {
        if (a->graphs[g].n != b->graphs[g].n) {
            if (!quiet) fprintf(stderr, "MISMATCH %s.n: %u/%u\n", gnames[g], a->graphs[g].n, b->graphs[g].n);
            diffs++;
            continue;
        }
        for (unsigned s = 0; s < a->graphs[g].n; s++) {
            char ctx[64];
            snprintf(ctx, sizeof(ctx), "%s[%u]", gnames[g], s);
            if (quiet) {
                if (memcmp(&a->graphs[g].steps[s], &b->graphs[g].steps[s], sizeof(StepSnap)) != 0) diffs++;
            } else {
                diffs += compareStep(ctx, &a->graphs[g].steps[s], &b->graphs[g].steps[s]);
            }
        }
    }
    if (quiet) {
        if (memcmp(&a->gatherStep, &b->gatherStep, sizeof(StepSnap)) != 0) diffs++;
        if (memcmp(&a->linearStep, &b->linearStep, sizeof(StepSnap)) != 0) diffs++;
    } else {
        diffs += compareStep("mtpGatherStep", &a->gatherStep, &b->gatherStep);
        diffs += compareStep("mtpLinearStep", &a->linearStep, &b->linearStep);
    }
    for (int r = 0; r < 20; r++) {
        char ctx[32];
        snprintf(ctx, sizeof(ctx), "ref[%d]", r);
        if (quiet) {
            if (memcmp(&a->refs[r], &b->refs[r], sizeof(RefSnap)) != 0) diffs++;
        } else {
            diffs += compareRef(ctx, &a->refs[r], &b->refs[r]);
        }
    }
    if (a->syncInput != b->syncInput || a->syncNorm != b->syncNorm || a->indexKey != b->indexKey) diffs++;
    for (int i = 1; i <= 8; i++) {
        if (a->syncProj[i] != b->syncProj[i] || a->syncKV[i] != b->syncKV[i] || a->indexProj[i] != b->indexProj[i]) diffs++;
    }
    if (a->mtpCapacity != b->mtpCapacity || a->mtpSyncCapacity != b->mtpSyncCapacity ||
        a->mtpParamCapacity != b->mtpParamCapacity || a->mtpForkTrace != b->mtpForkTrace ||
        a->mtpHighCount != b->mtpHighCount || a->mtpHighLastPos != b->mtpHighLastPos ||
        a->mtpHighLastTok != b->mtpHighLastTok || a->mtpHighIdsWord0 != b->mtpHighIdsWord0 ||
        !a->ringMatch || !b->ringMatch || !a->hiddenMatch || !b->hiddenMatch ||
        !a->argsMatch || !b->argsMatch || !a->forkStateMatch || !b->forkStateMatch ||
        !a->forkCfgMatch || !b->forkCfgMatch || !a->highIdsMatch || !b->highIdsMatch ||
        a->layerAfter != -1 || b->layerAfter != -1 || !a->fileRestored || !b->fileRestored) {
        if (!quiet) fprintf(stderr, "MISMATCH scalars/ptrs/postcond\n");
        diffs++;
    }
    for (int j = 0; j < 3; j++) {
        if (!a->idxWordsMatch[j] || !b->idxWordsMatch[j]) diffs++;
    }
    return diffs;
}

// =========================================================================
// Reset & dirtying helpers
// =========================================================================

static void releaseTrackedBuffers(void) {
    for (FakeBuffer *fb in gTrackedBuffers) [fb release]; // drop our +1 from Metal API
    [gTrackedBuffers removeAllObjects];                   // drop array's +1 -> dealloc!
    gAllocSeq = 0;
    gNoCopySeq = 0;
    gContentsSeq = 0;
    gResolveSeq = 0;
}

static void resetMtpGlobals(int dirty) {
    Graph *gs[14] = {
        &mtpRead, &mtpBody, &mtpHead, &mtpShort, &mtpHigh,
        &mtpChoose, &mtpFork, &mtpKey, &mtpQuery,
        &mtpForkSel1, &mtpForkSel2, &mtpHighDot, &mtpForkHigh1, &mtpForkHigh2
    };
    for (int i = 0; i < 14; i++) {
        memset(gs[i], dirty ? 0x5a : 0, sizeof(Graph));
        gs[i]->n = dirty ? 17u : 0u;
    }
    memset(&mtpGatherStep, dirty ? 0x5a : 0, sizeof(Step));
    memset(&mtpLinearStep, dirty ? 0x5a : 0, sizeof(Step));
    Ref *rs[20] = {
        &mtpInput, &mtpParams, &mtpScores,
        &mtpIndexParams[0], &mtpIndexParams[1], &mtpIndexParams[2],
        &mtpSyncA, &mtpSyncBase, &mtpSyncX,
        &mtpForkStats, &mtpForkState, &mtpForkCfg,
        &mtpHighIds, &mtpHighScores,
        &mtpIndexW, &mtpIndexNorm, &mtpIndexBias, &mtpIndexKeys, &mtpIndexCfg, &mtpIndexY
    };
    for (int i = 0; i < 20; i++) memset(rs[i], 0, sizeof(Ref));
    mtpCapacity = dirty ? 999u : 0u;
    mtpRing = NULL; mtpHidden = NULL; mtpArgs = NULL;
    for (int j = 0; j < 3; j++) mtpIndexWords[j] = NULL;
    mtpSyncCapacity = dirty ? 777u : 0u;
    mtpParamCapacity = dirty ? 888u : 0u;
    mtpForkStateWords = NULL; mtpForkCfgWords = NULL;
    mtpForkTrace = dirty ? 99u : 0u;
    mtpHighIdsWords = NULL;
    mtpHighCount = dirty ? 77u : 0u;
    mtpHighLastPos = dirty ? 123u : 0u;
    mtpHighLastTok = dirty ? 456u : 0u;
    mtpSyncInput = nil; mtpSyncNorm = nil; mtpIndexKey = nil;
    for (int i = 0; i < 9; i++) { mtpSyncProj[i] = nil; mtpSyncKV[i] = nil; mtpIndexProj[i] = nil; }
    layer = dirty ? 13 : -1;
}

static void populateAllPipelines(void) {
    static NSString *const kNames[49] = {
        @"read_hc", @"head_screen", @"h6_one",
        @"mtp_gather", @"mtp_linear_hc", @"mtp_input", @"bf_mv", @"mtp_norm",
        @"cache_kv", @"mqa", @"mtp_add", @"router", @"select10",
        @"expert_up", @"expert_down", @"reduce10", @"activate",
        @"tree_peaks", @"mtp_pick", @"mtp_fork", @"index_key",
        @"index_query", @"index_weights", @"index_score", @"index_top",
        @"mtp_sync_input", @"mtp_sync_norm",
        @"mtp_sync_proj1", @"mtp_sync_proj2", @"mtp_sync_proj3", @"mtp_sync_proj4",
        @"mtp_sync_proj5", @"mtp_sync_proj6", @"mtp_sync_proj7", @"mtp_sync_proj8",
        @"mtp_sync_kv1", @"mtp_sync_kv2", @"mtp_sync_kv3", @"mtp_sync_kv4",
        @"mtp_sync_kv5", @"mtp_sync_kv6", @"mtp_sync_kv7", @"mtp_sync_kv8",
        @"mtp_tile_stats", @"mtp_fork_sel1", @"mtp_fork_sel2",
        @"mtp_high_scores", @"mtp_fork_high1", @"mtp_fork_high2",
    };
    [pipelines removeAllObjects];
#ifndef NANO_DISPATCH_REFERENCE
    resetKernelCache();
#endif
    for (int i = 0; i < 49; i++) {
        FakePipeline *fp = [[FakePipeline alloc] init];
        fp->_name = [kNames[i] copy];
        fp->_tew = 32;
        fp->_maxThreads = 1024;
        pipelines[kNames[i]] = fp;
        [fp release];
    }
}

static void initPlanStruct(NanoMtpBuild *plan, gguf_file_t *preview, gguf_file_t *saved) {
    *plan = (NanoMtpBuild){
        .device = gpu,
        .single = &single,
        .screen = &screen,
        .pipelines = pipelines,
        .hidden = &hidden,
        .params = &params,
        .treeCtl = &treeCtl,
        .weight = weight,
        .resolve = failingResolve,
        .filePtr = &file,
        .preview = preview,
        .saved = saved,
        .ggufSize = sizeof(gguf_file_t),
        .layerPtr = &layer,
        .graphs = {
            &mtpRead, &mtpBody, &mtpHead, &mtpShort, &mtpHigh,
            &mtpChoose, &mtpFork, &mtpKey, &mtpQuery,
            &mtpForkSel1, &mtpForkSel2, &mtpHighDot, &mtpForkHigh1, &mtpForkHigh2,
        },
        .gatherStep = &mtpGatherStep,
        .linearStep = &mtpLinearStep,
        .refs = {
            &mtpInput, &mtpParams, &mtpScores,
            &mtpIndexParams[0], &mtpIndexParams[1], &mtpIndexParams[2],
            &mtpSyncA, &mtpSyncBase, &mtpSyncX,
            &mtpForkStats, &mtpForkState, &mtpForkCfg,
            &mtpHighIds, &mtpHighScores,
            &mtpIndexW, &mtpIndexNorm, &mtpIndexBias, &mtpIndexKeys, &mtpIndexCfg, &mtpIndexY,
        },
        .mtpCapacity = &mtpCapacity,
        .mtpRing = &mtpRing,
        .mtpHidden = &mtpHidden,
        .mtpArgs = &mtpArgs,
        .mtpIndexWords = mtpIndexWords,
        .mtpSyncCapacity = &mtpSyncCapacity,
        .mtpParamCapacity = &mtpParamCapacity,
        .mtpForkStateWords = &mtpForkStateWords,
        .mtpForkCfgWords = &mtpForkCfgWords,
        .mtpForkTrace = &mtpForkTrace,
        .mtpHighIdsWords = &mtpHighIdsWords,
        .mtpHighCount = &mtpHighCount,
        .mtpHighLastPos = &mtpHighLastPos,
        .mtpHighLastTok = &mtpHighLastTok,
        .mtpSyncInput = &mtpSyncInput,
        .mtpSyncNorm = &mtpSyncNorm,
        .mtpSyncProj = mtpSyncProj,
        .mtpSyncKV = mtpSyncKV,
        .mtpIndexProj = mtpIndexProj,
        .mtpIndexKey = &mtpIndexKey,
        .names = {
            @"read_hc", @"head_screen", @"h6_one",
            @"mtp_gather", @"mtp_linear_hc", @"mtp_input", @"bf_mv", @"mtp_norm",
            @"cache_kv", @"mqa", @"mtp_add", @"router", @"select10",
            @"expert_up", @"expert_down", @"reduce10", @"activate",
            @"tree_peaks", @"mtp_pick", @"mtp_fork", @"index_key",
            @"index_query", @"index_weights", @"index_score", @"index_top",
            @"mtp_sync_input", @"mtp_sync_norm",
            @"mtp_sync_proj1", @"mtp_sync_proj2", @"mtp_sync_proj3", @"mtp_sync_proj4",
            @"mtp_sync_proj5", @"mtp_sync_proj6", @"mtp_sync_proj7", @"mtp_sync_proj8",
            @"mtp_sync_kv1", @"mtp_sync_kv2", @"mtp_sync_kv3", @"mtp_sync_kv4",
            @"mtp_sync_kv5", @"mtp_sync_kv6", @"mtp_sync_kv7", @"mtp_sync_kv8",
            @"mtp_tile_stats", @"mtp_fork_sel1", @"mtp_fork_sel2",
            @"mtp_high_scores", @"mtp_fork_high1", @"mtp_fork_high2",
        },
    };
}

// =========================================================================
// Callee-saved register ABI verification trampoline (x19..x28, d8..d15)
// =========================================================================

extern int call_mtp_build_abi(const NanoMtpBuild *plan, uint64_t poisoned_flags, uint64_t *mismatch_mask);
__asm__(
    ".text\n"
    ".p2align 2\n"
    ".globl _call_mtp_build_abi\n"
    "_call_mtp_build_abi:\n"
    "  sub sp, sp, #176\n"
    "  stp x29, x30, [sp, #0]\n"
    "  stp x19, x20, [sp, #16]\n"
    "  stp x21, x22, [sp, #32]\n"
    "  stp x23, x24, [sp, #48]\n"
    "  stp x25, x26, [sp, #64]\n"
    "  stp x27, x28, [sp, #80]\n"
    "  stp d8,  d9,  [sp, #96]\n"
    "  stp d10, d11, [sp, #112]\n"
    "  stp d12, d13, [sp, #128]\n"
    "  stp d14, d15, [sp, #144]\n"
    "  str x2,       [sp, #160]\n"
    "  movz x19, #0x1111\n"
    "  movk x19, #0x2222, lsl #16\n"
    "  movk x19, #0x3333, lsl #32\n"
    "  movk x19, #0x4444, lsl #48\n"
    "  add x20, x19, #1\n"
    "  add x21, x19, #2\n"
    "  add x22, x19, #3\n"
    "  add x23, x19, #4\n"
    "  add x24, x19, #5\n"
    "  add x25, x19, #6\n"
    "  add x26, x19, #7\n"
    "  add x27, x19, #8\n"
    "  add x28, x19, #9\n"
    "  fmov d8,  x19\n"
    "  fmov d9,  x20\n"
    "  fmov d10, x21\n"
    "  fmov d11, x22\n"
    "  fmov d12, x23\n"
    "  fmov d13, x24\n"
    "  fmov d14, x25\n"
    "  fmov d15, x26\n"
    "  bl _nano_mtp_build\n"
    "  mov w9, w0\n"
    "  mov x10, #0\n"
    "  movz x11, #0x1111\n"
    "  movk x11, #0x2222, lsl #16\n"
    "  movk x11, #0x3333, lsl #32\n"
    "  movk x11, #0x4444, lsl #48\n"
    "  cmp x19, x11; cset x12, ne; orr x10, x10, x12\n"
    "  add x11, x11, #1; cmp x20, x11; cset x12, ne; orr x10, x10, x12, lsl #1\n"
    "  add x11, x11, #1; cmp x21, x11; cset x12, ne; orr x10, x10, x12, lsl #2\n"
    "  add x11, x11, #1; cmp x22, x11; cset x12, ne; orr x10, x10, x12, lsl #3\n"
    "  add x11, x11, #1; cmp x23, x11; cset x12, ne; orr x10, x10, x12, lsl #4\n"
    "  add x11, x11, #1; cmp x24, x11; cset x12, ne; orr x10, x10, x12, lsl #5\n"
    "  add x11, x11, #1; cmp x25, x11; cset x12, ne; orr x10, x10, x12, lsl #6\n"
    "  add x11, x11, #1; cmp x26, x11; cset x12, ne; orr x10, x10, x12, lsl #7\n"
    "  add x11, x11, #1; cmp x27, x11; cset x12, ne; orr x10, x10, x12, lsl #8\n"
    "  add x11, x11, #1; cmp x28, x11; cset x12, ne; orr x10, x10, x12, lsl #9\n"
    "  sub x11, x11, #9\n"
    "  fmov x13, d8;  cmp x13, x11; cset x12, ne; orr x10, x10, x12, lsl #10\n"
    "  add x11, x11, #1; fmov x13, d9;  cmp x13, x11; cset x12, ne; orr x10, x10, x12, lsl #11\n"
    "  add x11, x11, #1; fmov x13, d10; cmp x13, x11; cset x12, ne; orr x10, x10, x12, lsl #12\n"
    "  add x11, x11, #1; fmov x13, d11; cmp x13, x11; cset x12, ne; orr x10, x10, x12, lsl #13\n"
    "  add x11, x11, #1; fmov x13, d12; cmp x13, x11; cset x12, ne; orr x10, x10, x12, lsl #14\n"
    "  add x11, x11, #1; fmov x13, d13; cmp x13, x11; cset x12, ne; orr x10, x10, x12, lsl #15\n"
    "  add x11, x11, #1; fmov x13, d14; cmp x13, x11; cset x12, ne; orr x10, x10, x12, lsl #16\n"
    "  add x11, x11, #1; fmov x13, d15; cmp x13, x11; cset x12, ne; orr x10, x10, x12, lsl #17\n"
    "  ldr x2, [sp, #160]\n"
    "  str x10, [x2]\n"
    "  mov w0, w9\n"
    "  ldp d14, d15, [sp, #144]\n"
    "  ldp d12, d13, [sp, #128]\n"
    "  ldp d10, d11, [sp, #112]\n"
    "  ldp d8,  d9,  [sp, #96]\n"
    "  ldp x27, x28, [sp, #80]\n"
    "  ldp x25, x26, [sp, #64]\n"
    "  ldp x23, x24, [sp, #48]\n"
    "  ldp x21, x22, [sp, #32]\n"
    "  ldp x19, x20, [sp, #16]\n"
    "  ldp x29, x30, [sp, #0]\n"
    "  add sp, sp, #176\n"
    "  ret\n"
);

// =========================================================================
// Main test harness
// =========================================================================

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 4) {
            fprintf(stderr, "usage: %s SHARD1 SHARD2 PREVIEW_GGUF\n", argv[0]);
            return 2;
        }
        const char *shard1 = argv[1];
        const char *shard2 = argv[2];
        const char *previewPath = argv[3];

        // Open real GGUF headers (mmap read-only, zero weight pages faulted!)
        if (gguf_open(&file, shard1) != 0) {
            fprintf(stderr, "FAIL: cannot open shard1 %s\n", shard1);
            return 1;
        }
        if (gguf_open(&second, shard2) != 0) {
            fprintf(stderr, "FAIL: cannot open shard2 %s\n", shard2);
            return 1;
        }
        gguf_file_t previewGguf;
        if (gguf_open(&previewGguf, previewPath) != 0) {
            fprintf(stderr, "FAIL: cannot open preview %s\n", previewPath);
            return 1;
        }
        gMainBase = file.mmap_base; gMainSize = file.mmap_size;
        gShard1Base = second.mmap_base; gShard1Size = second.mmap_size;
        gPreviewBase = previewGguf.mmap_base; gPreviewSize = previewGguf.mmap_size;
        gguf_file_t origFile = file;

        setenv("NANO_MTP_PATH", previewPath, 1);
        unsetenv("NANO_GPU_DRAW");
        unsetenv("NANO_ADAPT");

        FakeDevice *fdev = [[FakeDevice alloc] init];
        gpu = (id<MTLDevice>)fdev;
        pipelines = [[NSMutableDictionary alloc] init];
        gTrackedBuffers = [[NSMutableArray alloc] init];
        populateAllPipelines();

        // Pre-existing sentinel buffers (hidden, params, treeCtl, read_hc/screen args)
        FakeBuffer *bHidden = makePreBuffer(-1, 3072 * 4);
        FakeBuffer *bParams = makePreBuffer(-2, 64 * 4);
        FakeBuffer *bCtl    = makePreBuffer(-3, 64 * 4);
        FakeBuffer *bHc0    = makePreBuffer(-4, 64);
        FakeBuffer *bHc1    = makePreBuffer(-5, 64);
        FakeBuffer *bHc2    = makePreBuffer(-6, 64);
        FakeBuffer *bHc3    = makePreBuffer(-7, 64);
        FakeBuffer *bScrW0  = makePreBuffer(-8, 64);
        FakeBuffer *bScrS0  = makePreBuffer(-9, 64);
        FakeBuffer *bScrW1  = makePreBuffer(-10, 64);
        FakeBuffer *bScrS1  = makePreBuffer(-11, 64);
        FakeBuffer *bScr4   = makePreBuffer(-12, 64);

        hidden  = (Ref){(Buffer)bHidden, 0, 0};
        params  = (Ref){(Buffer)bParams, 0, 0};
        treeCtl = (Ref){(Buffer)bCtl, 0, 0};
        treeEnabled = 1;
        treeQueue = 0;
        profile = 0;
        profileDecode = 0;

        // Populate minimal valid single (read_hc at n-2) and screen (head_screen at 0, h6_one at 1)
        memset(&single, 0, sizeof(single));
        single.n = 5;
        single.steps[3] = (Step){
            .pipeline = pipelines[@"read_hc"],
            .category = 0, .threads = 3072, .group = 256, .n = 4, .grid = ONE,
            .args = {
                {(Buffer)bHc0, 16, 0}, {(Buffer)bHc1, 32, 0},
                {(Buffer)bHc2, 48, 0}, {(Buffer)bHc3, 64, 0}
            }
        };

        memset(&screen, 0, sizeof(screen));
        screen.n = 2;
        screen.steps[0] = (Step){
            .pipeline = pipelines[@"head_screen"],
            .category = 0, .threads = 65536, .group = 128, .n = 5, .grid = ONE,
            .args = {
                {(Buffer)bScrW0, 0, 0}, {(Buffer)bScrS0, 0, 0},
                {(Buffer)bHidden, 0, 0}, {(Buffer)bParams, 0, 0}, {(Buffer)bScr4, 0, 0}
            }
        };
        screen.steps[1] = (Step){
            .pipeline = pipelines[@"h6_one"],
            .category = 0, .threads = 196608, .group = 128, .n = 5, .grid = ONE,
            .args = {
                {(Buffer)bScrW1, 0, 0}, {(Buffer)bScrS1, 0, 0},
                {(Buffer)bHidden, 0, 0}, {(Buffer)bParams, 0, 0}, {(Buffer)bScr4, 128, 0}
            }
        };

        // -----------------------------------------------------------------
        // 1. Exact byte-level differential across 5 configurations
        //    (AB=0/1 x TRACE=0/1 + pre-dirtied graphs/globals)
        // -----------------------------------------------------------------
        int totalAllocsExpected = 0;
        int totalResolvesExpected = 0;
        static BuildSnap cSnap, aSnap;
        for (int cfg = 0; cfg < 5; cfg++) {
            int ab = (cfg & 1);
            int tr = ((cfg >> 1) & 1);
            int dirty = (cfg == 4);
            if (ab) setenv("NANO_MTP_AB", "1", 1); else unsetenv("NANO_MTP_AB");
            if (tr) setenv("NANO_FORK_TRACE", "1", 1); else unsetenv("NANO_FORK_TRACE");

            // C reference: run in a fresh fork() child so C's `static Graph gather`
            // and `static gguf_file_t preview` match real single-startup semantics.
            int pfd[2];
            if (pipe(pfd) != 0) { perror("pipe"); return 1; }
            fflush(stdout); fflush(stderr);
            pid_t pid = fork();
            if (pid < 0) { perror("fork"); return 1; }
            if (pid == 0) {
                close(pfd[0]);
                resetMtpGlobals(0);
                releaseTrackedBuffers();
                mtpBuild();
                mtpSyncBuild();
                mtpForkSelectBuild();
                mtpForkHighBuild();
                mtpIndexBuild(mtpKey.steps[0].args[1], mtpKey.steps[1].args[1],
                              mtpKey.steps[1].args[2], mtpKey.steps[1].args[3]);
                captureSnap(&cSnap, &origFile);
                const uint8_t *p = (const uint8_t *)&cSnap;
                size_t rem = sizeof(cSnap);
                while (rem > 0) {
                    ssize_t w = write(pfd[1], p, rem);
                    if (w <= 0) _exit(2);
                    p += w; rem -= (size_t)w;
                }
                close(pfd[1]);
                _exit(0);
            }
            close(pfd[1]);
            uint8_t *dst = (uint8_t *)&cSnap;
            size_t rem = sizeof(cSnap);
            while (rem > 0) {
                ssize_t r = read(pfd[0], dst, rem);
                if (r <= 0) { fprintf(stderr, "FAIL: short pipe read from C child\n"); return 1; }
                dst += r; rem -= (size_t)r;
            }
            close(pfd[0]);
            int st = 0;
            waitpid(pid, &st, 0);
            if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                fprintf(stderr, "FAIL: C reference child exited %d\n", st);
                return 1;
            }

            // ASM nativeMtpBuild()
            resetMtpGlobals(dirty);
            releaseTrackedBuffers();
            nativeMtpBuild();
            captureSnap(&aSnap, &origFile);

            int diffs = compareSnaps(&cSnap, &aSnap, 0);
            if (diffs != 0) {
                fprintf(stderr, "FAIL: differential cfg=%d (ab=%d tr=%d dirty=%d) had %d diffs\n",
                        cfg, ab, tr, dirty, diffs);
                return 1;
            }
            if (cfg == 0) totalAllocsExpected = cSnap.totalAllocs;
        }
        printf("PASS differential: 5/5 configs (AB 0/1 x TRACE 0/1 + pre-dirtied), %d buffers, %d weights, 14 graphs, 0 diffs\n",
               cSnap.totalAllocs, cSnap.totalNoCopy);

        // Negative control: mutate 1 arg in aSnap and confirm comparator catches it
        aSnap.graphs[13].steps[1].args[7].serial ^= 1;
        if (compareSnaps(&cSnap, &aSnap, 1) == 0) {
            fprintf(stderr, "FAIL: negative control did not detect mutated arg\n");
            return 1;
        }
        aSnap.graphs[13].steps[1].args[7].serial ^= 1;
        aSnap.graphs[1].steps[15].threads += 32;
        if (compareSnaps(&cSnap, &aSnap, 1) == 0) {
            fprintf(stderr, "FAIL: negative control did not detect mutated threads\n");
            return 1;
        }
        printf("PASS negative control: comparator catches mutated args & step metadata\n");

        // -----------------------------------------------------------------
        // 2. Direct ASM ABI + callee-saved register test (x19..x28, d8..d15)
        // -----------------------------------------------------------------
        gguf_file_t savedTmp;
        NanoMtpBuild plan;
        initPlanStruct(&plan, &previewGguf, &savedTmp);
        resetMtpGlobals(1);
        releaseTrackedBuffers();
        uint64_t mismatchMask = ~0ULL;
        int rc = call_mtp_build_abi(&plan, 0xdeadbeef00000003ULL, &mismatchMask);
        totalResolvesExpected = gResolveSeq;
        if (rc != 0 || mismatchMask != 0) {
            fprintf(stderr, "FAIL: ABI check rc=%d mismatchMask=0x%llx\n", rc, (unsigned long long)mismatchMask);
            return 1;
        }
        if (mtpCapacity != 1024 || mtpForkTrace != 0 || layer != -1 ||
            memcmp(&file, &origFile, sizeof(gguf_file_t)) != 0) {
            fprintf(stderr, "FAIL: ABI call post-state mismatch\n");
            return 1;
        }
        printf("PASS ABI: x19..x28 & d8..d15 preserved, poisoned upper flags ignored (%d resolves)\n",
               totalResolvesExpected);

        // -----------------------------------------------------------------
        // 3. Exhaustive error-path & recovery tests (codes 1..5, 10..12)
        // -----------------------------------------------------------------
        int errCases = 0;

        // rc == 1: precond bit 0 clear
        resetMtpGlobals(0); releaseTrackedBuffers();
        rc = nano_mtp_build(&plan, 0u);
        if (rc != 1) { fprintf(stderr, "FAIL: expected rc=1 got %d\n", rc); return 1; }
        errCases++;

        // rc == 2: single.n < 2 and wrong read_hc
        Graph badSingle = single;
        badSingle.n = 1;
        plan.single = &badSingle;
        rc = nano_mtp_build(&plan, 1u);
        if (rc != 2) { fprintf(stderr, "FAIL: expected rc=2 (n<2) got %d\n", rc); return 1; }
        errCases++;
        badSingle = single;
        badSingle.steps[3].pipeline = pipelines[@"bf_mv"];
        rc = nano_mtp_build(&plan, 1u);
        if (rc != 2) { fprintf(stderr, "FAIL: expected rc=2 (bad pipe) got %d\n", rc); return 1; }
        errCases++;
        plan.single = &single;

        // rc == 3: EVERY single buffer allocation returning nil (0 .. totalAllocsExpected-1)
        for (int failAt = 0; failAt < totalAllocsExpected; failAt++) {
            resetMtpGlobals(0); releaseTrackedBuffers();
            gFailAllocAt = failAt;
            rc = call_mtp_build_abi(&plan, 1ULL, &mismatchMask);
            gFailAllocAt = -1;
            if (rc != 3 || mismatchMask != 0 || layer != -1 ||
                memcmp(&file, &origFile, sizeof(gguf_file_t)) != 0) {
                fprintf(stderr, "FAIL: alloc failAt=%d rc=%d mask=0x%llx layer=%d fileOk=%d\n",
                        failAt, rc, (unsigned long long)mismatchMask, layer,
                        memcmp(&file, &origFile, sizeof(gguf_file_t)) == 0);
                return 1;
            }
            errCases++;
        }

        // rc == 3: NULL contents at key points
        int nullContentsPts[] = {0, 1, 2, 3, 4, 10, 18, 22, 24};
        for (size_t i = 0; i < sizeof(nullContentsPts) / sizeof(nullContentsPts[0]); i++) {
            resetMtpGlobals(0); releaseTrackedBuffers();
            gNullContentsAt = nullContentsPts[i];
            rc = nano_mtp_build(&plan, 1u);
            gNullContentsAt = -1;
            if (rc != 3 || layer != -1 || memcmp(&file, &origFile, sizeof(gguf_file_t)) != 0) {
                fprintf(stderr, "FAIL: null contents at=%d rc=%d layer=%d\n", nullContentsPts[i], rc, layer);
                return 1;
            }
            errCases++;
        }

        // rc == 4: EVERY single pipeline resolve returning nil (0 .. totalResolvesExpected-1)
        for (int failAt = 0; failAt < totalResolvesExpected; failAt++) {
            resetMtpGlobals(0); releaseTrackedBuffers();
            gFailResolveAt = failAt;
            rc = call_mtp_build_abi(&plan, 1ULL, &mismatchMask);
            gFailResolveAt = -1;
            if (rc != 4 || mismatchMask != 0 || layer != -1 ||
                memcmp(&file, &origFile, sizeof(gguf_file_t)) != 0) {
                fprintf(stderr, "FAIL: resolve failAt=%d rc=%d mask=0x%llx layer=%d\n",
                        failAt, rc, (unsigned long long)mismatchMask, layer);
                return 1;
            }
            errCases++;
        }

        // rc == 5: bad screen (n<2, bad head_screen, bad h6_one)
        for (int sCase = 0; sCase < 3; sCase++) {
            Graph badScreen = screen;
            if (sCase == 0) badScreen.n = 1;
            else if (sCase == 1) badScreen.steps[0].pipeline = pipelines[@"bf_mv"];
            else badScreen.steps[1].pipeline = pipelines[@"bf_mv"];
            plan.screen = &badScreen;
            resetMtpGlobals(0); releaseTrackedBuffers();
            rc = nano_mtp_build(&plan, 1u);
            plan.screen = &screen;
            if (rc != 5 || layer != -1 || memcmp(&file, &origFile, sizeof(gguf_file_t)) != 0) {
                fprintf(stderr, "FAIL: screen case=%d rc=%d layer=%d\n", sCase, rc, layer);
                return 1;
            }
            errCases++;
        }

        // rc == 10: sync pipeline limits (tew != 32 or maxThreads < 128 on proj1/proj8/kv1/kv8)
        NSString *limNames[4] = {@"mtp_sync_proj1", @"mtp_sync_proj8", @"mtp_sync_kv1", @"mtp_sync_kv8"};
        for (int i = 0; i < 4; i++) {
            FakePipeline *fp = pipelines[limNames[i]];
            fp->_tew = 16;
            resetMtpGlobals(0); releaseTrackedBuffers();
            rc = nano_mtp_build(&plan, 1u);
            fp->_tew = 32;
            if (rc != 10) { fprintf(stderr, "FAIL: sync tew %s rc=%d\n", limNames[i].UTF8String, rc); return 1; }
            errCases++;

            fp->_maxThreads = 64;
            resetMtpGlobals(0); releaseTrackedBuffers();
            rc = nano_mtp_build(&plan, 1u);
            fp->_maxThreads = 1024;
            if (rc != 10) { fprintf(stderr, "FAIL: sync maxT %s rc=%d\n", limNames[i].UTF8String, rc); return 1; }
            errCases++;
        }

        // rc == 11: sync input/norm maxThreads < 256
        NSString *normNames[2] = {@"mtp_sync_input", @"mtp_sync_norm"};
        for (int i = 0; i < 2; i++) {
            FakePipeline *fp = pipelines[normNames[i]];
            fp->_maxThreads = 128;
            resetMtpGlobals(0); releaseTrackedBuffers();
            rc = nano_mtp_build(&plan, 1u);
            fp->_maxThreads = 1024;
            if (rc != 11) { fprintf(stderr, "FAIL: sync norm %s rc=%d\n", normNames[i].UTF8String, rc); return 1; }
            errCases++;
        }

        // rc == 12: index keys buffer length < CTX*256
        gShrinkKeysBuf = 1;
        resetMtpGlobals(0); releaseTrackedBuffers();
        rc = nano_mtp_build(&plan, 1u);
        gShrinkKeysBuf = 0;
        if (rc != 12) { fprintf(stderr, "FAIL: shrink keys rc=%d\n", rc); return 1; }
        errCases++;

        printf("PASS error paths & recovery: %d/%d cases (precond, readout, all %d alloc fails, 9 null contents, all %d resolve fails, 3 screen, 10 sync limits, index buf)\n",
               errCases, errCases, totalAllocsExpected, totalResolvesExpected);

        // Clean teardown
        releaseTrackedBuffers();
        [bHidden release]; [bParams release]; [bCtl release];
        [bHc0 release]; [bHc1 release]; [bHc2 release]; [bHc3 release];
        [bScrW0 release]; [bScrS0 release]; [bScrW1 release]; [bScrS1 release]; [bScr4 release];
        [gTrackedBuffers release];
        [pipelines release];
        [fdev release];
        gguf_close(&previewGguf);
        gguf_close(&second);
        gguf_close(&file);
        printf("ALL PASS\n");
    }
    return 0;
}
