// P1: CPU-only verification harness for ARM64 direct & adaptive GGUF loading.
// Tests:
//   - nano_gguf_keep (src/aarch64/nano_gguf.S): inode identity (no reopen-by-name),
//     error paths, and zero FD leaks via Darwin PROC_PIDLISTFDS.
//   - nano_mtp_pack / packSparse (src/aarch64/nano_mtp_host.S): alternating 2-slot
//     staging, byte-exactness at commit & wait, EINTR/short/EOF/EIO/fcntl/alloc/cmd
//     faults, and zero FD leaks.
//   - Adaptive range preloader (cold 0%, partially resident, warm 100% fast-skip):
//     synthetic temp files in $TMPDIR with msync(MS_INVALIDATE) + mincore(),
//     NEVER touching real GGUF model files or their OS page cache.
//
// Zero GPU, zero service interaction, zero weight cache mutation.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main

// =========================================================================
// Exact Darwin open-FD snapshot via PROC_PIDLISTFDS (zero-tolerance leak check)
// =========================================================================

typedef struct {
    int count;
    int32_t fds[512];
} FdSnap;

static FdSnap snapOpenFds(void) {
    FdSnap s;
    memset(&s, 0, sizeof(s));
    int bufSz = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, NULL, 0);
    if (bufSz <= 0) return s;
    struct proc_fdinfo *info = malloc((size_t)bufSz);
    if (!info) return s;
    int got = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, info, bufSz);
    int n = got / (int)sizeof(struct proc_fdinfo);
    for (int i = 0; i < n && s.count < 512; i++) {
        s.fds[s.count++] = info[i].proc_fd;
    }
    free(info);
    return s;
}

static int compareFdSnaps(const FdSnap *a, const FdSnap *b, const char *ctx, int quiet) {
    if (a->count != b->count || memcmp(a->fds, b->fds, (size_t)a->count * sizeof(int32_t)) != 0) {
        if (!quiet) {
            fprintf(stderr, "FD LEAK in %s: before=%d after=%d\n", ctx, a->count, b->count);
        }
        return 1;
    }
    return 0;
}

// =========================================================================
// Syscall interposition hooks (rewritten in private copy for ASM & C calls)
// =========================================================================

enum FaultMode {
    FLT_NONE = 0,
    FLT_EINTR = 1,
    FLT_SHORT = 2,
    FLT_EINTR_SHORT = 3,
    FLT_EOF = 4,
    FLT_EIO = 5,
    FLT_MINCORE = 6,
};

static atomic_int gFaultMode = FLT_NONE;
static atomic_uint gPreadCalls = 0;
static atomic_size_t gPreadBytes = 0;
static atomic_uint gOpenCalls = 0;
static atomic_uint gEintrHits = 0;
static atomic_uint gShortHits = 0;
static atomic_uint gEofHits = 0;
static atomic_uint gEioHits = 0;
static atomic_int gFaultTargetCall = -1; // inject EOF/EIO on this specific pread index
static int gFailFcntl = 0;
static int gFailAllocAt = -1;
static int gAllocCount = 0;
static int gFailCmdAt = -1;
static int gCmdCount = 0;
static int gMutateStageByte = 0;

static void resetFaultStats(int mode, int targetCall) {
    atomic_store(&gFaultMode, mode);
    atomic_store(&gFaultTargetCall, targetCall);
    atomic_store(&gPreadCalls, 0);
    atomic_store(&gPreadBytes, 0);
    atomic_store(&gOpenCalls, 0);
    atomic_store(&gEintrHits, 0);
    atomic_store(&gShortHits, 0);
    atomic_store(&gEofHits, 0);
    atomic_store(&gEioHits, 0);
    gFailFcntl = 0;
    gFailAllocAt = -1;
    gAllocCount = 0;
    gFailCmdAt = -1;
    gCmdCount = 0;
    gMutateStageByte = 0;
}

ssize_t chk_pread(int fd, void *buf, size_t n, off_t off) {
    unsigned k = atomic_fetch_add(&gPreadCalls, 1);
    int mode = atomic_load(&gFaultMode);
    int target = atomic_load(&gFaultTargetCall);

    if (mode == FLT_EOF && (target < 0 ? (k == 5) : ((int)k == target))) {
        atomic_fetch_add(&gEofHits, 1);
        return 0;
    }
    if (mode == FLT_EIO && (target < 0 ? (k == 5) : ((int)k == target))) {
        atomic_fetch_add(&gEioHits, 1);
        errno = EIO;
        return -1;
    }
    if ((mode == FLT_EINTR || mode == FLT_EINTR_SHORT) && (k % 5 == 2)) {
        atomic_fetch_add(&gEintrHits, 1);
        errno = EINTR;
        return -1;
    }
    if ((mode == FLT_SHORT || mode == FLT_EINTR_SHORT) && (k % 3 == 1) && n > 65536) {
        atomic_fetch_add(&gShortHits, 1);
        n = n / 3;
        if (n < 4096) n = 4096;
    }
    ssize_t r = pread(fd, buf, n, off);
    if (r > 0) atomic_fetch_add(&gPreadBytes, (size_t)r);
    return r;
}

int chk_open(const char *path, int oflag, ...) {
    atomic_fetch_add(&gOpenCalls, 1);
    return open(path, oflag);
}

int chk_mincore(const void *addr, size_t len, char *vec) {
    if (atomic_load(&gFaultMode) == FLT_MINCORE) {
        errno = ENOMEM;
        return -1;
    }
    return mincore(addr, len, vec);
}

// =========================================================================
// Synthetic GGUF v3 shard writer (valid headers + deterministic byte patterns)
// =========================================================================

static uint8_t synthByte(uint32_t shardId, size_t offset) {
    uint64_t x = ((uint64_t)(shardId + 1u) << 40) ^ (uint64_t)offset;
    x ^= x >> 17;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 31;
    return (uint8_t)(x & 0xffu);
}

static void writeU32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void writeU64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void writeStr(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    writeU64(f, n);
    fwrite(s, 1, (size_t)n, f);
}

typedef struct {
    char name[64];
    uint32_t type;
    uint64_t d0, d1;
    size_t nbytes;
    size_t dataRelOff;
} SynthTensor;

static int createSyntheticGguf(const char *path, uint32_t shardId,
                               const SynthTensor *tensors, int nTensors,
                               size_t *dataOffOut, size_t *fileSizeOut) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    // GGUF v3 header: magic "GGUF", version=3, n_tensors, n_kv=1 (general.alignment = 16384)
    fwrite("GGUF", 1, 4, f);
    writeU32(f, 3);
    writeU64(f, (uint64_t)nTensors);
    writeU64(f, 1);
    writeStr(f, "general.alignment");
    writeU32(f, 4); // GGUF_TYPE_UINT32
    writeU32(f, 16384);

    size_t curOff = 0;
    for (int i = 0; i < nTensors; i++) {
        writeStr(f, tensors[i].name);
        writeU32(f, 2); // n_dims = 2
        writeU64(f, tensors[i].d0);
        writeU64(f, tensors[i].d1);
        writeU32(f, tensors[i].type);
        writeU64(f, (uint64_t)curOff);
        curOff = (curOff + tensors[i].nbytes + 31u) & ~(size_t)31u;
    }
    long pos = ftell(f);
    size_t align = 16384; // page-align data_offset for crisp mincore tests
    size_t dataOff = ((size_t)pos + align - 1u) & ~(align - 1u);
    size_t pad = dataOff - (size_t)pos;
    if (pad) {
        uint8_t *z = calloc(1, pad);
        fwrite(z, 1, pad, f);
        free(z);
    }

    // Write deterministic payload per byte using 256 KiB buffer
    size_t bufSz = 262144;
    uint8_t *buf = malloc(bufSz);
    size_t written = 0;
    while (written < curOff) {
        size_t chunk = MIN(bufSz, curOff - written);
        for (size_t j = 0; j < chunk; j++) buf[j] = synthByte(shardId, dataOff + written + j);
        fwrite(buf, 1, chunk, f);
        written += chunk;
    }
    free(buf);
    fflush(f);
    fsync(fileno(f));
    fclose(f);
    if (dataOffOut) *dataOffOut = dataOff;
    if (fileSizeOut) *fileSizeOut = dataOff + curOff;
    return 0;
}

// Drop ALL clean cached pages of a synthetic temp file (never real weights!)
static double measureResidency(const void *base, size_t off, size_t len) {
    size_t page = (size_t)getpagesize();
    size_t skew = off % page;
    size_t span = len + skew;
    size_t npages = (span + page - 1u) / page;
    char *vec = calloc(1, npages);
    if (!vec) return -1.0;
    int rc = mincore((const char *)base + off - skew, span, vec);
    if (rc != 0) { free(vec); return -1.0; }
    size_t res = 0;
    for (size_t i = 0; i < npages; i++) res += (size_t)(vec[i] & 1);
    free(vec);
    return 100.0 * (double)res / (double)npages;
}

static int evictTempFile(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) { close(fd); return -1; }
    int rc = msync(p, (size_t)st.st_size, MS_INVALIDATE);
    double pct = measureResidency(p, 0, (size_t)st.st_size);
    munmap(p, (size_t)st.st_size);
    close(fd);
    return (rc == 0 && pct <= 2.0) ? 0 : -1;
}

static int warmTempRange(const char *path, size_t off, size_t len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    fcntl(fd, F_RDAHEAD, 0); // warm ONLY the exact requested pages, no speculative read-ahead
    char *tmp = malloc(262144);
    size_t done = 0;
    while (done < len) {
        size_t chunk = MIN((size_t)262144, len - done);
        ssize_t r = pread(fd, tmp, chunk, (off_t)(off + done));
        if (r <= 0) { free(tmp); close(fd); return -1; }
        done += (size_t)r;
    }
    free(tmp);
    close(fd);
    return 0;
}

// =========================================================================
// Fake Metal device/queue/command/encoder for packSparse + nano_mtp_pack
// =========================================================================

@interface LoadBuffer : NSObject {
@public
    void *ptr;
    size_t len;
    int mapped;
}
- (NSUInteger)length;
- (void *)contents;
@end

@implementation LoadBuffer
- (NSUInteger)length { return (NSUInteger)len; }
- (void *)contents { return ptr; }
- (void)dealloc {
    if (!mapped && ptr) { free(ptr); ptr = NULL; }
    [super dealloc];
}
@end

@interface LoadKernel : NSObject { @public NSString *name; } @end
@implementation LoadKernel
- (void)dealloc { [name release]; [super dealloc]; }
@end

static int gPackLayersSeen = 0;
static int gPackPayloadMismatch = 0;
static int gPackOverlapErr = 0;
static int gPackEarlyOverwrite = 0;
static LoadBuffer *gInFlightBuf = nil;
static const uint8_t *gInFlightExpected = NULL;
static size_t gInFlightLen = 0;
static const uint8_t *gExpectedLayerPtrs[28];
static size_t gExpectedLayerLens[28];

@interface LoadCommand : NSObject {
@public
    LoadBuffer *bound0;
    NSUInteger off0;
    int layerIdx;
    int failedStatus;
}
@end

@interface LoadEncoder : NSObject {
@public
    LoadCommand *cmd;
    LoadBuffer *b0;
    NSUInteger o0;
}
@end

@implementation LoadEncoder
- (void)setComputePipelineState:(id)p { (void)p; }
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    if (i == 0) { b0 = b; o0 = off; }
}
- (void)setBuffers:(const id *)b offsets:(const NSUInteger *)off withRange:(NSRange)r {
    for (NSUInteger j = 0; j < r.length; j++) {
        if (r.location + j == 0) { b0 = b[j]; o0 = off[j]; }
    }
}
- (void)memoryBarrierWithScope:(NSUInteger)s { (void)s; }
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)g {
    (void)a; (void)g;
    cmd->bound0 = b0;
    cmd->off0 = o0;
    cmd->layerIdx = gPackLayersSeen++;
}
- (void)dispatchThreads:(MTLSize)a threadsPerThreadgroup:(MTLSize)g {
    [self dispatchThreadgroups:a threadsPerThreadgroup:g];
}
- (void)endEncoding {}
@end

@implementation LoadCommand
- (id)computeCommandEncoder {
    LoadEncoder *e = [[[LoadEncoder alloc] init] autorelease];
    e->cmd = self;
    return e;
}
- (void)commit {
    int c = gCmdCount++;
    if (gFailCmdAt >= 0 && c == gFailCmdAt) failedStatus = 1;
    if (layerIdx >= 0 && layerIdx < 28 && bound0) {
        if (gInFlightBuf != nil) gPackOverlapErr++;
        const uint8_t *want = gExpectedLayerPtrs[layerIdx];
        size_t wantLen = gExpectedLayerLens[layerIdx];
        if (gMutateStageByte && layerIdx == 3) {
            ((uint8_t *)bound0->ptr)[off0 + 17] ^= 0xff;
        }
        if (memcmp((const uint8_t *)bound0->ptr + off0, want, wantLen) != 0) {
            gPackPayloadMismatch++;
        }
        gInFlightBuf = bound0;
        gInFlightExpected = want;
        gInFlightLen = wantLen;
    }
}
- (void)waitUntilCompleted {
    if (gInFlightBuf) {
        if (memcmp((const uint8_t *)gInFlightBuf->ptr + off0, gInFlightExpected, gInFlightLen) != 0) {
            gPackEarlyOverwrite++;
        }
        gInFlightBuf = nil;
    }
}
- (NSUInteger)status {
    return failedStatus ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted;
}
@end

@interface LoadDevice : NSObject
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o;
- (id)newCommandQueue;
- (id)commandBufferWithUnretainedReferences;
@end

@implementation LoadDevice
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    (void)o;
    int a = gAllocCount++;
    if (gFailAllocAt >= 0 && a == gFailAllocAt) return nil;
    LoadBuffer *b = [[LoadBuffer alloc] init];
    b->len = (size_t)n;
    b->mapped = 0;
    b->ptr = calloc(1, b->len ? b->len : 1);
    return b;
}
- (id)newCommandQueue { return [self retain]; }
- (id)commandBufferWithUnretainedReferences {
    LoadCommand *c = [[[LoadCommand alloc] init] autorelease];
    c->layerIdx = -1;
    return c;
}
@end

// =========================================================================
// Adaptive dense/up range preloader reference (tested on cold/partial/warm
// + EINTR/short/EOF/EIO/mincore-fail + bounded memory + 0 FD leaks;
// replaceable by Claude's bench/nano_autoload* via --autoload-inc!)
// =========================================================================

#ifdef NANO_AUTOLOAD_TEST_INC
#include NANO_AUTOLOAD_TEST_INC
#else
enum { AL_LANES = 4, AL_CHUNK = 1 << 20 }; // 1 MiB chunks for crisp synthetic tests
typedef struct {
    int fd;
    const char *map;
    size_t off;
    size_t len;
} AdaptiveRange;

typedef struct {
    size_t bytes_read;
    size_t bytes_resident_skipped;
    unsigned chunks_read;
    unsigned chunks_skipped;
    unsigned errors;
    size_t peak_buf_bytes;
} AdaptiveStats;

typedef struct {
    const AdaptiveRange *ranges;
    unsigned n_ranges;
    unsigned next_range;
    size_t at;
    pthread_mutex_t lock;
    AdaptiveStats stats;
    int abort_io;
} AdaptiveCtx;

static int adaptiveReadAll(int fd, char *dst, size_t n, size_t off) {
    while (n > 0) {
        ssize_t k = chk_pread(fd, dst, n, (off_t)off);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return 0;
        dst += k;
        off += (size_t)k;
        n -= (size_t)k;
    }
    return 1;
}

static void *adaptiveWorker(void *arg) {
    AdaptiveCtx *ctx = arg;
    char *scratch = mmap(NULL, AL_CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) {
        pthread_mutex_lock(&ctx->lock);
        ctx->stats.errors++;
        ctx->abort_io = 1;
        pthread_mutex_unlock(&ctx->lock);
        return NULL;
    }
    size_t page = (size_t)getpagesize();
    char vec[AL_CHUNK / 4096 + 4];
    for (;;) {
        pthread_mutex_lock(&ctx->lock);
        if (ctx->abort_io || ctx->next_range >= ctx->n_ranges) {
            pthread_mutex_unlock(&ctx->lock);
            break;
        }
        AdaptiveRange r = ctx->ranges[ctx->next_range];
        size_t off = r.off + ctx->at;
        size_t n = MIN(r.len - ctx->at, (size_t)AL_CHUNK);
        ctx->at += n;
        if (ctx->at == r.len) { ctx->next_range++; ctx->at = 0; }
        pthread_mutex_unlock(&ctx->lock);

        size_t skew = off % page;
        size_t npages = (n + skew + page - 1u) / page;
        size_t have = 0;
        if (chk_mincore(r.map + off - skew, n + skew, vec) == 0) {
            for (size_t i = 0; i < npages; i++) have += (size_t)(vec[i] & 1);
        }
        if (have == npages) {
            pthread_mutex_lock(&ctx->lock);
            ctx->stats.bytes_resident_skipped += n;
            ctx->stats.chunks_skipped++;
            pthread_mutex_unlock(&ctx->lock);
            continue;
        }
        int ok = adaptiveReadAll(r.fd, scratch, n, off);
        pthread_mutex_lock(&ctx->lock);
        if (ok) {
            ctx->stats.bytes_read += n;
            ctx->stats.chunks_read++;
        } else {
            ctx->stats.errors++;
            ctx->abort_io = 1;
        }
        pthread_mutex_unlock(&ctx->lock);
    }
    munmap(scratch, AL_CHUNK);
    return NULL;
}

static AdaptiveStats runAdaptiveLoad(const AdaptiveRange *ranges, unsigned n) {
    AdaptiveCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.ranges = ranges;
    ctx.n_ranges = n;
    pthread_mutex_init(&ctx.lock, NULL);
    ctx.stats.peak_buf_bytes = (size_t)AL_LANES * AL_CHUNK;
    pthread_t th[AL_LANES];
    unsigned started = 0;
    for (unsigned i = 0; i < AL_LANES; i++) {
        if (pthread_create(&th[i], NULL, adaptiveWorker, &ctx) == 0) started++;
    }
    for (unsigned i = 0; i < started; i++) pthread_join(th[i], NULL);
    pthread_mutex_destroy(&ctx.lock);
    return ctx.stats;
}
#endif

// =========================================================================
// Main P1 test driver
// =========================================================================

static void setupPackSparseGraph(const gguf_file_t *g0, const gguf_file_t *g1,
                                 const SynthTensor *t0, const SynthTensor *t1,
                                 uint8_t *expectedCopies[28]) {
    static LoadKernel *packPipe = nil;
    if (!packPipe) { packPipe = [[LoadKernel alloc] init]; packPipe->name = [@"sp_tile_pack" copy]; }
    memset(&sparsePack, 0, sizeof(sparsePack));
    sparsePack.n = 28;
    for (int i = 0; i < 28; i++) {
        const gguf_file_t *g = (i < 14) ? g0 : g1;
        const SynthTensor *t = (i < 14) ? &t0[i] : &t1[i - 14];
        size_t off = g->data_offset + t->dataRelOff;
        LoadBuffer *mb = [[LoadBuffer alloc] init]; // +1 owned by sparsePack until nano_mtp_pack releases it!
        mb->ptr = (char *)g->mmap_base + off;
        mb->len = t->nbytes;
        mb->mapped = 1;
        sparsePack.steps[i].pipeline = (id<MTLComputePipelineState>)packPipe;
        sparsePack.steps[i].threads = 128;
        sparsePack.steps[i].group = 128;
        sparsePack.steps[i].n = 1;
        sparsePack.steps[i].grid = ONE;
        sparsePack.steps[i].args[0] = (Ref){(Buffer)mb, 0, 0};
        gExpectedLayerPtrs[i] = expectedCopies[i];
        gExpectedLayerLens[i] = t->nbytes;
    }
}

static void cleanupUnconsumedSparseBuffers(void) {
    for (unsigned i = 0; i < sparsePack.n; i++) {
        if (sparsePack.steps[i].args[0].b) {
            [sparsePack.steps[i].args[0].b release];
            sparsePack.steps[i].args[0].b = nil;
        }
    }
}

int zeroRoomCb(void) { return 0; }

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: %s <temp_dir>\n", argv[0]);
            return 2;
        }
        const char *dir = argv[1];
        char path0[512], path1[512], badPath[512];
        snprintf(path0, sizeof(path0), "%s/synth_shard0.gguf", dir);
        snprintf(path1, sizeof(path1), "%s/synth_shard1.gguf", dir);
        snprintf(badPath, sizeof(badPath), "%s/bad.gguf", dir);

        // 16 tensors per shard: 14 x 512 KiB down_exps + 1 x 4 MiB dense + 1 x 4 MiB up_exps (~15 MiB/shard)
        SynthTensor t0[16], t1[16];
        size_t rel0 = 0, rel1 = 0;
        for (int i = 0; i < 14; i++) {
            snprintf(t0[i].name, sizeof(t0[i].name), "blk.%d.ffn_down_exps.weight", i);
            t0[i].type = 39; t0[i].d0 = 32768; t0[i].d1 = 32;
            t0[i].nbytes = 524288; t0[i].dataRelOff = rel0; rel0 += t0[i].nbytes;

            snprintf(t1[i].name, sizeof(t1[i].name), "blk.%d.ffn_down_exps.weight", i + 14);
            t1[i].type = 39; t1[i].d0 = 32768; t1[i].d1 = 32;
            t1[i].nbytes = 524288; t1[i].dataRelOff = rel1; rel1 += t1[i].nbytes;
        }
        // Dense (4 MiB BF16) + Up (4,456,448 B MXFP4 = 272 * 16 KiB exact page multiple) on each shard
        size_t upBytes = (size_t)32768 * 256 / 32 * 17; // 4,456,448 B (exact MXFP4 & 16 KiB multiple)
        snprintf(t0[14].name, sizeof(t0[14].name), "blk.0.attn_q.weight");
        t0[14].type = 30; t0[14].d0 = 2048; t0[14].d1 = 1024;
        t0[14].nbytes = 4 * 1024 * 1024; t0[14].dataRelOff = rel0; rel0 += t0[14].nbytes;
        snprintf(t0[15].name, sizeof(t0[15].name), "blk.0.ffn_up_exps.weight");
        t0[15].type = 39; t0[15].d0 = 32768; t0[15].d1 = 256;
        t0[15].nbytes = upBytes; t0[15].dataRelOff = rel0; rel0 += t0[15].nbytes;

        snprintf(t1[14].name, sizeof(t1[14].name), "blk.20.attn_q.weight");
        t1[14].type = 30; t1[14].d0 = 2048; t1[14].d1 = 1024;
        t1[14].nbytes = 4 * 1024 * 1024; t1[14].dataRelOff = rel1; rel1 += t1[14].nbytes;
        snprintf(t1[15].name, sizeof(t1[15].name), "blk.20.ffn_up_exps.weight");
        t1[15].type = 39; t1[15].d0 = 32768; t1[15].d1 = 256;
        t1[15].nbytes = upBytes; t1[15].dataRelOff = rel1; rel1 += t1[15].nbytes;

        size_t doff0 = 0, sz0 = 0, doff1 = 0, sz1 = 0;
        require(createSyntheticGguf(path0, 0, t0, 16, &doff0, &sz0) == 0, "create shard0");
        require(createSyntheticGguf(path1, 1, t1, 16, &doff1, &sz1) == 0, "create shard1");

        // Build independent ground-truth copies for all 28 down layers
        uint8_t *expected[28];
        for (int i = 0; i < 28; i++) {
            uint32_t sid = (i < 14) ? 0u : 1u;
            size_t doff = (i < 14) ? doff0 : doff1;
            const SynthTensor *t = (i < 14) ? &t0[i] : &t1[i - 14];
            expected[i] = malloc(t->nbytes);
            for (size_t j = 0; j < t->nbytes; j++) {
                expected[i][j] = synthByte(sid, doff + t->dataRelOff + j);
            }
        }

        LoadDevice *dev = [[LoadDevice alloc] init];
        gpu = (id<MTLDevice>)dev;
        queue = [gpu newCommandQueue];

        // =================================================================
        // Suite 0: Negative control for FD leak detector
        // =================================================================
        FdSnap fd0 = snapOpenFds();
        int dummyFd = dup(0);
        FdSnap fdLeak = snapOpenFds();
        require(compareFdSnaps(&fd0, &fdLeak, "neg_fd_ctrl", 1) != 0, "FD leak detector failed negative control");
        close(dummyFd);
        FdSnap fdClean = snapOpenFds();
        require(compareFdSnaps(&fd0, &fdClean, "neg_fd_cleanup", 0) == 0, "FD cleanup mismatch");
        printf("PASS Suite 0: PROC_PIDLISTFDS leak detector verified (open_fds=%d, catches 1-fd leak)\n", fd0.count);

        // =================================================================
        // Suite A: nano_gguf_keep error paths + zero FD leaks + no-reopen inode safety
        // =================================================================
        FdSnap fdBeforeA = snapOpenFds();
        // A1: Missing file
        gguf_file_t tmpG;
        int kfd = -1;
        require(nano_gguf_keep(&tmpG, "/nonexistent/path/shard.gguf", &kfd) == -1 && kfd == -1, "missing file");
        // A2: Truncated file (< 24 bytes)
        FILE *bf = fopen(badPath, "wb"); fwrite("GGUF", 1, 4, bf); fclose(bf);
        require(nano_gguf_keep(&tmpG, badPath, &kfd) == -1 && kfd == -1, "truncated file");
        // A3: Bad magic (>= 24 bytes -> passes mmap, fails nano_gguf_parse -> MUST close fd & munmap!)
        bf = fopen(badPath, "wb");
        uint8_t zeros[64] = {0}; fwrite(zeros, 1, sizeof(zeros), bf); fclose(bf);
        require(nano_gguf_keep(&tmpG, badPath, &kfd) == -1 && kfd == -1, "bad magic");
        unlink(badPath);
        FdSnap fdAfterA = snapOpenFds();
        require(compareFdSnaps(&fdBeforeA, &fdAfterA, "Suite A error paths", 0) == 0, "Suite A FD leak");

        // A4: Unlinked/replaced file test (no reopen by path!)
        char replPath[512];
        snprintf(replPath, sizeof(replPath), "%s/replaceable.gguf", dir);
        require(createSyntheticGguf(replPath, 0, t0, 16, NULL, NULL) == 0, "create repl");
        gguf_file_t replG;
        int replFd = -1;
        require(nano_gguf_keep(&replG, replPath, &replFd) == 0 && replFd >= 0, "keep repl");
        // Unlink and replace path with completely different content (different inode!)
        unlink(replPath);
        FILE *rf = fopen(replPath, "wb");
        memset(zeros, 0xEE, sizeof(zeros));
        for (int k = 0; k < 2048; k++) fwrite(zeros, 1, sizeof(zeros), rf);
        fclose(rf);
        // Reading through replFd MUST yield original shard0 bytes, NOT 0xEE!
        uint8_t checkBuf[4096];
        ssize_t got = pread(replFd, checkBuf, sizeof(checkBuf), (off_t)doff0);
        require(got == (ssize_t)sizeof(checkBuf), "pread unlinked inode");
        for (size_t j = 0; j < sizeof(checkBuf); j++) {
            require(checkBuf[j] == synthByte(0, doff0 + j), "replaced file polluted kept fd!");
        }
        close(replFd);
        gguf_close(&replG);
        unlink(replPath);
        fdAfterA = snapOpenFds();
        require(compareFdSnaps(&fdBeforeA, &fdAfterA, "Suite A unlinked inode", 0) == 0, "Suite A unlinked FD leak");
        printf("PASS Suite A: nano_gguf_keep (missing/truncated/bad-magic/unlinked-inode, 0 FD leaks)\n");

        // =================================================================
        // Suite B: packSparse + nano_mtp_pack (all fault modes + FD leaks + negative control)
        // =================================================================
        struct {
            const char *name;
            int faultMode;
            int targetCall;
            int failAllocAt;
            int failCmdAt;
            int expectOk;
        } packCases[] = {
            {"clean_cold",       FLT_NONE,        -1, -1, -1, 1},
            {"eintr_retry",      FLT_EINTR,       -1, -1, -1, 1},
            {"short_read_loop",  FLT_SHORT,       -1, -1, -1, 1},
            {"eintr_plus_short", FLT_EINTR_SHORT, -1, -1, -1, 1},
            {"eof_fallback",     FLT_EOF,          3, -1, -1, 1},
            {"eio_fallback",     FLT_EIO,          5, -1, -1, 1},
            {"alloc_slot0_fail", FLT_NONE,        -1,  0, -1, 1},
            {"alloc_slot1_fail", FLT_NONE,        -1,  1, -1, 1},
            {"cmd_error_status", FLT_NONE,        -1, -1,  4, 0},
        };
        int nPackCases = (int)(sizeof(packCases) / sizeof(packCases[0]));
        for (int ci = 0; ci < nPackCases; ci++) {
            FdSnap fdB0 = snapOpenFds();
            if (ci == 0) {
                require(evictTempFile(path0) == 0 && evictTempFile(path1) == 0, "evict cold temp shards");
            }
            directFD[0] = directFD[1] = -1;
            require(nano_gguf_keep(&file, path0, &directFD[0]) == 0, "open shard0");
            require(nano_gguf_keep(&second, path1, &directFD[1]) == 0, "open shard1");
            setupPackSparseGraph(&file, &second, t0, t1, expected);

            resetFaultStats(packCases[ci].faultMode, packCases[ci].targetCall);
            gFailAllocAt = packCases[ci].failAllocAt;
            gFailCmdAt = packCases[ci].failCmdAt;
            gPackLayersSeen = gPackPayloadMismatch = gPackOverlapErr = gPackEarlyOverwrite = 0;
            gInFlightBuf = nil;

            int ok = packSparse();
            cleanupUnconsumedSparseBuffers();
            gguf_close(&file);
            gguf_close(&second);

            FdSnap fdB1 = snapOpenFds();
            require(ok == packCases[ci].expectOk, packCases[ci].name);
            require(directFD[0] == -1 && directFD[1] == -1, "directFD not closed by packSparse");
            if (gPackPayloadMismatch || gPackOverlapErr || gPackEarlyOverwrite) {
                fprintf(stderr, "FAIL %s: mismatch=%d overlap=%d earlyOverwrite=%d layers=%d preads=%u\n",
                        packCases[ci].name, gPackPayloadMismatch, gPackOverlapErr, gPackEarlyOverwrite,
                        gPackLayersSeen, atomic_load(&gPreadCalls));
            }
            require(gPackPayloadMismatch == 0 && gPackOverlapErr == 0 && gPackEarlyOverwrite == 0,
                    "packSparse payload/overlap/overwrite violation");
            if (packCases[ci].expectOk) require(gPackLayersSeen == 28, "expected 28 layers");
            if (packCases[ci].faultMode == FLT_EINTR || packCases[ci].faultMode == FLT_EINTR_SHORT)
                require(atomic_load(&gEintrHits) > 0, "EINTR was not exercised");
            if (packCases[ci].faultMode == FLT_SHORT || packCases[ci].faultMode == FLT_EINTR_SHORT)
                require(atomic_load(&gShortHits) > 0, "short read was not exercised");
            if (packCases[ci].faultMode == FLT_EOF)
                require(atomic_load(&gEofHits) == 1, "EOF was not exercised");
            if (packCases[ci].faultMode == FLT_EIO)
                require(atomic_load(&gEioHits) == 1, "EIO was not exercised");
            require(compareFdSnaps(&fdB0, &fdB1, packCases[ci].name, 0) == 0, "packSparse FD leak");
        }

        // Negative control on payload checker: flip 1 byte in staged slot -> MUST detect!
        {
            FdSnap fdN0 = snapOpenFds();
            directFD[0] = directFD[1] = -1;
            require(nano_gguf_keep(&file, path0, &directFD[0]) == 0, "neg open0");
            require(nano_gguf_keep(&second, path1, &directFD[1]) == 0, "neg open1");
            setupPackSparseGraph(&file, &second, t0, t1, expected);
            resetFaultStats(FLT_NONE, -1);
            gMutateStageByte = 1;
            gPackLayersSeen = gPackPayloadMismatch = 0;
            gInFlightBuf = nil;
            packSparse();
            cleanupUnconsumedSparseBuffers();
            gguf_close(&file);
            gguf_close(&second);
            require(gPackPayloadMismatch == 1, "negative payload control did not trigger!");
            FdSnap fdN1 = snapOpenFds();
            require(compareFdSnaps(&fdN0, &fdN1, "neg_payload", 0) == 0, "neg_payload FD leak");
        }

        // Stress loop: 10 open/packSparse/close cycles -> 0 FD drift
        {
            FdSnap fdS0 = snapOpenFds();
            for (int iter = 0; iter < 10; iter++) {
                directFD[0] = directFD[1] = -1;
                require(nano_gguf_keep(&file, path0, &directFD[0]) == 0, "stress open0");
                require(nano_gguf_keep(&second, path1, &directFD[1]) == 0, "stress open1");
                setupPackSparseGraph(&file, &second, t0, t1, expected);
                resetFaultStats(FLT_NONE, -1);
                gPackLayersSeen = gPackPayloadMismatch = 0;
                gInFlightBuf = nil;
                require(packSparse() == 1, "stress packSparse");
                cleanupUnconsumedSparseBuffers();
                gguf_close(&file);
                gguf_close(&second);
            }
            FdSnap fdS1 = snapOpenFds();
            require(compareFdSnaps(&fdS0, &fdS1, "stress 10x", 0) == 0, "stress FD leak");
        }
        printf("PASS Suite B: packSparse/nano_mtp_pack (%d fault cases + negative ctrl + 10x stress, 0 FD leaks)\n", nPackCases);

        // =================================================================
        // Suite C: Adaptive dense/up residency loader (cold / partial / warm + faults + no reopen)
        // =================================================================
        FdSnap fdC0 = snapOpenFds();
        // Prepare 4 dense+up ranges (4 x 4 MiB = 16 MiB total, 16 chunks of 1 MiB)
        // C1: COLD (0% resident -> reads all 16 MiB, warms to 100%, 0 reopens)
        require(evictTempFile(path0) == 0 && evictTempFile(path1) == 0, "C1 evict");
        int afd0 = -1, afd1 = -1;
        require(nano_gguf_keep(&file, path0, &afd0) == 0, "C1 open0");
        require(nano_gguf_keep(&second, path1, &afd1) == 0, "C1 open1");
        AdaptiveRange ranges[4] = {
            {afd0, file.mmap_base,   file.data_offset + t0[14].dataRelOff, t0[14].nbytes},
            {afd0, file.mmap_base,   file.data_offset + t0[15].dataRelOff, t0[15].nbytes},
            {afd1, second.mmap_base, second.data_offset + t1[14].dataRelOff, t1[14].nbytes},
            {afd1, second.mmap_base, second.data_offset + t1[15].dataRelOff, t1[15].nbytes},
        };
        size_t shardAdaptiveBytes = t0[14].nbytes + t0[15].nbytes;
        size_t totalAdaptiveBytes = 2 * shardAdaptiveBytes;
        for (int r = 0; r < 4; r++) {
            double pre = measureResidency(ranges[r].map, ranges[r].off, ranges[r].len);
            require(pre <= 2.0, "C1 expected cold range");
        }
        resetFaultStats(FLT_NONE, -1);
        AdaptiveStats stCold = runAdaptiveLoad(ranges, 4);
        require(stCold.errors == 0 && stCold.bytes_read == totalAdaptiveBytes &&
                stCold.bytes_resident_skipped == 0 && atomic_load(&gOpenCalls) == 0,
                "C1 cold load mismatch");
        require(stCold.peak_buf_bytes <= 8ul * 1024 * 1024, "C1 memory bound exceeded");
        for (int r = 0; r < 4; r++) {
            double post = measureResidency(ranges[r].map, ranges[r].off, ranges[r].len);
            require(post >= 99.0, "C1 post residency not warm");
        }

        // C2: WARM (100% resident -> fast skip, 0 pread calls, 0 bytes read!)
        resetFaultStats(FLT_NONE, -1);
        AdaptiveStats stWarm = runAdaptiveLoad(ranges, 4);
        require(stWarm.errors == 0 && stWarm.bytes_read == 0 &&
                stWarm.bytes_resident_skipped == totalAdaptiveBytes &&
                atomic_load(&gPreadCalls) == 0 && atomic_load(&gOpenCalls) == 0,
                "C2 warm fast-skip failed");

        close(afd0); close(afd1);
        gguf_close(&file); gguf_close(&second);

        // C3: PARTIALLY RESIDENT (alternating 1 MiB chunks warm + unaligned sub-page range!)
        require(evictTempFile(path0) == 0 && evictTempFile(path1) == 0, "C3 evict");
        // Warm ranges[0] chunks 0 & 2 (2 MiB warm, 2 MiB cold), warm all of ranges[2] (4 MiB warm)
        require(warmTempRange(path0, doff0 + t0[14].dataRelOff + 0 * (1<<20), 1<<20) == 0, "C3 warm0");
        require(warmTempRange(path0, doff0 + t0[14].dataRelOff + 2 * (1<<20), 1<<20) == 0, "C3 warm2");
        require(warmTempRange(path1, doff1 + t1[14].dataRelOff, 4 * (1<<20)) == 0, "C3 warm r2");
        afd0 = afd1 = -1;
        require(nano_gguf_keep(&file, path0, &afd0) == 0, "C3 open0");
        require(nano_gguf_keep(&second, path1, &afd1) == 0, "C3 open1");
        ranges[0] = (AdaptiveRange){afd0, file.mmap_base,   file.data_offset + t0[14].dataRelOff, t0[14].nbytes};
        ranges[1] = (AdaptiveRange){afd0, file.mmap_base,   file.data_offset + t0[15].dataRelOff, t0[15].nbytes};
        ranges[2] = (AdaptiveRange){afd1, second.mmap_base, second.data_offset + t1[14].dataRelOff, t1[14].nbytes};
        ranges[3] = (AdaptiveRange){afd1, second.mmap_base, second.data_offset + t1[15].dataRelOff, t1[15].nbytes};
        double p0 = measureResidency(ranges[0].map, ranges[0].off, ranges[0].len);
        double p2 = measureResidency(ranges[2].map, ranges[2].off, ranges[2].len);
        require(p0 >= 45.0 && p0 <= 55.0 && p2 >= 99.0, "C3 partial setup check");
        resetFaultStats(FLT_NONE, -1);
        AdaptiveStats stPart = runAdaptiveLoad(ranges, 4);
        // 6 MiB pre-warmed (6 chunks skipped), rest cold (12 chunks read: 2+5+0+5)
        require(stPart.errors == 0 && stPart.chunks_skipped == 6 && stPart.chunks_read == 12 &&
                stPart.bytes_resident_skipped == 6ul * (1<<20) &&
                stPart.bytes_read == totalAdaptiveBytes - 6ul * (1<<20) &&
                atomic_load(&gOpenCalls) == 0, "C3 partial adaptive split mismatch");
        // Verify unaligned sub-page range (offset + 4096, length 500000) after eviction of a single chunk
        close(afd0); close(afd1);
        gguf_close(&file); gguf_close(&second);

        // C3b: Per-shard residency matrix 0/0, 100/0, 0/100, 100/100% (shard 1 MUST still
        // be read when shard 0 is 100% warm and vice versa!)
        for (int s0w = 0; s0w <= 1; s0w++) for (int s1w = 0; s1w <= 1; s1w++) {
            require(evictTempFile(path0) == 0 && evictTempFile(path1) == 0, "C3b evict");
            if (s0w) {
                require(warmTempRange(path0, doff0 + t0[14].dataRelOff, t0[14].nbytes + t0[15].nbytes) == 0, "C3b warm0");
            }
            if (s1w) {
                require(warmTempRange(path1, doff1 + t1[14].dataRelOff, t1[14].nbytes + t1[15].nbytes) == 0, "C3b warm1");
            }
            afd0 = afd1 = -1;
            require(nano_gguf_keep(&file, path0, &afd0) == 0, "C3b open0");
            require(nano_gguf_keep(&second, path1, &afd1) == 0, "C3b open1");
            ranges[0] = (AdaptiveRange){afd0, file.mmap_base,   file.data_offset + t0[14].dataRelOff, t0[14].nbytes};
            ranges[1] = (AdaptiveRange){afd0, file.mmap_base,   file.data_offset + t0[15].dataRelOff, t0[15].nbytes};
            ranges[2] = (AdaptiveRange){afd1, second.mmap_base, second.data_offset + t1[14].dataRelOff, t1[14].nbytes};
            ranges[3] = (AdaptiveRange){afd1, second.mmap_base, second.data_offset + t1[15].dataRelOff, t1[15].nbytes};
            resetFaultStats(FLT_NONE, -1);
            AdaptiveStats stM = runAdaptiveLoad(ranges, 4);
            size_t expSkip = (size_t)(s0w + s1w) * shardAdaptiveBytes;
            size_t expRead = totalAdaptiveBytes - expSkip;
            require(stM.errors == 0 && stM.bytes_resident_skipped == expSkip && stM.bytes_read == expRead &&
                    atomic_load(&gOpenCalls) == 0, "C3b per-shard residency matrix mismatch");
            close(afd0); close(afd1);
            gguf_close(&file); gguf_close(&second);
        }

        // C3c: Single cold 16 KiB page inside a 1 MiB chunk MUST NOT be skipped as warm!
        require(evictTempFile(path0) == 0, "C3c evict");
        // Warm first 1 MiB minus last 16 KiB (63/64 pages warm, 1 page cold)
        require(warmTempRange(path0, doff0 + t0[14].dataRelOff, (1<<20) - 16384) == 0, "C3c warm 63/64");
        afd0 = -1;
        require(nano_gguf_keep(&file, path0, &afd0) == 0, "C3c open0");
        AdaptiveRange rOneCold = {afd0, file.mmap_base, file.data_offset + t0[14].dataRelOff, 1<<20};
        resetFaultStats(FLT_NONE, -1);
        AdaptiveStats stOneCold = runAdaptiveLoad(&rOneCold, 1);
        require(stOneCold.errors == 0 && stOneCold.chunks_read == 1 && stOneCold.chunks_skipped == 0,
                "C3c single cold page falsely skipped!");
        require(measureResidency(rOneCold.map, rOneCold.off, rOneCold.len) >= 99.0, "C3c post warm");
        close(afd0); gguf_close(&file);

        // C4: Unaligned sub-page range + EINTR + short read
        require(evictTempFile(path0) == 0, "C4 evict");
        afd0 = -1;
        require(nano_gguf_keep(&file, path0, &afd0) == 0, "C4 open0");
        AdaptiveRange unaligned = {afd0, file.mmap_base, file.data_offset + t0[14].dataRelOff + 4096, 2500000};
        resetFaultStats(FLT_EINTR_SHORT, -1);
        AdaptiveStats stUnal = runAdaptiveLoad(&unaligned, 1);
        require(stUnal.errors == 0 && stUnal.bytes_read == unaligned.len &&
                atomic_load(&gEintrHits) > 0 && atomic_load(&gShortHits) > 0, "C4 unaligned EINTR+short");
        require(measureResidency(unaligned.map, unaligned.off, unaligned.len) >= 99.0, "C4 unaligned warmed");
        close(afd0); gguf_close(&file);

        // C5: Fault resilience on adaptive load: EOF, EIO, and mincore failure
        int adaptFaults[3] = {FLT_EOF, FLT_EIO, FLT_MINCORE};
        for (int fi = 0; fi < 3; fi++) {
            require(evictTempFile(path0) == 0, "C5 evict");
            afd0 = -1;
            require(nano_gguf_keep(&file, path0, &afd0) == 0, "C5 open0");
            AdaptiveRange rOne = {afd0, file.mmap_base, file.data_offset + t0[14].dataRelOff, t0[14].nbytes};
            resetFaultStats(adaptFaults[fi], 2);
            AdaptiveStats stF = runAdaptiveLoad(&rOne, 1);
            if (adaptFaults[fi] == FLT_MINCORE) {
                // mincore failure MUST NOT falsely skip cold pages -> reads full 4 MiB!
                require(stF.errors == 0 && stF.bytes_read == rOne.len && stF.chunks_skipped == 0,
                        "C5 mincore fail falsely skipped cold read");
            } else {
                // EOF / EIO MUST record error cleanly without hang or crash!
                require(stF.errors >= 1, "C5 EOF/EIO did not report error");
            }
            close(afd0); gguf_close(&file);
        }

        FdSnap fdC1 = snapOpenFds();
        require(compareFdSnaps(&fdC0, &fdC1, "Suite C adaptive", 0) == 0, "Suite C FD leak");
        printf("PASS Suite C: adaptive residency (cold/warm/partial, 0/0..100/100 shard matrix, 1-cold-page, unaligned+EINTR+short, EOF/EIO/mincore, 0 reopens, 0 FD leaks)\n");

#ifdef NANO_LOADCHECK_AUTOLOAD
        // =================================================================
        // Suite D: Direct verification of Claude's bench/nano_autoload.{inc,S}
        //          (autoloadStart -> packSparse [pause/F_NOCACHE/resume] -> finish)
        // =================================================================
        setenv("NANO_AUTOLOAD", "1", 1);
        FdSnap fdD0 = snapOpenFds();

        // D1: Per-shard residency matrix 0/0, 100/0, 0/100, 100/100% through real autoloadStart+packSparse!
        for (int s0w = 0; s0w <= 1; s0w++) for (int s1w = 0; s1w <= 1; s1w++) {
            FdSnap fdM0 = snapOpenFds();
            require(evictTempFile(path0) == 0 && evictTempFile(path1) == 0, "D1 evict");
            if (s0w) require(warmTempRange(path0, doff0 + t0[14].dataRelOff, t0[14].nbytes + t0[15].nbytes) == 0, "D1 w0");
            if (s1w) require(warmTempRange(path1, doff1 + t1[14].dataRelOff, t1[14].nbytes + t1[15].nbytes) == 0, "D1 w1");
            directFD[0] = directFD[1] = -1;
            require(nano_gguf_keep(&file, path0, &directFD[0]) == 0, "D1 open0");
            require(nano_gguf_keep(&second, path1, &directFD[1]) == 0, "D1 open1");
            setupPackSparseGraph(&file, &second, t0, t1, expected);
            resetFaultStats(FLT_NONE, -1);
            gPackLayersSeen = gPackPayloadMismatch = gPackOverlapErr = gPackEarlyOverwrite = 0;
            gInFlightBuf = nil;

            autoloadStart(directFD);
            require(autoload.running != NULL && autoload.n == 6, "D1 autoloadStart plan");
            dispatch_group_t grp = autoload.running;
            int ok = packSparse();
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            dispatch_release(grp);
            autoload.running = NULL;
            cleanupUnconsumedSparseBuffers();
            gguf_close(&file);
            gguf_close(&second);

            size_t expWarm = (size_t)(s0w + s1w) * shardAdaptiveBytes;
            size_t expRead = totalAdaptiveBytes - expWarm;
            require(ok == 1 && gPackLayersSeen == 28 && gPackPayloadMismatch == 0 &&
                    directFD[0] == -1 && directFD[1] == -1 && autoload.failed == 0 &&
                    autoload.warm == expWarm && autoload.read == expRead,
                    "D1 real autoload per-shard matrix mismatch");
            FdSnap fdM1 = snapOpenFds();
            require(compareFdSnaps(&fdM0, &fdM1, "D1 real autoload", 0) == 0, "D1 FD leak");
        }

        // D2: Direct fault injection into ARM64 nano_autoload_lane:
        //     EINTR+short, EOF, EIO, mincore fail, and memory pressure (room()==0 -> failed==2)
        int dFaults[4] = {FLT_EINTR_SHORT, FLT_EOF, FLT_EIO, FLT_MINCORE};
        for (int fi = 0; fi < 4; fi++) {
            FdSnap fdF0 = snapOpenFds();
            require(evictTempFile(path0) == 0 && evictTempFile(path1) == 0, "D2 evict");
            directFD[0] = directFD[1] = -1;
            require(nano_gguf_keep(&file, path0, &directFD[0]) == 0, "D2 open0");
            require(nano_gguf_keep(&second, path1, &directFD[1]) == 0, "D2 open1");
            setupPackSparseGraph(&file, &second, t0, t1, expected);
            // Run packSparse cleanly first (pausing autoload), then inject fault into resumed autoload lanes!
            resetFaultStats(FLT_NONE, -1);
            gPackLayersSeen = gPackPayloadMismatch = 0;
            gInFlightBuf = nil;

            autoloadStart(directFD);
            autoloadPause();
            dispatch_group_t grp = autoload.running;
            // Rewind autoload to chunk 0 and inject target fault exclusively into nano_autoload_lane!
            autoload.next = 0; autoload.read = 0; autoload.warm = 0; autoload.failed = 0;
            require(evictTempFile(path0) == 0 && evictTempFile(path1) == 0, "D2 re-evict");
            resetFaultStats(dFaults[fi], 1);
            int taken = autoloadResume();
            require(taken == 1, "D2 autoloadResume");
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            dispatch_release(grp);
            autoload.running = NULL;
            cleanupUnconsumedSparseBuffers();
            gguf_close(&file);
            gguf_close(&second);

            require(directFD[0] == -1 && directFD[1] == -1, "D2 fds not closed");
            if (dFaults[fi] == FLT_EINTR_SHORT) {
                require(autoload.failed == 0 && autoload.read == totalAdaptiveBytes &&
                        atomic_load(&gEintrHits) > 0 && atomic_load(&gShortHits) > 0, "D2 EINTR+short");
            } else if (dFaults[fi] == FLT_MINCORE) {
                require(autoload.failed == 0 && autoload.read == totalAdaptiveBytes && autoload.warm == 0, "D2 mincore fail");
            } else {
                require(autoload.failed == 1, "D2 EOF/EIO expected failed==1");
            }
            FdSnap fdF1 = snapOpenFds();
            require(compareFdSnaps(&fdF0, &fdF1, "D2 autoload fault", 0) == 0, "D2 FD leak");
        }
        // D3: Memory pressure callback (room() == 0 -> failed == 2, 0 bytes read, 0 FD leaks)
        {
            FdSnap fdP0 = snapOpenFds();
            require(evictTempFile(path0) == 0 && evictTempFile(path1) == 0, "D3 evict");
            directFD[0] = directFD[1] = -1;
            require(nano_gguf_keep(&file, path0, &directFD[0]) == 0, "D3 open0");
            require(nano_gguf_keep(&second, path1, &directFD[1]) == 0, "D3 open1");
            resetFaultStats(FLT_NONE, -1);
            autoloadStart(directFD);
            autoloadPause();
            dispatch_group_t grp = autoload.running;
            autoload.next = 0; autoload.read = 0; autoload.warm = 0; autoload.failed = 0;
            extern int zeroRoomCb(void);
            autoload.room = zeroRoomCb;
            require(autoloadResume() == 1, "D3 resume");
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            dispatch_release(grp);
            autoload.running = NULL;
            gguf_close(&file);
            gguf_close(&second);
            require(autoload.failed == 2 && directFD[0] == -1 && directFD[1] == -1, "D3 pressure failed!=2");
            FdSnap fdP1 = snapOpenFds();
            require(compareFdSnaps(&fdP0, &fdP1, "D3 pressure", 0) == 0, "D3 FD leak");
        }
        FdSnap fdD1 = snapOpenFds();
        require(compareFdSnaps(&fdD0, &fdD1, "Suite D autoload", 0) == 0, "Suite D FD leak");
        printf("PASS Suite D: real bench/nano_autoload.{inc,S} (0/0..100/100 matrix, EINTR+short, EOF, EIO, mincore-fail, memory-pressure, pause/resume+packSparse, 0 FD leaks)\n");
#endif

        // Teardown
        for (int i = 0; i < 28; i++) free(expected[i]);
        [queue release];
        [dev release];
        unlink(path0);
        unlink(path1);
        printf("ALL P1 LOADCHECK PASSED\n");
    }
    return 0;
}
