// CPU-only differential test for ARM64 ASM buildDraft vs C NANO_DISPATCH_REFERENCE.
// Compiles src/metal/nano.m twice (like nano_slice_test.m):
//   - reference: -DNANO_DISPATCH_REFERENCE (pure C buildDraft / dfWeight / dfConfig)
//   - native:    production build (uses ASM nano_build_draft when wired into nano_draft.inc)
// Calls buildDraft(emb, output) directly after compile(0) on a pure-CPU FakeDevice
// (zero Metal/GPU). Hashes all 81 BF16 weight payloads LIVE inside newBufferWithBytes:
// (safe when ASM unmaps the safetensors file before returning!) and compares:
//   - all allocations in order (81 weights + scratch/KV/config buffers, lengths, options)
//   - every dfConfig 8-byte payload
//   - full byte-content hash + head/tail of every one of the 81 BF16 weight projections
//   - every Step of contextGraph and draftGraph (pipeline, threads, group, grid, args/Ref)
//   - taps, proposals, selector, predBook, succBook Refs
#ifdef NANO_DISPATCH_REFERENCE
#define SIDE(name) reference_##name
#else
#define SIDE(name) native_##name
#endif
#define main SIDE(main)
#include "../src/metal/nano.m"
#undef main
#include <sys/mman.h>

// Canonical snapshot structs shared between reference.o and native.o
typedef struct {
    uint64_t tag;         // 1..N allocation order, or 0xE001/E002/E003 for params/emb/output
    uint64_t length;
    uint64_t options;
    uint64_t hash;        // full content hash for weights (computed live in newBufferWithBytes:)
    uint64_t head8;       // first 8 bytes (weights) or cfg[0..1] (8-byte config buffers)
    uint64_t tail8;       // last 8 bytes (weights)
    unsigned isWeight;
} BufSnap;

typedef struct {
    BufSnap buf;
    size_t off;
    size_t stride;
} RefSnap;

typedef struct {
    uint64_t pipelineTag;
    unsigned category;
    unsigned threads, group, n;
    unsigned grid;
    unsigned char skipShort, parallel;
    RefSnap args[8];
} StepSnap;

typedef struct {
    StepSnap steps[256];
    unsigned n;
} GraphSnap;

typedef struct {
    GraphSnap context;
    GraphSnap draft;
    RefSnap taps, proposals, selector, predBook, succBook;
    BufSnap allocs[256];
    unsigned allocCount;
    unsigned weightCount;
    uint64_t weightTotalBytes;
} DraftSnap;

@interface BDDevice : NSObject {
@public
    uint64_t nextTag;
    BufSnap allocs[256];
    unsigned allocCount;
    unsigned weightCount;
    uint64_t weightTotalBytes;
    NSMutableArray *liveBuffers;
}
- (id)makeSentinelBufferWithTag:(uint64_t)t length:(NSUInteger)n;
@end

@interface BDBuffer : NSObject {
@public
    BufSnap snap;
    void *mapped; // non-NULL only for newBufferWithLength: (munmapped in dealloc)
}
@end

@interface BDPipeline : NSObject {
@public
    uint64_t tag;
}
@end

static BufSnap snapOfBuffer(id b) {
    if (!b) {
        BufSnap z = {0};
        return z;
    }
    BDBuffer *fb = (BDBuffer *)b;
    BufSnap s = fb->snap;
    // Capture 8-byte config buffer contents written via dfConfig after allocation.
    if (!s.isWeight && fb->mapped && s.length == 8) {
        uint64_t w = 0;
        memcpy(&w, fb->mapped, 8);
        s.head8 = w;
    }
    return s;
}

static RefSnap snapOfRef(Ref r) {
    RefSnap rs;
    rs.buf = snapOfBuffer(r.b);
    rs.off = r.off;
    rs.stride = r.stride;
    return rs;
}

static void snapOfGraph(const Graph *g, GraphSnap *out) {
    require(g->n <= 256, "draft graph exceeded snapshot capacity");
    out->n = g->n;
    for (unsigned i = 0; i < g->n; i++) {
        const Step *s = &g->steps[i];
        StepSnap *d = &out->steps[i];
        memset(d, 0, sizeof(*d));
        d->pipelineTag = s->pipeline ? ((BDPipeline *)s->pipeline)->tag : 0;
        d->category = s->category;
        d->threads = s->threads;
        d->group = s->group;
        d->n = s->n;
        d->grid = (unsigned)s->grid;
        d->skipShort = s->skipShort;
        d->parallel = s->parallel;
        for (unsigned b = 0; b < s->n && b < 8; b++) {
            d->args[b] = snapOfRef(s->args[b]);
        }
    }
}

void SIDE(run_build_draft)(const char *path, id device, DraftSnap *out) {
    gpu = device;
    draftPath = path;
    compile(0);

    BDDevice *dev = (BDDevice *)device;
    // Provide initialized params, emb, output with fixed sentinel tags & non-zero offsets.
    params = (Ref){[dev makeSentinelBufferWithTag:0xE001ULL length:BATCH * 8 + 16], 0, 0};
    Ref emb    = {[dev makeSentinelBufferWithTag:0xE002ULL length:3072ULL * 262144 * 2], 128, 0};
    Ref output = {[dev makeSentinelBufferWithTag:0xE003ULL length:3072ULL * 262144 * 2], 256, 0};

    contextGraph.n = 0;
    draftGraph.n = 0;
    taps = proposals = selector = predBook = succBook = (Ref){nil, 0, 0};

    buildDraft(emb, output);

    memset(out, 0, sizeof(*out));
    snapOfGraph(&contextGraph, &out->context);
    snapOfGraph(&draftGraph, &out->draft);
    out->taps = snapOfRef(taps);
    out->proposals = snapOfRef(proposals);
    out->selector = snapOfRef(selector);
    out->predBook = snapOfRef(predBook);
    out->succBook = snapOfRef(succBook);

    // Refresh all recorded allocations (so 8-byte dfConfig contents written after allocation are captured).
    out->allocCount = dev->allocCount;
    out->weightCount = dev->weightCount;
    out->weightTotalBytes = dev->weightTotalBytes;
    for (unsigned i = 0; i < dev->allocCount && i < 256; i++) {
        out->allocs[i] = snapOfBuffer(dev->liveBuffers[i]);
    }
}

#ifndef NANO_DISPATCH_REFERENCE
extern void reference_run_build_draft(const char *path, id device, DraftSnap *out);

// Fast 64-bit word hash over the entire buffer (hashes 1.84 GB in ~60 ms on Apple Silicon).
static uint64_t hashBytes(const void *ptr, size_t n) {
    const uint8_t *p = (const uint8_t *)ptr;
    uint64_t h1 = 14695981039346656037ULL ^ n;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    size_t i = 0;
    while (i + 16 <= n) {
        uint64_t a, b;
        memcpy(&a, p + i, 8);
        memcpy(&b, p + i + 8, 8);
        h1 = (h1 ^ a) * 1099511628211ULL;
        h2 = (h2 ^ b) * 0xbf58476d1ce4e5b9ULL;
        i += 16;
    }
    while (i < n) {
        h1 = (h1 ^ p[i++]) * 1099511628211ULL;
    }
    h1 ^= h2 + (h1 >> 33);
    h1 *= 0xff51afd7ed558ccdULL;
    return h1 ^ (h1 >> 33);
}

@implementation BDBuffer
- (void)dealloc {
    if (mapped) munmap(mapped, snap.length);
    [super dealloc];
}
- (NSUInteger)length { return (NSUInteger)snap.length; }
- (void *)contents { return mapped; }
@end

@implementation BDPipeline
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
@end

@implementation BDDevice
- (instancetype)init {
    self = [super init];
    if (self) {
        liveBuffers = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc {
    [liveBuffers release];
    [super dealloc];
}
- (id)makeSentinelBufferWithTag:(uint64_t)t length:(NSUInteger)n {
    BDBuffer *b = [[[BDBuffer alloc] init] autorelease];
    b->snap.tag = t;
    b->snap.length = n;
    b->snap.options = MTLResourceStorageModeShared;
    return b;
}
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    void *p = mmap(NULL, n ? n : 16, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    require(p != MAP_FAILED, "fake mmap");
    BDBuffer *b = [[BDBuffer alloc] init];
    b->mapped = p;
    b->snap.tag = ++nextTag;
    b->snap.length = n;
    b->snap.options = o;
    b->snap.isWeight = 0;
    require(allocCount < 256, "too many draft buffers");
    allocs[allocCount++] = b->snap;
    [liveBuffers addObject:b];
    return b; // +1 owned like real Metal
}
- (id)newBufferWithBytes:(const void *)ptr length:(NSUInteger)n options:(NSUInteger)o {
    require(ptr != NULL && n > 0, "null/empty weight buffer");
    BDBuffer *b = [[BDBuffer alloc] init];
    b->mapped = NULL; // NEVER store ptr: safetensors mmap may be unmapped before buildDraft returns!
    b->snap.tag = ++nextTag;
    b->snap.length = n;
    b->snap.options = o;
    b->snap.isWeight = 1;
    b->snap.hash = hashBytes(ptr, n);
    size_t hlen = n < 8 ? n : 8;
    memcpy(&b->snap.head8, ptr, hlen);
    memcpy(&b->snap.tail8, (const uint8_t *)ptr + n - hlen, hlen);
    require(allocCount < 256, "too many draft buffers");
    allocs[allocCount++] = b->snap;
    weightCount++;
    weightTotalBytes += n;
    [liveBuffers addObject:b];
    return b; // +1 owned like real Metal
}
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e {
    (void)s; (void)o; (void)e;
    return [self retain];
}
- (id)newFunctionWithName:(NSString *)name {
    BDPipeline *p = [[BDPipeline alloc] init];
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

static int compareSnaps(const DraftSnap *a, const DraftSnap *b, int fatal) {
    if (a->allocCount != b->allocCount || a->weightCount != b->weightCount ||
        a->weightTotalBytes != b->weightTotalBytes) {
        if (fatal) {
            fprintf(stderr, "ALLOC SUMMARY MISMATCH: ref=(%u allocs, %u weights, %llu B) "
                            "native=(%u allocs, %u weights, %llu B)\n",
                    a->allocCount, a->weightCount, (unsigned long long)a->weightTotalBytes,
                    b->allocCount, b->weightCount, (unsigned long long)b->weightTotalBytes);
            exit(1);
        }
        return 0;
    }
    for (unsigned i = 0; i < a->allocCount; i++) {
        if (memcmp(&a->allocs[i], &b->allocs[i], sizeof(BufSnap)) != 0) {
            if (fatal) {
                fprintf(stderr, "ALLOC[%u] MISMATCH: ref(tag=%llu len=%llu w=%u hash=%llx h8=%llx) "
                                "native(tag=%llu len=%llu w=%u hash=%llx h8=%llx)\n",
                        i, (unsigned long long)a->allocs[i].tag, (unsigned long long)a->allocs[i].length,
                        a->allocs[i].isWeight, (unsigned long long)a->allocs[i].hash,
                        (unsigned long long)a->allocs[i].head8,
                        (unsigned long long)b->allocs[i].tag, (unsigned long long)b->allocs[i].length,
                        b->allocs[i].isWeight, (unsigned long long)b->allocs[i].hash,
                        (unsigned long long)b->allocs[i].head8);
                exit(1);
            }
            return 0;
        }
    }
    const char *gnames[2] = {"contextGraph", "draftGraph"};
    const GraphSnap *ga[2] = {&a->context, &a->draft};
    const GraphSnap *gb[2] = {&b->context, &b->draft};
    for (int gi = 0; gi < 2; gi++) {
        if (ga[gi]->n != gb[gi]->n) {
            if (fatal) {
                fprintf(stderr, "%s.n MISMATCH: ref=%u native=%u\n", gnames[gi], ga[gi]->n, gb[gi]->n);
                exit(1);
            }
            return 0;
        }
        for (unsigned si = 0; si < ga[gi]->n; si++) {
            if (memcmp(&ga[gi]->steps[si], &gb[gi]->steps[si], sizeof(StepSnap)) != 0) {
                if (fatal) {
                    const StepSnap *sa = &ga[gi]->steps[si], *sb = &gb[gi]->steps[si];
                    fprintf(stderr, "%s.steps[%u] MISMATCH: ref(pipe=%llx t=%u g=%u n=%u grid=%u) "
                                    "native(pipe=%llx t=%u g=%u n=%u grid=%u)\n",
                            gnames[gi], si,
                            (unsigned long long)sa->pipelineTag, sa->threads, sa->group, sa->n, sa->grid,
                            (unsigned long long)sb->pipelineTag, sb->threads, sb->group, sb->n, sb->grid);
                    for (unsigned k = 0; k < sa->n && k < 8; k++) {
                        if (memcmp(&sa->args[k], &sb->args[k], sizeof(RefSnap)) != 0) {
                            fprintf(stderr, "  arg[%u]: ref(tag=%llu len=%llu off=%zu hash=%llx h8=%llx) "
                                            "native(tag=%llu len=%llu off=%zu hash=%llx h8=%llx)\n",
                                    k, (unsigned long long)sa->args[k].buf.tag,
                                    (unsigned long long)sa->args[k].buf.length, sa->args[k].off,
                                    (unsigned long long)sa->args[k].buf.hash,
                                    (unsigned long long)sa->args[k].buf.head8,
                                    (unsigned long long)sb->args[k].buf.tag,
                                    (unsigned long long)sb->args[k].buf.length, sb->args[k].off,
                                    (unsigned long long)sb->args[k].buf.hash,
                                    (unsigned long long)sb->args[k].buf.head8);
                        }
                    }
                    exit(1);
                }
                return 0;
            }
        }
    }
    const char *rnames[5] = {"taps", "proposals", "selector", "predBook", "succBook"};
    const RefSnap *ra[5] = {&a->taps, &a->proposals, &a->selector, &a->predBook, &a->succBook};
    const RefSnap *rb[5] = {&b->taps, &b->proposals, &b->selector, &b->predBook, &b->succBook};
    for (int ri = 0; ri < 5; ri++) {
        if (memcmp(ra[ri], rb[ri], sizeof(RefSnap)) != 0) {
            if (fatal) {
                fprintf(stderr, "%s MISMATCH: ref(tag=%llu len=%llu off=%zu hash=%llx) "
                                "native(tag=%llu len=%llu off=%zu hash=%llx)\n",
                        rnames[ri],
                        (unsigned long long)ra[ri]->buf.tag, (unsigned long long)ra[ri]->buf.length,
                        ra[ri]->off, (unsigned long long)ra[ri]->buf.hash,
                        (unsigned long long)rb[ri]->buf.tag, (unsigned long long)rb[ri]->buf.length,
                        rb[ri]->off, (unsigned long long)rb[ri]->buf.hash);
                exit(1);
            }
            return 0;
        }
    }
    return 1;
}

static void negativeControl(const DraftSnap *base) {
    DraftSnap *m = (DraftSnap *)malloc(sizeof(DraftSnap));
    require(m != NULL, "oom");
    *m = *base;
    require(compareSnaps(base, m, 0) == 1, "neg base");

    // 1. Perturb pipeline tag
    m->draft.steps[0].pipelineTag ^= 1;
    require(compareSnaps(base, m, 0) == 0, "neg pipeline");
    m->draft.steps[0].pipelineTag ^= 1;

    // 2. Perturb grid
    m->context.steps[0].grid ^= 1;
    require(compareSnaps(base, m, 0) == 0, "neg grid");
    m->context.steps[0].grid ^= 1;

    // 3. Perturb dfConfig 8-byte payload
    m->context.steps[0].args[0].buf.head8 ^= 1;
    require(compareSnaps(base, m, 0) == 0, "neg config");
    m->context.steps[0].args[0].buf.head8 ^= 1;

    // 4. Perturb one BF16 weight hash
    unsigned wi = 0;
    while (wi < m->allocCount && !m->allocs[wi].isWeight) wi++;
    require(wi < m->allocCount, "no weight");
    m->allocs[wi].hash ^= 1;
    require(compareSnaps(base, m, 0) == 0, "neg weight hash");
    m->allocs[wi].hash ^= 1;

    // 5. Perturb Ref.off
    m->draft.steps[0].args[0].off += 4;
    require(compareSnaps(base, m, 0) == 0, "neg off");
    m->draft.steps[0].args[0].off -= 4;

    // 6. Perturb predBook tag
    m->predBook.buf.tag += 1;
    require(compareSnaps(base, m, 0) == 0, "neg predBook");
    m->predBook.buf.tag -= 1;

    require(compareSnaps(base, m, 0) == 1, "neg restore");
    free(m);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) {
            fprintf(stderr, "usage: %s dflash2/model.safetensors\n", argv[0]);
            return 2;
        }
        const char *path = argv[1];
        DraftSnap *refSnap = (DraftSnap *)calloc(1, sizeof(DraftSnap));
        DraftSnap *natSnap = (DraftSnap *)calloc(1, sizeof(DraftSnap));
        require(refSnap && natSnap, "oom");

        BDDevice *devRef = [[BDDevice alloc] init];
        BDDevice *devNat = [[BDDevice alloc] init];

        reference_run_build_draft(path, devRef, refSnap);
        native_run_build_draft(path, devNat, natSnap);

        compareSnaps(refSnap, natSnap, 1);

        // Structural sanity invariants on TensorFold Nano DFlash2
        require(natSnap->weightCount == 81, "expected 81 BF16 draft weights");
        require(natSnap->weightTotalBytes == 1843449008ULL - 8ULL - 8872ULL, "unexpected total BF16 weight bytes");
        require(natSnap->context.n == 17, "expected 17 contextGraph steps");
        require(natSnap->draft.n == 99, "expected 99 draftGraph steps");
        require(natSnap->taps.buf.length == (uint64_t)(BATCH * 15360 / 2) * 4, "taps size");
        require(natSnap->proposals.buf.length == (uint64_t)(16 * DRAFT_VOCAB / 2) * 4, "proposals size");
        require(natSnap->selector.buf.length == (uint64_t)(16 * 128) * 4, "selector size");
        require(natSnap->predBook.buf.isWeight && natSnap->predBook.buf.length == 262144ULL * 256 * 2, "predBook");
        require(natSnap->succBook.buf.isWeight && natSnap->succBook.buf.length == 262144ULL * 256 * 2, "succBook");
        // Verify emb & output offsets survived intact in draftGraph
        require(natSnap->draft.steps[0].args[0].buf.tag == 0xE002ULL && natSnap->draft.steps[0].args[0].off == 128, "emb Ref");
        require(natSnap->draft.steps[natSnap->draft.n - 2].args[1].buf.tag == 0xE003ULL &&
                natSnap->draft.steps[natSnap->draft.n - 2].args[1].off == 256, "output Ref");

        negativeControl(natSnap);

        unsigned cfgCount = 0;
        for (unsigned i = 0; i < natSnap->allocCount; i++)
            if (!natSnap->allocs[i].isWeight && natSnap->allocs[i].length == 8) cfgCount++;

        printf("buildDraft differential: PASS (0 mismatches)\n");
        printf("  allocs=%u (weights=%u, total=%llu B, configs=%u, scratch/KV=%u)\n",
               natSnap->allocCount, natSnap->weightCount,
               (unsigned long long)natSnap->weightTotalBytes, cfgCount,
               natSnap->allocCount - natSnap->weightCount - cfgCount);
        printf("  contextGraph=%u steps, draftGraph=%u steps\n",
               natSnap->context.n, natSnap->draft.n);
        printf("  taps=%llu B, proposals=%llu B, selector=%llu B, predBook=%llu B, succBook=%llu B\n",
               (unsigned long long)natSnap->taps.buf.length,
               (unsigned long long)natSnap->proposals.buf.length,
               (unsigned long long)natSnap->selector.buf.length,
               (unsigned long long)natSnap->predBook.buf.length,
               (unsigned long long)natSnap->succBook.buf.length);
        printf("  negative control: ok (6/6 perturbations caught)\n");

        [devRef release];
        [devNat release];
        free(refSnap);
        free(natSnap);
    }
    return 0;
}
#endif
