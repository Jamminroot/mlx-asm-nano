// CPU-only differential test for ARM64 ASM lookup() and weight() (bench/nano_weight.{S,inc}).
// Links REAL gguf_open / gguf_find_tensor / nano_gguf_parse / nano_tensor_name and tests:
//   1. Every tensor in both real Unsloth UD-Q8_K_XL GGUF shards (CPU mmap only, FakeDevice)
//   2. Missing / layer-specific find() probes across layers 0..39 and -1
//   3. All error paths (-1..-6): name overflow, missing, type/ndims/dims mismatch,
//      64-bit arithmetic/offset/bounds overflow, page==0, nil Metal buffer
//   4. PROT_NONE guard pages, AAPCS64 callee-saved preservation + dirty upper-32 args
//   5. Negative control
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/gguf.h"
#include <assert.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef id<MTLBuffer> Buffer;
typedef struct { Buffer b; size_t off, stride; } Ref;

// Minimal globals + require() so we can #include "nano_weight.inc" directly!
static gguf_file_t file, second;
static int layer = -1;
static id<MTLDevice> gpu = nil;
static int g_require_failed = 0;
static const char *g_require_msg = NULL;

static void require(int ok, const char *msg) {
    if (!ok) {
        g_require_failed = 1;
        g_require_msg = msg;
        fprintf(stderr, "UNEXPECTED require failure: %s\n", msg);
        exit(1);
    }
}

#include "../src/metal/nano_weight.inc"

extern size_t nano_tensor_name(const char *, int, char *, size_t);

// Pure-CPU FakeBuffer & FakeDevice (zero Metal/GPU calls).
@interface FakeBuffer : NSObject {
@public
    void *ptr;
    NSUInteger len;
    MTLResourceOptions opts;
    int hadDeallocator;
}
@end
@implementation FakeBuffer
@end

@interface FakeDevice : NSObject {
@public
    int failNext;
    unsigned calls;
    void *lastPtr;
    NSUInteger lastLen;
    MTLResourceOptions lastOpts;
    int lastDealloc;
}
- (void)reset;
@end

@implementation FakeDevice
- (void)reset {
    failNext = 0;
    calls = 0;
    lastPtr = NULL;
    lastLen = 0;
    lastOpts = (MTLResourceOptions)0xdead;
    lastDealloc = -1;
}
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer
                                   length:(NSUInteger)length
                                  options:(MTLResourceOptions)options
                              deallocator:(void (^)(void *, NSUInteger))deallocator {
    calls++;
    lastPtr = pointer;
    lastLen = length;
    lastOpts = options;
    lastDealloc = (deallocator != nil);
    if (failNext) return nil;
    FakeBuffer *b = [[FakeBuffer alloc] init];
    b->ptr = pointer;
    b->len = length;
    b->opts = options;
    b->hadDeallocator = (deallocator != nil);
    return (id<MTLBuffer>)b;
}
@end

// Independent C reference copied from src/metal/nano.m:192-214.
static int ref_lookup(const gguf_file_t *f1, const gguf_file_t *f2,
                      const char *name, int lyr,
                      const gguf_tensor_t **t_out, const gguf_file_t **g_out) {
    char key[128];
    if (nano_tensor_name(name, lyr, key, sizeof(key)) >= sizeof(key)) {
        if (t_out) *t_out = NULL;
        if (g_out) *g_out = NULL;
        return -1;
    }
    const gguf_tensor_t *t = f1 ? gguf_find_tensor(f1, key) : NULL;
    if (t) {
        if (t_out) *t_out = t;
        if (g_out) *g_out = f1;
        return 1;
    }
    t = f2 ? gguf_find_tensor(f2, key) : NULL;
    if (t) {
        if (t_out) *t_out = t;
        if (g_out) *g_out = f2;
        return 2;
    }
    if (t_out) *t_out = NULL;
    if (g_out) *g_out = f2;
    return 0;
}

static int ref_weight_plan(const gguf_file_t *f1, const gguf_file_t *f2,
                           const char *name, int lyr, unsigned type,
                           const size_t shape[3], size_t page, NanoWeightMap *out) {
    const gguf_tensor_t *t = NULL;
    const gguf_file_t *g = NULL;
    int rc = ref_lookup(f1, f2, name, lyr, &t, &g);
    if (rc < 0) return -1;
    if (rc == 0) return -2;

    size_t k = shape[0], n = shape[1], e = shape[2];
    if (!(t->ggml_type == type && t->ndims <= 4 && t->dims[0] == k &&
          (t->dims[1] ? t->dims[1] : 1) == n &&
          (t->dims[2] ? t->dims[2] : 1) == e &&
          t->dims[3] <= 1)) {
        return -3;
    }
    __uint128_t elems = (__uint128_t)k * n;
    if (elems > UINT64_MAX) return -4;
    elems *= e;
    if (elems > UINT64_MAX) return -4;
    __uint128_t bytes128 = (type == 39)
        ? (elems / 32) * 17
        : elems * (type == 0 ? 4 : 2);
    if (bytes128 > UINT64_MAX) return -4;
    size_t bytes = (size_t)bytes128;

    if (page == 0) return -5;
    size_t off = g->data_offset + t->offset;
    if (off < g->data_offset || off > g->mmap_size || bytes > g->mmap_size - off) return -4;
    size_t delta = off % page;
    __uint128_t sum = (__uint128_t)bytes + delta + (page - 1);
    if (sum > UINT64_MAX) return -4;
    size_t len = (size_t)(sum / page) * page;
    void *base = (char *)g->mmap_base + (off - delta);
    if (out) *out = (NanoWeightMap){base, len, delta, bytes};
    return 0;
}

static uint64_t g_real_checks = 0;
static uint64_t g_synth_checks = 0;
static uint64_t g_abi_checks = 0;

// Parse a full GGUF tensor name into (layer, short_name) compatible with lookup().
// Returns 1 if representable by lookup(), 0 otherwise.
static int split_gguf_name(const char *full, int *out_layer, char *short_buf, size_t cap) {
    if (strncmp(full, "blk.", 4) == 0) {
        char *endp = NULL;
        long lyr = strtol(full + 4, &endp, 10);
        if (!endp || *endp != '.') return 0;
        const char *rest = endp + 1;
        size_t rlen = strlen(rest);
        if (strstr(rest, ".bias")) {
            if (rlen + 1 > cap) return 0;
            memcpy(short_buf, rest, rlen + 1);
        } else if (rlen > 7 && strcmp(rest + rlen - 7, ".weight") == 0) {
            size_t slen = rlen - 7;
            if (slen + 1 > cap) return 0;
            memcpy(short_buf, rest, slen);
            short_buf[slen] = '\0';
        } else {
            return 0;
        }
        *out_layer = (int)lyr;
        return 1;
    }
    size_t flen = strlen(full);
    if (flen > 7 && strcmp(full + flen - 7, ".weight") == 0) {
        size_t slen = flen - 7;
        if (slen + 1 > cap) return 0;
        memcpy(short_buf, full, slen);
        short_buf[slen] = '\0';
        *out_layer = -1;
        return 1;
    }
    return 0;
}

static void test_real_shards(const char *s1, const char *s2) {
    assert(gguf_open(&file, s1) == 0);
    assert(gguf_open(&second, s2) == 0);
    assert(file.n_tensors > 0 && second.n_tensors > 0);

    FakeDevice *dev = [[FakeDevice alloc] init];
    gpu = (id<MTLDevice>)dev;
    size_t page = (size_t)getpagesize();

    unsigned shard1_hits = 0, shard2_hits = 0;
    const gguf_file_t *shards[2] = {&file, &second};

    // 1. Differential over EVERY tensor in BOTH real shards!
    for (int si = 0; si < 2; si++) {
        const gguf_file_t *sh = shards[si];
        for (uint64_t ti = 0; ti < sh->n_tensors; ti++) {
            const gguf_tensor_t *t = &sh->tensors[ti];
            int lyr = -1;
            char short_name[128];
            if (!split_gguf_name(t->name, &lyr, short_name, sizeof(short_name))) continue;

            // Only test types supported by nano.m weight() (0=F32, 1=F16, 30=BF16, 39=MXFP4)
            if (t->ggml_type != 0 && t->ggml_type != 1 && t->ggml_type != 30 && t->ggml_type != 39)
                continue;

            size_t shape[3] = {
                (size_t)t->dims[0],
                (size_t)(t->dims[1] ? t->dims[1] : 1),
                (size_t)(t->dims[2] ? t->dims[2] : 1),
            };

            // (a) nano_lookup vs ref_lookup
            const gguf_tensor_t *tr = NULL, *ta = NULL;
            const gguf_file_t *gr = NULL, *ga = NULL;
            int rcr = ref_lookup(&file, &second, short_name, lyr, &tr, &gr);
            int rca = nano_lookup(&file, &second, short_name, lyr, &ta, &ga);
            assert(rcr == rca && tr == ta && gr == ga && tr == t && gr == sh);
            if (rca == 1) shard1_hits++; else shard2_hits++;

            // (b) nano_weight_plan vs ref_weight_plan
            NanoWeightMap mr = {0}, ma = {0};
            int pr = ref_weight_plan(&file, &second, short_name, lyr, t->ggml_type, shape, page, &mr);
            int pa = nano_weight_plan(&file, &second, short_name, lyr, t->ggml_type, shape, page, &ma);
            assert(pr == 0 && pa == 0);
            assert(memcmp(&mr, &ma, sizeof(NanoWeightMap)) == 0);
            assert(((uintptr_t)ma.base - (uintptr_t)sh->mmap_base) % page == 0);
            assert(ma.len % page == 0 && ma.delta < page);
            assert((char *)ma.base + ma.delta == (char *)sh->mmap_base + sh->data_offset + t->offset);

            // (c) Thin .inc wrapper lookup() & weight() via FakeDevice!
            layer = lyr;
            gguf_file_t *owner_inc = NULL;
            assert(lookup(short_name, &owner_inc) == t && owner_inc == sh);
            assert(find(short_name) == t);

            [dev reset];
            Ref r = weight(short_name, t->ggml_type, shape[0], shape[1], shape[2]);
            assert(dev->calls == 1 && dev->lastPtr == ma.base && dev->lastLen == ma.len);
            assert(dev->lastOpts == MTLResourceStorageModeShared && dev->lastDealloc == 0);
            assert(r.b != nil && r.off == ma.delta && r.stride == 0);
            FakeBuffer *fb = (FakeBuffer *)r.b;
            assert(fb->ptr == ma.base && fb->len == ma.len);
            [r.b release];

            g_real_checks++;
        }
    }
    assert(shard1_hits > 300 && shard2_hits > 600);

    // 2. Real missing/present layer probes (find("hc_moe_read"), find("ssm_a"), find("ffn_norm"))
    const char *probes[] = {"hc_moe_read", "ssm_a", "ffn_norm", "nonexistent_tensor"};
    for (int lyr = -1; lyr <= 40; lyr++) {
        for (size_t pi = 0; pi < sizeof(probes) / sizeof(probes[0]); pi++) {
            const gguf_tensor_t *tr = NULL, *ta = NULL;
            const gguf_file_t *gr = NULL, *ga = NULL;
            int rcr = ref_lookup(&file, &second, probes[pi], lyr, &tr, &gr);
            int rca = nano_lookup(&file, &second, probes[pi], lyr, &ta, &ga);
            assert(rcr == rca && tr == ta && gr == ga);
            layer = lyr;
            assert(find(probes[pi]) == tr);
            g_real_checks++;
        }
    }

    gpu = nil;
    [dev release];
    gguf_close(&second);
    gguf_close(&file);
}

typedef struct {
    uint8_t *base;
    size_t page, rw_bytes, total_bytes;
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

static void check_plan_eq(const gguf_file_t *f1, const gguf_file_t *f2,
                          const char *name, int lyr, unsigned type,
                          const size_t shape[3], size_t page, int exp_rc) {
    NanoWeightMap mr = {0}, ma = {0};
    int rcr = ref_weight_plan(f1, f2, name, lyr, type, shape, page, &mr);
    int rca = nano_weight_plan(f1, f2, name, lyr, type, shape, page, &ma);
    assert(rcr == exp_rc && rca == exp_rc);
    if (exp_rc == 0) assert(memcmp(&mr, &ma, sizeof(NanoWeightMap)) == 0);
    // Also verify NULL out pointer works cleanly
    assert(nano_weight_plan(f1, f2, name, lyr, type, shape, page, NULL) == exp_rc);
    g_synth_checks++;
}

static void test_synthetic_and_errors(void) {
    static char fake_mmap1[131072], fake_mmap2[131072];
    gguf_tensor_t t1[4] = {0};
    gguf_tensor_t t2[3] = {0};

    // Shard 1 tensors
    t1[0] = (gguf_tensor_t){.name = "tok.weight", .ndims = 1, .dims = {1024, 0, 0, 0}, .ggml_type = 0, .offset = 0};
    t1[1] = (gguf_tensor_t){.name = "blk.5.exp.weight", .ndims = 4, .dims = {768, 4096, 512, 1}, .ggml_type = 39, .offset = 123};
    t1[2] = (gguf_tensor_t){.name = "blk.5.bad_ndims.weight", .ndims = 5, .dims = {32, 1, 1, 1}, .ggml_type = 30, .offset = 0};
    t1[3] = (gguf_tensor_t){.name = "blk.5.bad_d3.weight", .ndims = 4, .dims = {32, 1, 1, 2}, .ggml_type = 30, .offset = 0};

    // Shard 2 tensors (including .bias, exact-end-of-file, and wraparound offset)
    t2[0] = (gguf_tensor_t){.name = "blk.12.dt.bias", .ndims = 2, .dims = {24, 1, 0, 0}, .ggml_type = 0, .offset = 16383};
    t2[1] = (gguf_tensor_t){.name = "blk.12.wrap.weight", .ndims = 1, .dims = {16, 0, 0, 0}, .ggml_type = 0, .offset = UINT64_MAX - 16};
    t2[2] = (gguf_tensor_t){.name = "blk.12.edge.weight", .ndims = 2, .dims = {32, 2, 0, 0}, .ggml_type = 30, .offset = 131072 - 1024 - 128};

    gguf_file_t f1 = {0}, f2 = {0};
    f1.mmap_base = fake_mmap1; f1.mmap_size = sizeof(fake_mmap1); f1.data_offset = 1024;
    f1.n_tensors = 4; f1.tensors = t1;
    f2.mmap_base = fake_mmap2; f2.mmap_size = sizeof(fake_mmap2); f2.data_offset = 1024;
    f2.n_tensors = 3; f2.tensors = t2;

    size_t page = (size_t)getpagesize();

    // 1. Valid cases (1D with dims[1..3]==0, .bias on shard 2 with delta=page-1, exact EOF fit, non-pow2 page)
    check_plan_eq(&f1, &f2, "tok", -1, 0, (size_t[]){1024, 1, 1}, page, 0);
    check_plan_eq(&f1, &f2, "dt.bias", 12, 0, (size_t[]){24, 1, 1}, page, 0);
    check_plan_eq(&f1, &f2, "edge", 12, 30, (size_t[]){32, 2, 1}, page, 0);
    check_plan_eq(&f1, &f2, "edge", 12, 30, (size_t[]){32, 2, 1}, 4096, 0);
    check_plan_eq(&f1, &f2, "edge", 12, 30, (size_t[]){32, 2, 1}, 3000, 0); // non-pow2 page!
    // Single-shard (second == NULL)
    check_plan_eq(&f1, NULL, "tok", -1, 0, (size_t[]){1024, 1, 1}, page, 0);
    check_plan_eq(&f1, NULL, "dt.bias", 12, 0, (size_t[]){24, 1, 1}, page, -2);

    // 2. -1: tensor name overflow (>= 128 bytes)
    char long_name[140];
    memset(long_name, 'a', 130);
    long_name[130] = '\0';
    check_plan_eq(&f1, &f2, long_name, -1, 0, (size_t[]){1, 1, 1}, page, -1);
    check_plan_eq(&f1, &f2, long_name, 39, 0, (size_t[]){1, 1, 1}, page, -1);

    // 3. -2: not found
    check_plan_eq(&f1, &f2, "missing", 5, 30, (size_t[]){32, 1, 1}, page, -2);
    check_plan_eq(&f1, &f2, "tok", 0, 0, (size_t[]){1024, 1, 1}, page, -2); // wrong layer

    // 4. -3: type / ndims / dims[0..3] mismatches
    check_plan_eq(&f1, &f2, "tok", -1, 30, (size_t[]){1024, 1, 1}, page, -3);       // wrong type
    check_plan_eq(&f1, &f2, "tok", -1, 0,  (size_t[]){1025, 1, 1}, page, -3);       // wrong k
    check_plan_eq(&f1, &f2, "tok", -1, 0,  (size_t[]){1024, 2, 1}, page, -3);       // wrong n
    check_plan_eq(&f1, &f2, "tok", -1, 0,  (size_t[]){1024, 1, 2}, page, -3);       // wrong e
    check_plan_eq(&f1, &f2, "bad_ndims", 5, 30, (size_t[]){32, 1, 1}, page, -3);    // ndims == 5
    check_plan_eq(&f1, &f2, "bad_d3", 5, 30, (size_t[]){32, 1, 1}, page, -3);       // dims[3] == 2

    // 5. -4: bounds & arithmetic overflows
    // 5a: MXFP4 tensor larger than fake_mmap1 (768*4096*512/32*17 ~ 855 MB > 128 KB)
    check_plan_eq(&f1, &f2, "exp", 5, 39, (size_t[]){768, 4096, 512}, page, -4);
    // 5b: off = data_offset + offset wraps uint64
    check_plan_eq(&f1, &f2, "wrap", 12, 0, (size_t[]){16, 1, 1}, page, -4);
    // 5c: off-by-1 byte past mmap_size
    t2[2].offset += 1;
    check_plan_eq(&f1, &f2, "edge", 12, 30, (size_t[]){32, 2, 1}, page, -4);
    t2[2].offset -= 1;
    // 5d: k*n overflow, (k*n)*e overflow, *4 overflow, *2 overflow
    t1[0].dims[0] = (1ULL << 40); t1[0].dims[1] = (1ULL << 30); t1[0].dims[2] = 1;
    check_plan_eq(&f1, &f2, "tok", -1, 0, (size_t[]){1ULL << 40, 1ULL << 30, 1}, page, -4);
    t1[0].dims[0] = (1ULL << 30); t1[0].dims[1] = (1ULL << 30); t1[0].dims[2] = (1ULL << 10);
    check_plan_eq(&f1, &f2, "tok", -1, 0, (size_t[]){1ULL << 30, 1ULL << 30, 1ULL << 10}, page, -4);
    t1[0].dims[0] = (1ULL << 62); t1[0].dims[1] = 1; t1[0].dims[2] = 1;
    check_plan_eq(&f1, &f2, "tok", -1, 0, (size_t[]){1ULL << 62, 1, 1}, page, -4);
    t1[0].ggml_type = 30; t1[0].dims[0] = (1ULL << 63);
    check_plan_eq(&f1, &f2, "tok", -1, 30, (size_t[]){1ULL << 63, 1, 1}, page, -4);
    // Restore t1[0]
    t1[0] = (gguf_tensor_t){.name = "tok.weight", .ndims = 1, .dims = {1024, 0, 0, 0}, .ggml_type = 0, .offset = 0};

    // 6. -5: page == 0
    check_plan_eq(&f1, &f2, "tok", -1, 0, (size_t[]){1024, 1, 1}, 0, -5);

    // 7. -6: Metal device returns nil
    FakeDevice *dev = [[FakeDevice alloc] init];
    [dev reset];
    dev->failNext = 1;
    Ref r = {nil, 99, 99};
    int rc = nano_weight((id<MTLDevice>)dev, &f1, &f2, "tok", -1, 0, (size_t[]){1024, 1, 1}, &r);
    assert(rc == -6 && dev->calls == 1 && r.b == nil && r.off == 99); // *out untouched on fail
    g_synth_checks++;

    // 8. Guard pages on shape[3], NanoWeightMap, Ref, and name
    GuardBuf g1 = guard_alloc(64);
    GuardBuf g2 = guard_alloc(64);
    GuardBuf g3 = guard_alloc(64);
    size_t *gshape = (size_t *)guard_at_end(g1, 3 * sizeof(size_t));
    gshape[0] = 32; gshape[1] = 2; gshape[2] = 1;
    NanoWeightMap *gmap = (NanoWeightMap *)guard_at_end(g2, sizeof(NanoWeightMap));
    char *gname = (char *)guard_at_end(g3, 5);
    memcpy(gname, "edge", 5);
    assert(nano_weight_plan(&f1, &f2, gname, 12, 30, gshape, page, gmap) == 0);
    Ref *gref = (Ref *)guard_at_end(g2, sizeof(Ref));
    [dev reset];
    assert(nano_weight((id<MTLDevice>)dev, &f1, &f2, gname, 12, 30, gshape, gref) == 0);
    assert(gref->b != nil && gref->off == gmap->delta && gref->stride == 0);
    [gref->b release];
    guard_free(g3); guard_free(g2); guard_free(g1);
    g_synth_checks += 2;

    // 9. AAPCS64 callee-saved preservation + dirty upper-32 bits on layer/type (ok & error)
    for (int mode = 0; mode < 2; mode++) {
        [dev reset];
        if (mode == 1) dev->failNext = 1;
        Ref rout = {nil, 0, 0};
        size_t shp[3] = {24, 1, 1};
        register uint64_t r0 __asm__("x0") = (uint64_t)(uintptr_t)dev;
        register uint64_t r1 __asm__("x1") = (uint64_t)(uintptr_t)&f1;
        register uint64_t r2 __asm__("x2") = (uint64_t)(uintptr_t)&f2;
        register uint64_t r3 __asm__("x3") = (uint64_t)(uintptr_t)"dt.bias";
        register uint64_t r4 __asm__("x4") = 0xdeadbeef0000000cULL; // layer = 12, dirty hi32
        register uint64_t r5 __asm__("x5") = 0xcafebabe00000000ULL; // type = 0, dirty hi32
        register uint64_t r6 __asm__("x6") = (uint64_t)(uintptr_t)shp;
        register uint64_t r7 __asm__("x7") = (uint64_t)(uintptr_t)&rout;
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
            "bl _nano_weight\n"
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
            : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7), "=r"(r_ok)
            :
            : "x8", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x30",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory");
        assert(r_ok == 1);
        assert((int)(uint32_t)r0 == (mode == 0 ? 0 : -6));
        if (mode == 0) { assert(rout.b != nil); [rout.b release]; }
        g_abi_checks++;
    }

    // 10. Negative control: corrupting a tensor's type, offset, or dim MUST change return code
    assert(nano_weight_plan(&f1, &f2, "edge", 12, 30, (size_t[]){32, 2, 1}, page, NULL) == 0);
    t2[2].ggml_type = 0;
    assert(nano_weight_plan(&f1, &f2, "edge", 12, 30, (size_t[]){32, 2, 1}, page, NULL) == -3);
    t2[2].ggml_type = 30;
    t2[2].offset = sizeof(fake_mmap2);
    assert(nano_weight_plan(&f1, &f2, "edge", 12, 30, (size_t[]){32, 2, 1}, page, NULL) == -4);

    [dev release];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc == 3) {
            test_real_shards(argv[1], argv[2]);
        } else {
            fprintf(stderr, "usage: %s SHARD1 SHARD2\n", argv[0]);
            return 2;
        }
        test_synthetic_and_errors();
        printf("real shards differential (all tensors + layer probes): %llu checks passed, 0 mismatches\n",
               (unsigned long long)g_real_checks);
        printf("synthetic + error paths (-1..-6) + guard pages: %llu checks passed, 0 mismatches\n",
               (unsigned long long)g_synth_checks);
        printf("ABI preservation + dirty upper-32: %llu checks passed\n",
               (unsigned long long)g_abi_checks);
        printf("negative control: ok\n");
    }
    return 0;
}
