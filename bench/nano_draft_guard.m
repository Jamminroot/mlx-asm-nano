// CPU-only independent audit & negative test for src/aarch64/nano_build_draft.S.
// Uses APFS sparse files (zero model access, zero GPU, engine untouched).
// Covers:
//   1. Header/layout JSON cross-check against src/aarch64/nano_draft_layout.inc
//   2. Positive baseline on sparse 1,843,449,008-byte file + payload boundary checks
//   3. Path/open/lseek/special-file errors (NULL, "", missing, broken symlink, dir, /dev/null, chmod 000)
//   4. Truncation & wrong-size tests (0 .. exact-1, exact+1, exact+16K, exact+4GiB, exact+8GiB)
//   5. Every single header byte corruption (0..8879) + 8-bit boundary flips on sparse file
//   6. Nil on EVERY allocation (all 188) + NULL on EVERY contents call (all 88) + nil device
//   7. Graph overflow on EVERY push of contextGraph (17) & draftGraph (99) + PROT_NONE guard pages
//   8. NanoDraft guard pages (both ends) + AAPCS64 callee-saved ABI across all 8 exit paths
//   9. Nil kernels, stale categories and rollback after a mid-recipe failure.
#define main nano_unused_main
#include "../src/metal/nano.m"
#undef main

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern const uint8_t guard_expected_header[8880];
extern const uint32_t guard_expected_offsets[81 * 2];

enum {
    DF_EXACT_SIZE = 1843449008u,
    DF_HEADER_LEN = 8880u,
    DF_JSON_LEN   = 8872u,
    DF_WEIGHTS    = 81u,
};

@interface GdBuffer : NSObject {
@public
    uint64_t tag;
    uint64_t length;
    uint64_t options;
    uint64_t cfgWord;
    int isWeight;
    int nullContents;
    uint8_t firstByte;
    uint8_t lastByte;
}
@end
@implementation GdBuffer
- (NSUInteger)length { return (NSUInteger)length; }
- (void *)contents {
    if (nullContents) return NULL;
    require(length == 8, "unexpected contents call on non-config buffer");
    return &cfgWord;
}
@end

@interface GdPipe : NSObject {
@public
    uint64_t tag;
}
@end
@implementation GdPipe
@end

@interface GdDevice : NSObject {
@public
    uint64_t nextTag;
    unsigned allocCalls;
    unsigned weightCalls;
    unsigned lenCalls;
    unsigned contentsCalls;
    uint64_t weightTotalBytes;
    int failAllocAt;       // -1 = never
    int nullContentsAt;    // -1 = never
    uintptr_t observedMapBase;
    int mapBaseValid;
    uint8_t firstWeight0Byte;
    uint8_t lastWeight80Byte;
    NSMutableArray *live;
}
- (void)reset;
@end

@implementation GdDevice
- (instancetype)init {
    self = [super init];
    if (self) {
        live = [[NSMutableArray alloc] init];
        [self reset];
    }
    return self;
}
- (void)dealloc {
    [live release];
    [super dealloc];
}
- (void)reset {
    nextTag = 0;
    allocCalls = 0;
    weightCalls = 0;
    lenCalls = 0;
    contentsCalls = 0;
    weightTotalBytes = 0;
    failAllocAt = -1;
    nullContentsAt = -1;
    observedMapBase = 0;
    mapBaseValid = 0;
    firstWeight0Byte = 0;
    lastWeight80Byte = 0;
    for (GdBuffer *b in live) if ([b retainCount]==2) [b release];
    [live removeAllObjects];
}
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    int idx = (int)allocCalls++;
    lenCalls++;
    require(o == MTLResourceStorageModeShared, "unexpected buffer options");
    if (failAllocAt == idx) return nil;
    GdBuffer *b = [[GdBuffer alloc] init];
    b->tag = ++nextTag;
    b->length = n;
    b->options = o;
    b->isWeight = 0;
    if (n == 8) {
        int cidx = (int)contentsCalls++;
        b->nullContents = (nullContentsAt == cidx);
    }
    [live addObject:b];
    return b;
}
- (id)newBufferWithBytes:(const void *)p length:(NSUInteger)n options:(NSUInteger)o {
    int idx = (int)allocCalls++;
    weightCalls++;
    require(o == MTLResourceStorageModeShared, "unexpected weight options");
    require(p != NULL && n > 0, "invalid weight slice");
    // Touch first and last byte to prove slice is mapped and readable.
    const uint8_t *u = (const uint8_t *)p;
    uint8_t b0 = u[0], b1 = u[n - 1];
    // Record base from first weight (fc.weight at Ldf_offsets[3] = 270017200).
    if (!mapBaseValid && weightCalls == 1) {
        uint32_t fcOff = guard_expected_offsets[3 * 2];
        observedMapBase = (uintptr_t)p - (uintptr_t)fcOff;
        mapBaseValid = 1;
    }
    if (mapBaseValid) {
        uintptr_t base = observedMapBase;
        uintptr_t up = (uintptr_t)p;
        require(up >= base + DF_HEADER_LEN && up - base + n <= DF_EXACT_SIZE, "weight pointer OOB");
        if (up - base == DF_HEADER_LEN) firstWeight0Byte = b0;
        if (up - base + n == DF_EXACT_SIZE) lastWeight80Byte = b1;
    }
    weightTotalBytes += n;
    if (failAllocAt == idx) return nil;
    GdBuffer *b = [[GdBuffer alloc] init];
    b->tag = ++nextTag;
    b->length = n;
    b->options = o;
    b->isWeight = 1;
    b->firstByte = b0;
    b->lastByte = b1;
    [live addObject:b];
    return b;
}
@end

static int countOpenFDs(void) {
    int n = 0;
    for (int fd = 0; fd < 256; fd++) {
        if (fcntl(fd, F_GETFD) != -1 || errno != EBADF) n++;
    }
    return n;
}

static void assertUnmapped(uintptr_t base) {
    if (!base) return;
    size_t page = (size_t)getpagesize();
    uintptr_t aligned = base & ~(uintptr_t)(page - 1);
    int r = msync((void *)aligned, page, MS_ASYNC);
    require(r == -1 && errno == ENOMEM, "mmap was not unmapped (VM leak)");
}

typedef struct {
    uint8_t *base;
    size_t page, rw, total;
} GuardBuf;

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

static void writeSparseFile(const char *path, uint64_t size, int withHeader) {
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    require(fd >= 0, "create sparse file");
    if (withHeader && size > 0) {
        size_t w = size < DF_HEADER_LEN ? (size_t)size : DF_HEADER_LEN;
        ssize_t got = pwrite(fd, guard_expected_header, w, 0);
        require(got == (ssize_t)w, "pwrite header");
    }
    require(ftruncate(fd, (off_t)size) == 0, "ftruncate sparse");
    require(close(fd) == 0, "close sparse");
}

static void verifyLayoutAgainstJSON(void) {
    uint64_t hdrLen = 0;
    memcpy(&hdrLen, guard_expected_header, 8);
    require(hdrLen == DF_JSON_LEN, "header len != 8872");
    NSData *json = [NSData dataWithBytes:guard_expected_header + 8 length:DF_JSON_LEN];
    NSError *err = nil;
    NSDictionary *dict = [NSJSONSerialization JSONObjectWithData:json options:0 error:&err];
    require(dict != nil && err == nil && [dict isKindOfClass:[NSDictionary class]], "header JSON parse");
    require(dict.count == DF_WEIGHTS, "header tensor count != 81");
    NSArray *keys = [[dict allKeys] sortedArrayUsingSelector:@selector(compare:)];
    uint64_t prevEnd = 0;
    for (unsigned i = 0; i < DF_WEIGHTS; i++) {
        NSDictionary *e = dict[keys[i]];
        require([e[@"dtype"] isEqual:@"BF16"], "dtype != BF16");
        NSArray *offs = e[@"data_offsets"];
        require(offs.count == 2, "data_offsets count");
        uint64_t o0 = [offs[0] unsignedLongLongValue];
        uint64_t o1 = [offs[1] unsignedLongLongValue];
        uint64_t prod = 2;
        for (NSNumber *dim in e[@"shape"]) prod *= dim.unsignedLongLongValue;
        require(o0 == prevEnd && o1 == o0 + prod, "non-contiguous or shape mismatch");
        require(guard_expected_offsets[i * 2] == o0 + DF_HEADER_LEN &&
                guard_expected_offsets[i * 2 + 1] == prod, "Ldf_offsets mismatch");
        prevEnd = o1;
    }
    require(prevEnd + DF_HEADER_LEN == DF_EXACT_SIZE, "total size mismatch");
}

static int callABI(const NanoDraft *d, int *abiOk) {
    register uint64_t r0 __asm__("x0") = (uint64_t)(uintptr_t)d;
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
        "bl _nano_build_draft\n"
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
    *abiOk = (int)r_ok;
    return (int)(uint32_t)r0;
}

int main(void) {
    @autoreleasepool {
        verifyLayoutAgainstJSON();

        char dirTpl[] = "/tmp/nano_draft_guard.XXXXXX";
        char *tmpDir = mkdtemp(dirTpl);
        require(tmpDir != NULL, "mkdtemp");

        char validPath[512], altPath[512], linkPath[512], brokenLink[512], noPermPath[512];
        snprintf(validPath, sizeof(validPath), "%s/valid.safetensors", tmpDir);
        snprintf(altPath, sizeof(altPath), "%s/alt.safetensors", tmpDir);
        snprintf(linkPath, sizeof(linkPath), "%s/link.safetensors", tmpDir);
        snprintf(brokenLink, sizeof(brokenLink), "%s/broken.safetensors", tmpDir);
        snprintf(noPermPath, sizeof(noPermPath), "%s/noperm.safetensors", tmpDir);

        writeSparseFile(validPath, DF_EXACT_SIZE, 1);
        require(symlink(validPath, linkPath) == 0, "symlink valid");
        require(symlink("/tmp/definitely_nonexistent_draft_target_999999", brokenLink) == 0, "symlink broken");
        writeSparseFile(noPermPath, DF_EXACT_SIZE, 1);
        require(chmod(noPermPath, 0000) == 0, "chmod 000");

        // Guarded Graph buffers: flush against trailing PROT_NONE page to catch any OOB write!
        GuardBuf gCtx = guardAlloc(sizeof(Graph));
        GuardBuf gDrf = guardAlloc(sizeof(Graph));
        Graph *ctxG = (Graph *)(gCtx.base + gCtx.page + gCtx.rw - sizeof(Graph));
        Graph *drfG = (Graph *)(gDrf.base + gDrf.page + gDrf.rw - sizeof(Graph));

        GdDevice *dev = [[GdDevice alloc] init];
        GdPipe *pipes[7];
        for (int i = 0; i < 7; i++) {
            pipes[i] = [[GdPipe alloc] init];
            pipes[i]->tag = 0xA000ULL + (uint64_t)i;
        }
        GdBuffer *inBuf[3];
        for (int i = 0; i < 3; i++) {
            inBuf[i] = [[GdBuffer alloc] init];
            inBuf[i]->tag = 0xE001ULL + (uint64_t)i;
        }
        Ref inputs[3] = {
            {(Buffer)inBuf[0], 16, 4},
            {(Buffer)inBuf[1], 32, 8},
            {(Buffer)inBuf[2], 48, 12},
        };
        GdBuffer *sentinelExp = [[GdBuffer alloc] init];
        sentinelExp->tag = 0xDEADULL;
        Ref expSent = {(Buffer)sentinelExp, 777, 888};
        Ref ex[5];
        Ref *exPtr = ex;
        GdPipe **pipesPtr = pipes;
        Ref *inputsPtr = inputs;

        // Helper blocks (capture pointers rather than C arrays)
        void (^reset)(void) = ^{
            memset(ctxG, 0, sizeof(Graph));
            memset(drfG, 0, sizeof(Graph));
            [dev reset];
            for (int i = 0; i < 5; i++) exPtr[i] = expSent;
        };
        NanoDraft (^makeDesc)(const char *) = ^NanoDraft(const char *p) {
            NanoDraft d = {
                p, (id<MTLDevice>)dev, {ctxG, drfG},
                {pipesPtr[0], pipesPtr[1], pipesPtr[2], pipesPtr[3], pipesPtr[4], pipesPtr[5], pipesPtr[6], nil},
                {inputsPtr[0], inputsPtr[1], inputsPtr[2]},
                {&exPtr[0], &exPtr[1], &exPtr[2], &exPtr[3], &exPtr[4]},
            };
            return d;
        };
        void (^assertExportsUntouched)(void) = ^{
            for (int i = 0; i < 5; i++) {
                require(exPtr[i].b == expSent.b && exPtr[i].off == expSent.off && exPtr[i].stride == expSent.stride,
                        "exports mutated on failure");
            }
        };

        int baseFDs = countOpenFDs();

        // 1. Positive baseline on sparse file + verify exact counts & payload bytes
        reset();
        NanoDraft d = makeDesc(validPath);
        int rc = nano_build_draft(&d);
        require(rc == 1, "baseline sparse run failed");
        unsigned totalAllocs = dev->allocCalls;
        unsigned totalContents = dev->contentsCalls;
        require(totalAllocs == 188 && dev->weightCalls == 81 && dev->lenCalls == 107, "unexpected alloc counts");
        require(dev->weightTotalBytes == DF_EXACT_SIZE - DF_HEADER_LEN, "weight byte sum");
        require(ctxG->n == 17 && drfG->n == 99, "graph step counts");
        require(drfG->steps[0].args[0].off == 16 && drfG->steps[0].args[0].stride == 4, "emb Ref");
        require(drfG->steps[0].args[2].off == 48 && drfG->steps[0].args[2].stride == 12, "params Ref");
        for (int i = 0; i < 5; i++) require(ex[i].b != expSent.b && ex[i].b != nil && ex[i].off == 0 && ex[i].stride == 0, "exports");
        assertUnmapped(dev->observedMapBase);
        require(countOpenFDs() == baseFDs, "fd leak baseline");

        // Positive control: mutate first payload byte (8880) and last payload byte (exact-1) -> must SUCCEED
        {
            int fd = open(validPath, O_RDWR);
            require(fd >= 0, "open valid rw");
            uint8_t v0 = 0x5A, v1 = 0xA5, z = 0;
            require(pwrite(fd, &v0, 1, DF_HEADER_LEN) == 1, "pwrite first payload");
            require(pwrite(fd, &v1, 1, DF_EXACT_SIZE - 1) == 1, "pwrite last payload");
            reset();
            d = makeDesc(validPath);
            require(nano_build_draft(&d) == 1, "payload mutate must succeed");
            require(dev->firstWeight0Byte == 0x5A && dev->lastWeight80Byte == 0xA5, "payload bytes not seen");
            assertUnmapped(dev->observedMapBase);
            require(pwrite(fd, &z, 1, DF_HEADER_LEN) == 1, "restore first payload");
            require(pwrite(fd, &z, 1, DF_EXACT_SIZE - 1) == 1, "restore last payload");
            close(fd);
        }

        // Valid symlink positive control
        reset();
        d = makeDesc(linkPath);
        require(nano_build_draft(&d) == 1, "valid symlink failed");
        assertUnmapped(dev->observedMapBase);
        require(countOpenFDs() == baseFDs, "fd leak symlink");

        // 2. Path / special-file negative cases
        unsigned pathChecks = 0;
        const char *badPaths[] = {NULL, "", "/tmp/nonexistent_nano_draft_guard_xyz", brokenLink, tmpDir, "/dev/null"};
        for (size_t i = 0; i < sizeof(badPaths) / sizeof(badPaths[0]); i++) {
            reset();
            d = makeDesc(badPaths[i]);
            require(nano_build_draft(&d) == 0, "bad path accepted");
            require(dev->allocCalls == 0 && ctxG->n == 0 && drfG->n == 0, "side effect on bad path");
            assertExportsUntouched();
            require(countOpenFDs() == baseFDs, "fd leak bad path");
            pathChecks++;
        }
        if (geteuid() != 0) {
            reset();
            d = makeDesc(noPermPath);
            require(nano_build_draft(&d) == 0, "chmod 000 accepted");
            require(dev->allocCalls == 0 && ctxG->n == 0 && drfG->n == 0, "side effect chmod 000");
            assertExportsUntouched();
            require(countOpenFDs() == baseFDs, "fd leak chmod 000");
            pathChecks++;
        }

        // 3. Truncation & wrong-size cases (including >4 GiB 64-bit wraparound!)
        const uint64_t badSizes[] = {
            0, 1, 7, 8, 15, 16, 4096, 8871, 8872, 8879, 8880, 8881, 16384, 1048576,
            (uint64_t)DF_EXACT_SIZE - 1,
            (uint64_t)DF_EXACT_SIZE + 1,
            (uint64_t)DF_EXACT_SIZE + 16384,
            (uint64_t)DF_EXACT_SIZE + (1ULL << 32),
            (uint64_t)DF_EXACT_SIZE + (1ULL << 33),
        };
        unsigned sizeChecks = 0;
        for (size_t i = 0; i < sizeof(badSizes) / sizeof(badSizes[0]); i++) {
            writeSparseFile(altPath, badSizes[i], 1);
            reset();
            d = makeDesc(altPath);
            require(nano_build_draft(&d) == 0, "wrong size accepted");
            require(dev->allocCalls == 0 && ctxG->n == 0 && drfG->n == 0, "side effect wrong size");
            assertExportsUntouched();
            require(countOpenFDs() == baseFDs, "fd leak wrong size");
            sizeChecks++;
        }
        unlink(altPath);

        // 4. Corrupt EVERY SINGLE HEADER BYTE (0..8879) + all 8 single-bit flips on key boundary offsets
        unsigned headerChecks = 0;
        {
            int fd = open(validPath, O_RDWR);
            require(fd >= 0, "open valid for header sweep");
            for (unsigned off = 0; off < DF_HEADER_LEN; off++) {
                uint8_t orig = guard_expected_header[off];
                uint8_t bad = (uint8_t)(orig ^ (1u << (off & 7u)));
                require(pwrite(fd, &bad, 1, off) == 1, "pwrite bad hdr");
                reset();
                d = makeDesc(validPath);
                require(nano_build_draft(&d) == 0, "corrupted header byte accepted!");
                require(dev->allocCalls == 0 && ctxG->n == 0 && drfG->n == 0, "side effect bad hdr");
                assertExportsUntouched();
                require(pwrite(fd, &orig, 1, off) == 1, "restore hdr");
                headerChecks++;
            }
            const unsigned bitOffsets[] = {0, 7, 8, 15, 16, 4439, 4440, 8864, 8871, 8872, 8879};
            for (size_t bi = 0; bi < sizeof(bitOffsets) / sizeof(bitOffsets[0]); bi++) {
                unsigned off = bitOffsets[bi];
                uint8_t orig = guard_expected_header[off];
                for (unsigned bit = 0; bit < 8; bit++) {
                    uint8_t bad = (uint8_t)(orig ^ (1u << bit));
                    require(pwrite(fd, &bad, 1, off) == 1, "pwrite bit flip");
                    reset();
                    d = makeDesc(validPath);
                    require(nano_build_draft(&d) == 0, "bit-flipped header accepted!");
                    require(dev->allocCalls == 0 && ctxG->n == 0 && drfG->n == 0, "side effect bit flip");
                    assertExportsUntouched();
                    headerChecks++;
                }
                require(pwrite(fd, &orig, 1, off) == 1, "restore bit flip");
            }
            close(fd);
            require(countOpenFDs() == baseFDs, "fd leak header sweep");
            // Confirm file restored cleanly
            reset();
            d = makeDesc(validPath);
            require(nano_build_draft(&d) == 1, "post-sweep valid failed");
            assertUnmapped(dev->observedMapBase);
        }

        // 5. Fail EVERY allocation (0..187) + EVERY contents call (0..totalContents-1) + nil device
        unsigned allocChecks = 0, contentsChecks = 0;
        for (unsigned slot = 0; slot < totalAllocs; slot++) {
            reset();
            dev->failAllocAt = (int)slot;
            d = makeDesc(validPath);
            require(nano_build_draft(&d) == 0, "alloc fail not caught");
            require(dev->allocCalls == slot + 1, "alloc fail did not stop immediately");
            require(!ctxG->n && !drfG->n,"alloc graph rollback");
            for(GdBuffer *b in dev->live) require([b retainCount]==1,"alloc rollback");
            assertExportsUntouched();
            if (dev->mapBaseValid) assertUnmapped(dev->observedMapBase);
            require(countOpenFDs() == baseFDs, "fd leak alloc fail");
            allocChecks++;
        }
        for (unsigned slot = 0; slot < totalContents; slot++) {
            reset();
            dev->nullContentsAt = (int)slot;
            d = makeDesc(validPath);
            require(nano_build_draft(&d) == 0, "NULL contents not caught");
            require(dev->contentsCalls == slot + 1, "NULL contents did not stop immediately");
            require(!ctxG->n && !drfG->n,"contents graph rollback");
            for(GdBuffer *b in dev->live) require([b retainCount]==1,"contents rollback");
            assertExportsUntouched();
            if (dev->mapBaseValid) assertUnmapped(dev->observedMapBase);
            require(countOpenFDs() == baseFDs, "fd leak contents fail");
            contentsChecks++;
        }
        {
            reset();
            d = makeDesc(validPath);
            d.device = nil;
            require(nano_build_draft(&d) == 0, "nil device accepted");
            require(ctxG->n == 0 && drfG->n == 0, "nil device mutated graphs");
            assertExportsUntouched();
            require(countOpenFDs() == baseFDs, "fd leak nil device");
            allocChecks++;
        }

        // 6. Graph overflow boundaries + every single push failing (PROT_NONE guards trailing page)
        unsigned ovfChecks = 0;
        // Exact fits must succeed
        reset(); ctxG->n = 2048 - 17; d = makeDesc(validPath);
        require(nano_build_draft(&d) == 1 && ctxG->n == 2048 && drfG->n == 99, "exact fit ctx");
        assertUnmapped(dev->observedMapBase);
        ovfChecks++;

        reset(); drfG->n = 2048 - 99; d = makeDesc(validPath);
        require(nano_build_draft(&d) == 1 && drfG->n == 2048 && ctxG->n == 17, "exact fit drf");
        assertUnmapped(dev->observedMapBase);
        ovfChecks++;

        // Every single contextGraph overflow (17 positions + 4 high values)
        for (unsigned n0 = 2048 - 16; n0 <= 2048; n0++) {
            reset(); ctxG->n = n0; d = makeDesc(validPath);
            require(nano_build_draft(&d) == 0 && ctxG->n == n0 && !drfG->n, "ctx overflow");
            assertExportsUntouched();
            if (dev->mapBaseValid) assertUnmapped(dev->observedMapBase);
            ovfChecks++;
        }
        const unsigned hiVals[] = {2049u, 0x7fffffffu, 0x80000000u, 0xffffffffu};
        for (size_t i = 0; i < 4; i++) {
            reset(); ctxG->n = hiVals[i]; d = makeDesc(validPath);
            require(nano_build_draft(&d) == 0 && ctxG->n == hiVals[i], "ctx hi overflow");
            assertExportsUntouched();
            if (dev->mapBaseValid) assertUnmapped(dev->observedMapBase);
            ovfChecks++;
        }
        // Every single draftGraph overflow (99 positions + 4 high values)
        for (unsigned n0 = 2048 - 98; n0 <= 2048; n0++) {
            reset(); drfG->n = n0; d = makeDesc(validPath);
            require(nano_build_draft(&d) == 0 && drfG->n == n0 && !ctxG->n, "drf overflow");
            assertExportsUntouched();
            if (dev->mapBaseValid) assertUnmapped(dev->observedMapBase);
            ovfChecks++;
        }
        for (size_t i = 0; i < 4; i++) {
            reset(); drfG->n = hiVals[i]; d = makeDesc(validPath);
            require(nano_build_draft(&d) == 0 && drfG->n == hiVals[i], "drf hi overflow");
            assertExportsUntouched();
            if (dev->mapBaseValid) assertUnmapped(dev->observedMapBase);
            ovfChecks++;
        }
        require(countOpenFDs() == baseFDs, "fd leak overflow");

        // 7. NanoDraft PROT_NONE guard pages (both ends) + AAPCS64 ABI across ALL 8 exit paths
        unsigned abiChecks = 0;
        GuardBuf gDesc = guardAlloc(sizeof(NanoDraft));
        NanoDraft *dLo = (NanoDraft *)(gDesc.base + gDesc.page);
        NanoDraft *dHi = (NanoDraft *)(gDesc.base + gDesc.page + gDesc.rw - sizeof(NanoDraft));
        char badHdrPath[512];
        snprintf(badHdrPath, sizeof(badHdrPath), "%s/badhdr.safetensors", tmpDir);
        writeSparseFile(badHdrPath, DF_EXACT_SIZE, 1);
        {
            int fd = open(badHdrPath, O_RDWR);
            uint8_t b = (uint8_t)(guard_expected_header[8879] ^ 1);
            require(pwrite(fd, &b, 1, 8879) == 1, "badhdr");
            close(fd);
        }
        writeSparseFile(altPath, DF_EXACT_SIZE - 1, 1);

        for (int end = 0; end < 2; end++) {
            NanoDraft *dp = end ? dHi : dLo;
            for (int mode = 0; mode < 8; mode++) {
                reset();
                *dp = makeDesc(validPath);
                int expect = 0;
                switch (mode) {
                    case 0: dp->path = "/tmp/nonexistent_abi_guard"; break;           // Ldf_bad
                    case 1: dp->path = altPath; break;                                // Ldf_short
                    case 2: dp->path = badHdrPath; break;                             // Ldf_reject (header)
                    case 3: dev->failAllocAt = 0; break;                              // Ldf_reject (buf nil)
                    case 4: dev->failAllocAt = 12; break;                             // Ldf_reject (weight nil)
                    case 5: dev->nullContentsAt = 0; break;                           // Ldf_reject (contents NULL)
                    case 6: ctxG->n = 2048; break;                                    // Ldf_reject (push fail)
                    case 7: expect = 1; break;                                        // Ldf_done (success)
                }
                int abiOk = 0;
                int ret = callABI(dp, &abiOk);
                require(abiOk == 1, "AAPCS64 callee-saved clobbered!");
                require(ret == expect, "ABI unexpected return");
                if (dev->mapBaseValid) assertUnmapped(dev->observedMapBase);
                abiChecks++;
            }
        }
        guardFree(gDesc);
        unlink(badHdrPath);
        unlink(altPath);

        // Reject missing kernels and undo incomplete builds.
        require(!nano_build_draft(NULL),"null descriptor");
        for(unsigned i=0;i<7;i++){
            reset();
            d=makeDesc(validPath);
            if(i<2) d.graphs[i]=NULL;
            else d.exports[i-2]=NULL;
            require(!nano_build_draft(&d) && !dev->allocCalls,"invalid graph/export pointer");
            assertExportsUntouched();
        }
        // Repro A: nil kernel in d.kernels[0..6]
        unsigned nilKernelAccepted = 0, nilStepsWritten = 0;
        for (int ki = 0; ki < 7; ki++) {
            reset();
            d = makeDesc(validPath);
            d.kernels[ki] = nil;
            int r = nano_build_draft(&d);
            if (r == 1) {
                nilKernelAccepted++;
                for (unsigned s = 0; s < ctxG->n; s++) if (ctxG->steps[s].pipeline == nil) nilStepsWritten++;
                for (unsigned s = 0; s < drfG->n; s++) if (drfG->steps[s].pipeline == nil) nilStepsWritten++;
            }
            if (dev->mapBaseValid) assertUnmapped(dev->observedMapBase);
        }
        // Repro B: stale Step.category on non-zeroed Graph (0xCC poisoned)
        unsigned staleCategorySteps = 0;
        {
            reset();
            memset(ctxG->steps, 0xCC, sizeof(ctxG->steps));
            memset(drfG->steps, 0xCC, sizeof(drfG->steps));
            d = makeDesc(validPath);
            require(nano_build_draft(&d) == 1, "poisoned graph run");
            for (unsigned s = 0; s < ctxG->n; s++) if (ctxG->steps[s].category != 0) staleCategorySteps++;
            for (unsigned s = 0; s < drfG->n; s++) if (drfG->steps[s].category != 0) staleCategorySteps++;
            assertUnmapped(dev->observedMapBase);
        }
        // Repro C: partial graph mutation on mid-recipe failure (alloc #100)
        unsigned partialCtx = 0, partialDrf = 0;
        {
            reset();
            dev->failAllocAt = 100;
            d = makeDesc(validPath);
            require(nano_build_draft(&d) == 0, "mid fail");
            partialCtx = ctxG->n;
            partialDrf = drfG->n;
            require(!partialCtx && !partialDrf,"graph rollback");
            for(GdBuffer *b in dev->live) require([b retainCount]==1,"failed build retained buffer");
            assertExportsUntouched();
            assertUnmapped(dev->observedMapBase);
        }

        require(countOpenFDs() == baseFDs, "final fd leak check");

        printf("layout JSON cross-check: 81/81 tensors match Ldf_offsets (8880 + 1843440128 = 1843449008)\n");
        printf("baseline + payload boundaries + symlink: ok (188 allocs: 81 weights + 107 bufs, %u contents, ctx=17 drf=99)\n",
               totalContents);
        printf("path/special-file negative: %u/%u rejected (0 allocs, 0 fd leaks)\n", pathChecks, pathChecks);
        printf("truncation & wrong-size (incl +4GiB/+8GiB): %u/%u rejected (0 allocs, 0 fd leaks)\n", sizeChecks, sizeChecks);
        printf("header corruption sweep: %u/%u rejected (all 8880 bytes + 88 boundary bit flips, 0 fd leaks)\n",
               headerChecks, headerChecks);
        printf("alloc/contents nil: %u alloc fails (all 188 + nil device) + %u NULL contents rejected (exports untouched, unmapped)\n",
               allocChecks, contentsChecks);
        printf("graph overflow (PROT_NONE guarded): %u checks passed (exact fits + all 17 ctx + all 99 drf + hi values)\n",
               ovfChecks);
        printf("NanoDraft guard pages (lo/hi) + AAPCS64 ABI: %u/16 checks passed (all 8 exit paths x 2 ends)\n",
               abiChecks);
        require(!nilKernelAccepted && !nilStepsWritten && !staleCategorySteps,"invalid step");
        puts("nil kernels rejected; categories cleared; graph and allocation rollback OK");

        // Cleanup
        chmod(noPermPath, 0600);
        unlink(noPermPath);
        unlink(brokenLink);
        unlink(linkPath);
        unlink(validPath);
        rmdir(tmpDir);

        for (int i = 0; i < 7; i++) [pipes[i] release];
        for (int i = 0; i < 3; i++) [inBuf[i] release];
        [sentinelExp release];
        [dev release];
        guardFree(gDrf);
        guardFree(gCtx);
    }
    return 0;
}
