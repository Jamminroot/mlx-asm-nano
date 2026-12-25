// Standalone GPU differential + timing benchmark for sp_tile_pack variants
// on fake random MXFP4 weights (no GGUF files required).
// Usage: build/nano-opt-pack-bench [experts=512] [rounds=11]
//   experts=512 matches one full Nano MoE layer (855.6 MB read + 855.6 MB write).
//   Runs ONLY when invoked explicitly by the user/OC under GPU lock.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *name;
    unsigned group;
} PackVariant;

static const PackVariant kVariants[] = {
    {"sp_tile_pack",   256},
    {"sp_pack_swar",   256},
    {"sp_pack_coop8",  256},
    {"sp_pack_coop4",  128},
    {"sp_pack_direct", 256},
};
enum { kNumVariants = (int)(sizeof(kVariants) / sizeof(kVariants[0])) };

static NSString *loadSource(NSString *path) {
    NSString *s = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:NULL];
    if (!s) { fprintf(stderr, "cannot read %s\n", path.UTF8String); exit(1); }
    return [s stringByReplacingOccurrencesOfString:@"\r\n" withString:@"\n"];
}

static int cmpDouble(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static uint64_t gSeed = 0x20261224ULL;
static uint32_t nextU32(void) {
    uint64_t z = (gSeed += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (uint32_t)(z ^ (z >> 31));
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    @autoreleasepool {
        unsigned experts = (argc >= 2) ? (unsigned)atoi(argv[1]) : 512u;
        int rounds = (argc >= 3) ? atoi(argv[2]) : 11;
        if (experts == 0 || experts > 512 || rounds < 3 || rounds > 101) {
            fprintf(stderr, "usage: %s [experts 1..512] [rounds 3..101]\n", argv[0]);
            return 2;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "Metal unavailable\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        NSString *nano = [loadSource(@"src/metal/nano.metal")
            stringByReplacingOccurrencesOfString:@"#include \"nano_mxfp4.metal\""
                                      withString:loadSource(@"src/metal/nano_mxfp4.metal")];
        NSString *src = [NSString stringWithFormat:@"#define MAX_BATCH 512\n%@\n%@\n%@",
                         nano, loadSource(@"src/metal/nano_sparse.metal"),
                         loadSource(@"bench/nano_opt_pack.metal")];
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile error: %s\n", err.description.UTF8String); return 1; }

        id<MTLComputePipelineState> pipes[kNumVariants];
        for (int v = 0; v < kNumVariants; v++) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(kVariants[v].name)];
            if (!fn) { fprintf(stderr, "missing kernel %s\n", kVariants[v].name); return 1; }
            pipes[v] = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pipes[v]) { fprintf(stderr, "PSO error %s: %s\n", kVariants[v].name, err.description.UTF8String); return 1; }
        }

        size_t blocks = (size_t)experts * 768u * 128u;
        size_t wBytes = blocks * 17u;
        size_t qBytes = blocks * 16u;
        size_t eBytes = blocks;
        size_t totalTraffic = wBytes + qBytes + eBytes;

        id<MTLBuffer> bw  = [dev newBufferWithLength:wBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bq  = [dev newBufferWithLength:qBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bex = [dev newBufferWithLength:eBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> rq  = [dev newBufferWithLength:qBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> rex = [dev newBufferWithLength:eBytes options:MTLResourceStorageModeShared];
        if (!bw || !bq || !bex || !rq || !rex) { fprintf(stderr, "allocation failed\n"); return 1; }

        // Fill fake random MXFP4 weights on CPU (parallel by expert)
        uint8_t *wPtr = (uint8_t *)bw.contents;
        dispatch_apply(experts, DISPATCH_APPLY_AUTO, ^(size_t e) {
            uint64_t s = 0x9e3779b97f4a7c15ULL * (e + 1);
            uint64_t *p = (uint64_t *)(wPtr + e * (768u * 128u * 17u));
            size_t n64 = (768u * 128u * 17u) / 8u;
            for (size_t k = 0; k < n64; k++) {
                s += 0x9e3779b97f4a7c15ULL;
                uint64_t z = s;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                p[k] = z ^ (z >> 31);
            }
        });

        id<MTLComputePipelineState> *pipesPtr = pipes;
        unsigned threads = (unsigned)(blocks / 4u);
        double (^runOne)(int, id<MTLBuffer>, id<MTLBuffer>) = ^double(int v, id<MTLBuffer> outQ, id<MTLBuffer> outE) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pipesPtr[v]];
            [enc setBuffer:bw   offset:0 atIndex:0];
            [enc setBuffer:outQ offset:0 atIndex:1];
            [enc setBuffer:outE offset:0 atIndex:2];
            unsigned grp = kVariants[v].group;
            [enc dispatchThreadgroups:MTLSizeMake(threads / grp, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(grp, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "GPU failure %s: %s\n", kVariants[v].name,
                        cb.error ? cb.error.description.UTF8String : "unknown");
                exit(1);
            }
            return (cb.GPUEndTime - cb.GPUStartTime) * 1e3; // ms
        };

        // 1. Reference output from sp_tile_pack + exact bit-equality check of all variants
        memset(rq.contents, 0x5a, qBytes);
        memset(rex.contents, 0x5a, eBytes);
        runOne(0, rq, rex);

        int failed = 0;
        for (int v = 1; v < kNumVariants; v++) {
            memset(bq.contents, 0xa5, qBytes);
            memset(bex.contents, 0xa5, eBytes);
            runOne(v, bq, bex);
            int qDiff = memcmp(rq.contents, bq.contents, qBytes) != 0;
            int eDiff = memcmp(rex.contents, bex.contents, eBytes) != 0;
            if (qDiff || eDiff) {
                fprintf(stderr, "DIFF %s: q=%d ex=%d\n", kVariants[v].name, qDiff, eDiff);
                failed++;
            }
        }
        // Negative control: 1-bit flip in rq must be caught by memcmp
        ((uint8_t *)rq.contents)[qBytes / 2] ^= 1;
        if (memcmp(rq.contents, bq.contents, qBytes) == 0) {
            fprintf(stderr, "negative control failed\n");
            return 1;
        }
        // Free reference buffers before timing to reduce memory footprint
        [rq release]; [rex release];

        if (failed) return 1;

        // 2. Interleaved randomized timing rounds (2 warmup + rounds timed)
        double times[kNumVariants][128];
        for (int r = -2; r < rounds; r++) {
            int order[kNumVariants];
            for (int v = 0; v < kNumVariants; v++) order[v] = v;
            for (int v = kNumVariants - 1; v > 0; v--) {
                int k = (int)(nextU32() % (uint32_t)(v + 1));
                int tmp = order[v]; order[v] = order[k]; order[k] = tmp;
            }
            for (int j = 0; j < kNumVariants; j++) {
                int v = order[j];
                double ms = runOne(v, bq, bex);
                if (r >= 0) times[v][r] = ms;
            }
        }

        printf("device: %s | experts=%u (%.2f MB read + %.2f MB write = %.2f MB/layer) | rounds=%d | bit-exact: 4/4\n",
               dev.name.UTF8String, experts, wBytes / 1e6, (qBytes + eBytes) / 1e6, totalTraffic / 1e6, rounds);
        double baseMed = 0.0;
        for (int v = 0; v < kNumVariants; v++) {
            qsort(times[v], (size_t)rounds, sizeof(double), cmpDouble);
            double med = times[v][rounds / 2];
            if (v == 0) baseMed = med;
            double gbs = (double)totalTraffic / (med * 1e6);
            printf("%-16s group=%3u  median=%6.3f ms  ratio=%.3f  28L=%6.1f ms  bw=%6.1f GB/s\n",
                   kVariants[v].name, kVariants[v].group, med, med / baseMed, med * 28.0, gbs);
        }

        [bw release]; [bq release]; [bex release];
        [lib release]; [opts release]; [queue release];
    }
    return 0;
}
