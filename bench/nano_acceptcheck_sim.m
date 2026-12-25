// CPU-only fake-Metal NAS1 MTP worker harness for nano_acceptcheck.
// Runs the REAL production serveNative() + ARM64 ASM (nano_serve, nano_generate,
// nano_plan, nano_suffix, nano_tree_run, nano_mtp_host, nano_mtp_rows) with
// ZERO GPU calls and ZERO real GGUF weight files opened (0 bytes of weight
// cache touched).
//
// Reads a per-request oracle/scenario config from SCENARIO_FILE and logs every
// GPU tree / suffix-copy / plain event (with exact p[]/ctl[] captures) to
// EVENTS_LOG so bench/nano_acceptcheck.py can verify all counters independently.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main

// =========================================================================
// Scenario oracle: per-request token stream + tree proposal modes + cancel
// =========================================================================

typedef struct {
    int mode;           // 0=procedural, 1=explicit token tape (e.g. real NAS1 replay)
    int forkPattern;    // 0=mixed(std+CDF+high), 1=force_cdf, 2=force_std, 3=eos_d0, 4=eos_d1, 5=eos_d2_cdf
    int cancelAtCmd;    // >0: raise SIGUSR1 after this many commits inside request
    int eosAtOffset;    // >=0: emit EOS when output offset == eosAtOffset (procedural)
    uint32_t seedSalt;
    int tapeLen;
    uint32_t *tape;     // explicit output tokens [0..tapeLen-1]
} ReqSpec;

static ReqSpec *gSpecs = NULL;
static int gNumSpecs = 0;
static int gReqIdx = -1;
static int gReqCmds = 0;
static int gReqPrompt = 0;
static FILE *gEvents = NULL;

static void loadScenarios(const char *path) {
    FILE *f = fopen(path, "r");
    require(f != NULL, "open SCENARIO_FILE");
    int cap = 64;
    gSpecs = calloc((size_t)cap, sizeof(ReqSpec));
    char *line = NULL;
    size_t lcap = 0;
    ssize_t len;
    while ((len = getline(&line, &lcap, f)) > 0) {
        if (line[0] == '#' || line[0] == '\n') continue;
        if (gNumSpecs == cap) {
            cap *= 2;
            gSpecs = realloc(gSpecs, (size_t)cap * sizeof(ReqSpec));
        }
        ReqSpec *sp = &gSpecs[gNumSpecs++];
        memset(sp, 0, sizeof(*sp));
        sp->eosAtOffset = -1;
        char *p = line;
        int n = 0;
        if (sscanf(p, "%d %d %d %d %u %d%n",
                   &sp->mode, &sp->forkPattern, &sp->cancelAtCmd,
                   &sp->eosAtOffset, &sp->seedSalt, &sp->tapeLen, &n) < 6) {
            require(0, "bad scenario line");
        }
        p += n;
        if (sp->tapeLen > 0) {
            sp->tape = calloc((size_t)sp->tapeLen, sizeof(uint32_t));
            for (int i = 0; i < sp->tapeLen; i++) {
                unsigned long v = strtoul(p, &p, 10);
                sp->tape[i] = (uint32_t)v;
            }
        }
    }
    free(line);
    fclose(f);
}

static uint32_t oracleTokenAt(unsigned outPos, unsigned promptLen) {
    if (gReqIdx < 0 || gReqIdx >= gNumSpecs) return 2000u + (outPos % 1000u);
    const ReqSpec *sp = &gSpecs[gReqIdx];
    int outOff = (int)outPos - (int)promptLen;
    if (sp->mode == 1 && outOff >= 0 && outOff < sp->tapeLen) {
        return sp->tape[outOff];
    }
    if (sp->eosAtOffset >= 0 && outOff == sp->eosAtOffset) {
        return 2u; // EOS
    }
    // Procedural stream with deliberate repetitive blocks (to trigger both w4 and w8 suffix-copy)
    // and occasional high-IDs (>= 65536) to exercise HIGH128.
    uint32_t h = (outPos + sp->seedSalt * 131u) * 2654435761u;
    h ^= h >> 15;
    if ((outPos % 40u) >= 24u && (outPos % 40u) < 38u) {
        // 14-token repeating pattern -> triggers both width-4 and width-8 suffix copy!
        return 5000u + ((outPos % 40u) - 24u);
    }
    if ((h & 15u) == 0u) {
        return 70000u + (h % 200u); // High-ID >= 65536
    }
    return 2000u + (h % 50000u);
}

// =========================================================================
// Fake Metal Device / Buffer / Pipeline / Command / Encoder
// =========================================================================

@interface SimBuffer : NSObject {
@public
    NSUInteger length;
    void *contents;
    int isMmap;
}
- (NSUInteger)length;
- (void *)contents;
@end

@implementation SimBuffer
- (NSUInteger)length { return length; }
- (void *)contents { return contents; }
- (void)dealloc {
    if (contents) {
        if (isMmap) munmap(contents, length);
        else free(contents);
        contents = NULL;
    }
    [super dealloc];
}
@end

@interface SimKernel : NSObject {
@public
    NSString *name;
}
- (NSUInteger)threadExecutionWidth;
- (NSUInteger)maxTotalThreadsPerThreadgroup;
@end

@implementation SimKernel
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (void)dealloc { [name release]; [super dealloc]; }
@end

@interface SimCommand : NSObject {
@public
    int hasTreeAccept;
    int hasMtpHigh;
    int hasHead;
    int hasPromptRead;
    int hasYieldIndirect;
    int yieldIndirectOnConcurrent;
    int completed;
}
@end

@interface SimEncoder : NSObject {
@public
    SimCommand *cmd;
    SimKernel *kernel;
    int isConcurrent;
}
@end

@implementation SimEncoder
- (void)setComputePipelineState:(id)p { kernel = p; }
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i { (void)b; (void)off; (void)i; }
- (void)setBuffers:(const id *)b offsets:(const NSUInteger *)off withRange:(NSRange)r { (void)b; (void)off; (void)r; }
- (void)memoryBarrierWithScope:(NSUInteger)s { (void)s; }
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)g {
    (void)a; (void)g;
    if (!kernel) return;
    if ([kernel->name isEqual:@"tree_accept"]) cmd->hasTreeAccept = 1;
    if ([kernel->name isEqual:@"mtp_fork_high2"]) cmd->hasMtpHigh = 1;
    if ([kernel->name isEqual:@"read_hc"] || [kernel->name isEqual:@"mtp_linear_hc"]) cmd->hasHead = 1;
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id)b indirectBufferOffset:(NSUInteger)off threadsPerThreadgroup:(MTLSize)g {
    (void)b; (void)off; (void)g;
    cmd->hasYieldIndirect = 1;
    if (isConcurrent) cmd->yieldIndirectOnConcurrent = 1;
    [self dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:g];
}
- (void)dispatchThreads:(MTLSize)a threadsPerThreadgroup:(MTLSize)g {
    [self dispatchThreadgroups:a threadsPerThreadgroup:g];
}
- (void)endEncoding {}
@end

static unsigned gLastPeak[8];
static unsigned gLastBallotWord;

static void setFakeLogitRow(unsigned row, uint32_t tok) {
    float *z = logits.b.contents;
    z[row * 262144u + gLastPeak[row]] = 0.0f;
    gLastPeak[row] = tok;
    z[row * 262144u + tok] = 200.0f;
    if (row == 0 && ballots.b) {
        unsigned *b = ballots.b.contents;
        b[gLastBallotWord] = 0u;
        gLastBallotWord = tok >> 5;
        b[gLastBallotWord] = 1u << (tok & 31u);
    }
}

static void runExactTreeAccept(void) {
    unsigned *p = paramWords;
    unsigned *ctl = controlWords;
    unsigned pos = p[1];
    unsigned promptLen = (unsigned)gReqPrompt;
    const ReqSpec *sp = (gReqIdx >= 0 && gReqIdx < gNumSpecs) ? &gSpecs[gReqIdx] : NULL;
    int pat = sp ? sp->forkPattern : 0;

    // 1. Simulate MTP proposals (p[1].x = s0, p[2].x = c0, p[3].x = node3)
    //    and topology (standard fork parent3=0 vs CDF branch transfer parent3=1).
    uint32_t t1 = oracleTokenAt(pos + 1u, promptLen);
    uint32_t t2 = oracleTokenAt(pos + 2u, promptLen);
    uint32_t t3 = oracleTokenAt(pos + 3u, promptLen);

    // Pick a deterministic branch outcome covering ALL cases:
    //   0: d0 miss
    //   1: d1 main hit (s0)
    //   2: d1 side hit (s1, parent3=0)
    //   3: d2 main hit (s0 -> c0, parent3=0)
    //   4: d2 CDF main hit (s0 -> c0, parent3=1)
    //   5: d2 CDF side hit (s0 -> c1/c_u, parent3=1)
    unsigned bucket = (pos + (sp ? sp->seedSalt : 0u)) % 6u;
    unsigned parent3 = 0u;
    uint32_t s0 = 40001u, c0 = 40002u, node3 = 40003u;

    if (pat == 1) { // force CDF transfer
        parent3 = 1u;
        if (bucket & 1u) { s0 = t1; c0 = 40010u; node3 = t2; } // CDF side hit
        else { s0 = t1; c0 = t2; node3 = 40011u; }             // CDF main hit
    } else if (pat == 2) { // force standard fork
        parent3 = 0u;
        if (bucket % 3u == 0u) { s0 = 40012u; c0 = 40013u; node3 = t1; } // d1 side hit
        else if (bucket % 3u == 1u) { s0 = t1; c0 = t2; node3 = 40014u; } // d2 main hit
        else { s0 = t1; c0 = 40015u; node3 = 40016u; } // d1 main hit
    } else if (pat == 3) { // EOS at depth 0, with s0 == EOS (must NOT overshoot!)
        parent3 = 0u; s0 = 2u; c0 = 40020u; node3 = 40021u;
        t1 = 2u;
    } else if (pat == 4) { // EOS at depth 1, with c0 == EOS (must NOT overshoot!)
        parent3 = 1u; s0 = t1; c0 = 2u; node3 = 40022u;
        t2 = 2u;
    } else if (pat == 5) { // EOS at depth 2 on CDF side branch!
        parent3 = 1u; s0 = t1; c0 = 40023u; node3 = t2;
        t3 = 2u;
    } else {
        // Mixed pattern hitting all 6 buckets (including CDF transfer & high IDs)
        switch (bucket) {
            case 0: // d0 miss
                parent3 = 0u; s0 = 40101u; c0 = 40102u; node3 = 40103u;
                break;
            case 1: // d1 main hit
                parent3 = 0u; s0 = t1; c0 = 40104u; node3 = 40105u;
                break;
            case 2: // d1 side hit (parent3 = 0)
                parent3 = 0u; s0 = 40106u; c0 = 40107u; node3 = t1;
                break;
            case 3: // d2 main hit (parent3 = 0)
                parent3 = 0u; s0 = t1; c0 = t2; node3 = 40108u;
                break;
            case 4: // CDF branch transfer, d2 main hit (parent3 = 1)
                parent3 = 1u; s0 = t1; c0 = t2; node3 = 40109u;
                break;
            case 5: // CDF branch transfer, d2 side hit (parent3 = 1)
                parent3 = 1u; s0 = t1; c0 = 40110u; node3 = t2;
                break;
        }
    }
    // Keep s0 != node3 on parent3=0 and c0 != node3 on parent3=1
    if (parent3 == 0u && node3 == s0) node3 = (s0 == 40999u) ? 40998u : 40999u;
    if (parent3 == 1u && node3 == c0) node3 = (c0 == 40999u) ? 40998u : 40999u;

    // Also test wide (outcome=1, parents=[0,0,0,0]) & deep (outcome=4, parents=[0,0,1,2])
    // when NANO_ACCEPT_YIELD is active and yieldActive != 0!
    unsigned isWide = 0u, isDeep = 0u;
#ifdef NANO_ACCEPT_YIELD
    if (yieldActive) {
        if (pat == 0 && bucket == 0) {
            isWide = 1u;
            s0 = t1; c0 = 40201u; node3 = 40202u; // root + 3 siblings (depth 1)
        } else if (pat == 0 && bucket == 3) {
            isDeep = 1u;
            s0 = t1; c0 = t2; node3 = t3; // depth-3 chain 0->1->2->3 (up to 4 tokens!)
        }
    }
#endif

    // Write proposals & topology into params exactly as mtp_fork_sel2 / mtp_fork_high2 / mtp_yield* do
    p[2] = s0;          // p[1].x
    p[4] = c0;          // p[2].x
    p[6] = node3;       // p[3].x
    if (isWide) {
        p[36] = 0u; p[37] = 1u;                         // p[18] = (0, 1)
        p[38] = 0u; p[39] = 1u;                         // p[19] = (0, 1)
        p[44] = (2u << 2); p[45] = 0u;                  // p[22] = (8, 0)
        p[46] = (3u << 2); p[47] = 0u;                  // p[23] = (12, 0)
    } else if (isDeep) {
        p[36] = 1u; p[37] = 2u;                         // p[18] = (1, 2)
        p[38] = 2u; p[39] = 3u;                         // p[19] = (2, 3)
        p[44] = (1u << 2) | (2u << 4); p[45] = 0u;      // p[22] = (36, 0)
        p[46] = (1u << 2) | (2u << 4) | (3u << 6); p[47] = 0u; // p[23] = (228, 0)
    } else if (parent3) {
        p[38] = 1u; p[39] = 2u;                         // p[19] = (1, 2)
        p[46] = (1u << 2) | (3u << 4); p[47] = 0u;      // p[23] = (52, 0)
    } else {
        p[38] = 0u; p[39] = 1u;                         // p[19] = (0, 1)
        p[46] = (3u << 2); p[47] = 0u;                  // p[23] = (12, 0)
    }
#ifdef NANO_ACCEPT_YIELD
    if (yieldActive && yieldWords) {
        yieldWords[9] = isWide ? 1u : isDeep ? 4u : 2u;
    }
#endif

    // 2. Write target draws ctl[32..35]
    ctl[32] = t1;
    ctl[33] = t2;
    ctl[34] = isWide ? t2 : t3;
    ctl[35] = isDeep ? oracleTokenAt(pos + 4u, promptLen) : (parent3 ? t3 : t2);

    // 3. Execute EXACT src/metal/nano_draft.metal:tree_accept
    unsigned node = 0, n = 0;
    for (unsigned d = 0; d < 4; d++) {
        unsigned tok = ctl[32 + node];
        ctl[20 + n++] = node;
        if (!ctl[26]) {
            ctl[12 + ctl[0]] = tok;
            ctl[0]++;
            if (tok == ctl[1]) ctl[26] = 1;
        }
        unsigned child = 4;
        for (unsigned i = node + 1; i < 4; i++) {
            if (p[32 + 2 * i] == node && p[2 * i] == tok) child = i;
        }
        if (child == 4 || ctl[26]) break;
        node = child;
        if (node != d + 1) ctl[25]++;
    }
    ctl[24] = n;

    // 4. Record exact GPU event into EVENTS_LOG
    if (gEvents) {
        fprintf(gEvents,
                "{\"req\":%d,\"kind\":\"tree\",\"pos\":%u,"
                "\"nodes\":[%u,%u,%u,%u],"
                "\"parents\":[%u,%u,%u,%u],"
                "\"ancestors\":[%u,%u,%u,%u],"
                "\"draws\":[%u,%u,%u,%u],"
                "\"emitted\":[",
                gReqIdx, pos,
                p[0], p[2], p[4], p[6],
                p[32], p[34], p[36], p[38],
                p[40], p[42], p[44], p[46],
                ctl[32], ctl[33], ctl[34], ctl[35]);
        for (unsigned j = 0; j < ctl[0]; j++) {
            fprintf(gEvents, "%s%u", j ? "," : "", ctl[12 + j]);
        }
        fprintf(gEvents, "],\"ctl_n\":%u,\"ctl_side\":%u}\n", ctl[24], ctl[25]);
    }
}

@implementation SimCommand
- (id)computeCommandEncoder {
    SimEncoder *e = [[[SimEncoder alloc] init] autorelease];
    e->cmd = self;
    e->isConcurrent = 0;
    return e;
}
- (id)computeCommandEncoderWithDispatchType:(NSUInteger)t {
    SimEncoder *e = [[[SimEncoder alloc] init] autorelease];
    e->cmd = self;
    e->isConcurrent = (t != 0);
    return e;
}
- (void)commit {
    // Track request boundary: when nano_serve starts a new request, nano_mtp_host.prompt
    // was updated and nano_mtp_host.count reset or preserved. Better: we track request
    // index via nano_control hook below!
    gReqCmds++;
    // OC review check: indirect MTP body passes MUST run on a serial encoder!
    require(!yieldIndirectOnConcurrent, "indirect yield pass encoded on concurrent encoder!");
    // OC review check: after propose=1, mtpSynced MUST have caught up to pos (all 0..pos-1 confirmed rows synced)!
    if (hasTreeAccept) {
        unsigned pos = paramWords[1];
        require(mtpRows.synced == pos, "mtpSynced did not catch up to pos before tree verify");
        require(mtpRows.ids == ids, "mtpRows.ids stale across request history swap!");
        // Verify mtpArgs[pos-1] was written from CURRENT request's ids[pos] (history-swap check!)
        require(mtpArgs[2 * (pos - 1u)] == (unsigned)ids[pos] && mtpArgs[2 * (pos - 1u) + 1u] == pos - 1u,
                "mtpArgs root entry stale across history swap!");
        runExactTreeAccept();
    } else if (hasHead) {
        unsigned *p = paramWords;
        unsigned width = p[2 * BATCH];
        unsigned spec = p[2 * BATCH + 1];
        unsigned promptLen = (unsigned)gReqPrompt;
        if (spec != 0) {
            // Suffix-copy verification (width 4 or 8)
            unsigned startPos = p[1];
            uint32_t draws[8] = {};
            uint32_t em[8] = {};
            unsigned emN = 0;
            for (unsigned r = 0; r < width && r < 8; r++) {
                draws[r] = oracleTokenAt(startPos + 1u + r, promptLen);
                setFakeLogitRow(r, draws[r]);
            }
            // Also compute exact emitted slice (matching nano_linear)
            for (unsigned r = 0; r < width && r < 8; r++) {
                em[emN++] = draws[r];
                if (draws[r] == file.eos_id || r + 1u == width || draws[r] != p[2 * (r + 1u)]) break;
            }
            if (gEvents) {
                fprintf(gEvents, "{\"req\":%d,\"kind\":\"copy\",\"pos\":%u,\"width\":%u,\"path\":[",
                        gReqIdx, startPos, width);
                for (unsigned r = 0; r < width; r++) fprintf(gEvents, "%s%u", r ? "," : "", p[2 * r]);
                fprintf(gEvents, "],\"draws\":[");
                for (unsigned r = 0; r < width; r++) fprintf(gEvents, "%s%u", r ? "," : "", draws[r]);
                fprintf(gEvents, "],\"emitted\":[");
                for (unsigned r = 0; r < emN; r++) fprintf(gEvents, "%s%u", r ? "," : "", em[r]);
                fprintf(gEvents, "]}\n");
            }
        } else {
            // Either prompt chunk (pos < promptLen) or plain 1-row decode (pos >= promptLen)
            unsigned lastPos = p[2 * (width - 1u) + 1u];
            uint32_t tok = oracleTokenAt(lastPos + 1u, promptLen);
            setFakeLogitRow(0, tok);
            // Log ONLY decode plain steps (when lastPos >= promptLen, not prompt prefill rows!)
            if (lastPos >= promptLen && gEvents) {
                fprintf(gEvents, "{\"req\":%d,\"kind\":\"plain\",\"pos\":%u,\"emitted\":[%u]}\n",
                        gReqIdx, lastPos, tok);
            }
        }
    }
    // Inject real SIGUSR1 cancel at configured command index if requested
    if (gReqIdx >= 0 && gReqIdx < gNumSpecs) {
        int cancelAt = gSpecs[gReqIdx].cancelAtCmd;
        if (cancelAt > 0 && gReqCmds == cancelAt) {
            kill(getpid(), SIGUSR1);
        }
    }
    completed = 1;
}
- (void)waitUntilCompleted {}
- (NSUInteger)status { return completed ? MTLCommandBufferStatusCompleted : MTLCommandBufferStatusError; }
- (NSError *)error { return nil; }
- (double)GPUStartTime { return 0.0; }
- (double)GPUEndTime { return 1e-6; }
@end

@interface SimDevice : NSObject
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o;
- (id)newCommandQueue;
- (id)commandBufferWithUnretainedReferences;
- (id)commandBuffer;
@end

@implementation SimDevice
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)o {
    (void)o;
    SimBuffer *b = [[SimBuffer alloc] init];
    b->length = n ? n : 16;
    if (b->length > 65536) {
        void *p = mmap(NULL, b->length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        require(p != MAP_FAILED, "mmap");
        b->contents = p;
        b->isMmap = 1;
    } else {
        b->contents = calloc(1, b->length);
        require(b->contents != NULL, "calloc");
        b->isMmap = 0;
    }
    return b;
}
- (id)newCommandQueue { return [self retain]; }
- (id)commandBufferWithUnretainedReferences { return [[[SimCommand alloc] init] autorelease]; }
- (id)commandBuffer { return [self commandBufferWithUnretainedReferences]; }
@end

// Hook nano_control (via linker/ASM rewrite in .sh) to track exact request boundaries
// (0x80000000|prompt starts a non-refused request; 0xfffffff1 is a refusal!)
int sim_nano_control(unsigned marker, unsigned value) {
    if ((marker & 0x80000000u) && marker != 0xfffffff0u && marker != 0xfffffff1u && marker != 0xfffffff2u) {
        gReqIdx++;
        gReqCmds = 0;
        gReqPrompt = (int)(marker & 0xffffu);
        if (gEvents) fflush(gEvents);
    } else if (marker == 0xfffffff1u) {
        // Refused request: advance scenario index so scenario alignment stays 1:1
        gReqIdx++;
        gReqCmds = 0;
        gReqPrompt = 0;
    }
    return nano_control(marker, value);
}

// =========================================================================
// Minimal in-memory graph & TekTable setup (zero real GGUF files touched!)
// =========================================================================

static id makePipe(NSString *name) {
    SimKernel *k = pipelines[name];
    if (!k) {
        k = [[SimKernel alloc] init];
        k->name = [name copy];
        pipelines[name] = k;
        [k release];
    }
    return k;
}

static Ref makeBufRef(size_t words) {
    Buffer b = [gpu newBufferWithLength:words * 4 options:MTLResourceStorageModeShared];
    return (Ref){b, 0, 0};
}

static void addDummyStep(Graph *g, NSString *name, unsigned threads, unsigned group, Ref r0) {
    Step *s = &g->steps[g->n++];
    memset(s, 0, sizeof(*s));
    s->pipeline = makePipe(name);
    s->threads = threads;
    s->group = group;
    s->n = 1;
    s->grid = ONE;
    s->args[0] = r0;
}

static void setupSyntheticWorker(void) {
    SimDevice *dev = [[SimDevice alloc] init];
    gpu = (id<MTLDevice>)dev;
    queue = [gpu newCommandQueue];
    pipelines = [[NSMutableDictionary alloc] init];

    // Minimal TekTable (all 262144 token IDs map to 1 byte 'x', EOS=2)
    static uint8_t tokRaw[262144];
    static uint32_t tokOff[262145];
    for (unsigned i = 0; i < 262144; i++) {
        tokRaw[i] = 'x';
        tokOff[i] = i;
    }
    tokOff[262144] = 262144;
    memset(&tek, 0, sizeof(tek));
    tek.raw = tokRaw;
    tek.offset = tokOff;
    memset(&file, 0, sizeof(file));
    file.eos_id = 2;

    // Core target buffers
    params = makeBufRef(2 * BATCH + 2);
    treeCtl = makeBufRef(64);
    ballots = makeBufRef(8192);
    logits = makeBufRef(8 * 262144);
    hidden = makeBufRef(3072);
    margin = makeBufRef(4);
    taps = makeBufRef(256);
    Ref dummy = makeBufRef(64);

    paramWords = params.b.contents;
    controlWords = treeCtl.b.contents;
    ballotWords = ballots.b.contents;
    logitWords = logits.b.contents;

    scorePipeline = makePipe(@"index_score");
    tapPipeline = makePipe(@"df_tap_norm");

    // Minimal target graphs (n >= 3 so steps = n - 2 never underflows, and [n-2] == read_hc!)
    Graph *targetGs[5] = {&single, &shortBlock, &block, &verify, &copyBlock};
    for (int gi = 0; gi < 5; gi++) {
        addDummyStep(targetGs[gi], @"bf_mv", 128, 128, dummy);
        addDummyStep(targetGs[gi], @"read_hc", 3072, 256, dummy);
        addDummyStep(targetGs[gi], @"bf_mv", 262144 * 32, 128, dummy);
    }
    addDummyStep(&screen, @"head_screen", 65536, 128, dummy);
    addDummyStep(&screen, @"h6_one", 196608, 128, dummy);
    addDummyStep(&maskScreen, @"head_screen", 65536, 128, dummy);
    addDummyStep(&maskScreen, @"h6_one", 196608, 128, dummy);
    addDummyStep(&screen4, @"head_screen4", 65536, 128, dummy);
    addDummyStep(&expandTree, @"tree_expand", 128, 128, dummy);
    addDummyStep(&drawTree, @"tree_accept", 32, 32, dummy);
    addDummyStep(&commitTree, @"df_tap_norm", 128, 128, taps); // replaced by mtpGatherStep in initMtpHost!
    addDummyStep(&contextGraph, @"ctx_dummy", 128, 128, dummy);
    addDummyStep(&advanceTree, @"tree_advance", 32, 32, dummy);

    // Minimal MTP state for initMtpHost() + mtpRowsInit()
    mtpCapacity = 1024;
    mtpInput = makeBufRef((size_t)mtpCapacity * 3072);
    mtpParams = makeBufRef(2 * (CTX + 4));
    mtpScores = makeBufRef(262144);
    mtpRing = mtpInput.b.contents;
    mtpHidden = hidden.b.contents;
    mtpArgs = mtpParams.b.contents;
    mtpSyncCapacity = mtpCapacity;
    mtpParamCapacity = CTX + 4;
    mtpSyncA = makeBufRef(MTP_SYNC_ROWS * 6144);
    mtpSyncBase = makeBufRef(MTP_SYNC_ROWS * 3072);
    mtpSyncX = makeBufRef(MTP_SYNC_ROWS * 3072);
    for (int j = 0; j < 3; j++) {
        mtpIndexParams[j] = makeBufRef(2 * BATCH + 2);
        mtpIndexWords[j] = mtpIndexParams[j].b.contents;
    }
    mtpIndexCfg = makeBufRef(3);
    mtpIndexW = dummy;
    mtpIndexNorm = dummy;
    mtpIndexBias = dummy;
    mtpIndexKeys = makeBufRef((size_t)CTX * 64);
    mtpIndexY = makeBufRef(MTP_SYNC_ROWS * 128);
    mtpForkStats = makeBufRef(64 * 8);
    mtpForkState = makeBufRef(32);
    mtpForkCfg = makeBufRef(4);
    mtpForkStateWords = mtpForkState.b.contents;
    mtpForkCfgWords = mtpForkCfg.b.contents;
    mtpHighIds = makeBufRef(257);
    mtpHighScores = makeBufRef(256);
    mtpHighIdsWords = mtpHighIds.b.contents;
    mtpHighIdsWords[0] = 0;

    mtpSyncInput = makePipe(@"mtp_sync_input");
    mtpSyncNorm = makePipe(@"mtp_sync_norm");
    mtpIndexKey = makePipe(@"index_key");
    for (int i = 1; i <= 8; i++) {
        NSString *sp = [NSString stringWithFormat:@"mtp_sync_proj%d", i];
        NSString *sk = [NSString stringWithFormat:@"mtp_sync_kv%d", i];
        mtpSyncProj[i] = makePipe(sp);
        mtpSyncKV[i] = makePipe(sk);
        mtpIndexProj[i] = mtpSyncProj[i];
    }

    // Build exact step counts expected by mtpRowsInit()
    addDummyStep(&mtpRead, @"read_hc", 3072, 256, dummy);
    mtpRead.steps[0].grid = ROWS;
    mtpRead.steps[0].n = 4;
    mtpRead.steps[0].args[3] = mtpInput;

    mtpGatherStep = (Step){.pipeline = makePipe(@"mtp_gather"), .threads = 768, .group = 256, .n = 5, .grid = ONE,
                           .args = {hidden, mtpInput, params, treeCtl, dummy}};
    mtpLinearStep = mtpRead.steps[0];
    mtpLinearStep.pipeline = makePipe(@"mtp_linear_hc");
    mtpLinearStep.n = 7;

    for (int i = 0; i < 24; i++) {
        NSString *nm = (i == 6) ? @"cache_kv" : (i == 7) ? @"mqa" : (i == 0) ? @"mtp_input" : (i == 2) ? @"mtp_norm" : @"bf_mv";
        addDummyStep(&mtpBody, nm, 256, 256, dummy);
        mtpBody.steps[i].n = (i == 0) ? 6 : (i == 7) ? 5 : 4;
        for (unsigned a = 0; a < mtpBody.steps[i].n; a++) mtpBody.steps[i].args[a] = dummy;
        if (i == 0) { mtpBody.steps[i].args[1] = mtpInput; mtpBody.steps[i].args[5] = mtpParams; }
        if (i == 6) { mtpBody.steps[i].args[3] = mtpParams; }
        if (i == 7) { mtpBody.steps[i].args[3] = mtpParams; }
    }
    for (int i = 0; i < 5; i++) {
        NSString *nm = (i == 3) ? @"index_score" : @"index_query";
        addDummyStep(&mtpQuery, nm, 128, 128, dummy);
        mtpQuery.steps[i].n = (i == 3) ? 5 : 3;
        for (unsigned a = 0; a < mtpQuery.steps[i].n; a++) mtpQuery.steps[i].args[a] = dummy;
    }
    addDummyStep(&mtpShort, @"head_screen", 65536, 128, dummy);
    addDummyStep(&mtpHighDot, @"mtp_high_scores", 128, 128, dummy);
    addDummyStep(&mtpFork, @"tree_peaks", 16384, 256, dummy);
    addDummyStep(&mtpFork, @"mtp_fork", 32, 32, dummy);
    addDummyStep(&mtpChoose, @"tree_peaks", 16384, 256, dummy);
    addDummyStep(&mtpChoose, @"mtp_pick", 32, 32, dummy);
    addDummyStep(&mtpForkSel1, @"mtp_tile_stats", 16384, 256, dummy);
    addDummyStep(&mtpForkSel1, @"mtp_fork_sel1", 32, 32, dummy);
    addDummyStep(&mtpForkSel2, @"mtp_tile_stats", 16384, 256, dummy);
    addDummyStep(&mtpForkSel2, @"mtp_fork_sel2", 32, 32, dummy);
    addDummyStep(&mtpForkHigh1, @"mtp_tile_stats", 16384, 256, dummy);
    addDummyStep(&mtpForkHigh1, @"mtp_fork_high1", 32, 32, dummy);
    addDummyStep(&mtpForkHigh2, @"mtp_tile_stats", 16384, 256, dummy);
    addDummyStep(&mtpForkHigh2, @"mtp_fork_high2", 32, 32, dummy);

    // Also support yield957 graphs if compiled with bench/nano_yield957.patch!
#ifdef NANO_ACCEPT_YIELD
    makePipe(@"mtp_yield1"); makePipe(@"mtp_yield2"); makePipe(@"mtp_yield3");
    yieldBuild();
#endif
    // Production 957 + CDF3 + HIGH128 flags
    binaryWire = 1;
    treeEnabled = 1;
    treeQueue = 0;
    mtpOnly = 1;
    mtpWireExperiment = 957;
    draftPath = "synthetic";
    loadOptions();
    signal(SIGUSR1, cancel);
}

int main(void) {
    @autoreleasepool {
        const char *sc = getenv("SCENARIO_FILE");
        const char *ev = getenv("EVENTS_LOG");
        require(sc != NULL && ev != NULL, "need SCENARIO_FILE and EVENTS_LOG");
        loadScenarios(sc);
        gEvents = fopen(ev, "w");
        require(gEvents != NULL, "open EVENTS_LOG");
        setupSyntheticWorker();
        int rc = serveNative();
        fflush(gEvents);
        fclose(gEvents);
        return rc;
    }
}
