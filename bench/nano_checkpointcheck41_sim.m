// Stateful fake-Metal worker harness for independent checkpoint differential
// verification (bench/nano_checkpointcheck41*). CPU-only: no GPU, no lock,
// zero weight-page reads from GGUF shards.
//
// Tracks cryptographic semantic state across:
//   - All nstates (64) recurrent buffers (conv + GDP), storing a 64-byte StateTag
//     at BOTH the head and tail of every active ring slot (pos & 7) inside
//     FakeBuffer->contents so CPU memcpy, MTLBlitCommandEncoder, or Metal copy
//     kernels preserve (or expose truncation/corruption of) state automatically.
//   - All 8 attention KV caches & 8 indexer key caches (including tree_cache).
//   - MTP ring (1024 slots), MTP KV cache, MTP index keys, count & synced watermark.
//   - Exact prefill step schedule (graph, startPos, width, activeTile) per request.
//   - Deterministic cancellation via CANCEL_SPEC="reqIdx:prefill|decode:stepNum".
//   - Negative-control fault injection via INJECT_BUG="state_tail|kv_stale|mtp_ring".
//
// Emits per-request JSONL summary to CHECK_LOG and produces deterministic
// state-dependent NAS1 output tokens so any state/KV/key/MTP divergence from a
// cold single-request run surfaces both as assertion failure and token mismatch.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
#include <sys/mman.h>
#include <stdint.h>
#include <string.h>

#define CHECKF(ok, ...) do { \
    if(!(ok)){ fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } \
} while(0)

static FILE *checkLog;
static size_t baselineAlloc, extraAlloc, totalAlloc;
static unsigned simReady;

static uint64_t mix64(uint64_t a, uint64_t b){
    uint64_t x = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

enum { STATE_MAGIC = 0x53544154ULL, MTPROW_MAGIC = 0x4d545052ULL };
typedef struct {
    uint64_t magic;
    uint64_t tokenHash;   // depends on (stateIdx, ids[0..pos-1])
    uint64_t blockHash;   // depends on exact (startPos, width, activeTile) schedule
    uint32_t stateIdx;
    uint32_t pos;
    uint32_t slot;
    uint32_t steps;
    uint64_t pad1;
    uint64_t pad2;
} StateTag;
_Static_assert(sizeof(StateTag) == 56 || sizeof(StateTag) == 64, "tag size");

typedef struct {
    uint64_t magic;
    uint64_t hash;
    int32_t tok;
    uint32_t logicalPos;
    uint32_t valid;
    uint32_t pad;
} MtpRowTag;
_Static_assert(sizeof(MtpRowTag) == 32, "mtp row tag size");

typedef struct {
    uint64_t hash;
    int32_t tok;
    uint32_t logicalPos;
    uint32_t valid;
} SlotShadow;

@interface FakeBuffer : NSObject {
@public
    NSUInteger length;
    char *contents;
    unsigned serial;
    int mapped;
    int stateIdx;     // 0..nstates-1 if recurrent state buffer, else -1
    int kvLayer;      // 0..7 if target KV, 8 if mtpKV, else -1
    int keyLayer;     // 0..7 if target keys, 8 if mtpIndexKeys, else -1
    int isMtpRing;    // 1 if mtpInput ring
}
@end
@implementation FakeBuffer
- (NSUInteger)length { return length; }
- (void *)contents { return contents; }
- (void)dealloc { if(!mapped) munmap(contents,length); [super dealloc]; }
@end

@interface FakeKernel : NSObject { @public NSString *name; } @end
@implementation FakeKernel
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)staticThreadgroupMemoryLength { return 0; }
@end

// Global shadow state
static unsigned numKvLayers, numKeyLayers;
static FakeBuffer *targetKvBufs[16], *targetKeyBufs[16];
static FakeBuffer *mtpKvBuf, *mtpKeyBuf, *mtpRingBuf;
static SlotShadow *kvShadow[9];   // 0..7 target, 8 MTP
static SlotShadow *keyShadow[9];  // 0..7 target, 8 MTP

// Request-level tracking
static int reqIndex = -1;
static unsigned reqPrompt, reqCached, reqCancelled, reqDecodeSteps, reqPrefillCount, reqFinalPos;
static uint64_t reqBlitCopies, reqComputeStateCopies;
static int cancelReq = -1, cancelStage = 0, cancelAt = -1; // stage: 1=prefill, 2=decode
static int injectBug = 0; // 1=state_tail, 2=kv_stale, 3=mtp_ring, 4=key_stale
static int injectArmed = 0;

typedef struct {
    unsigned startPos, width, activeTile;
    char kind[24];
} PrefillRec;
static PrefillRec prefillLog[512];
static unsigned prefillLogN;

static void writeMtpRingSlot(unsigned sl, int32_t tok, unsigned lp){
    if(!mtpRingBuf) return;
    MtpRowTag tag = {
        MTPROW_MAGIC,
        mix64(0x70000ULL, ((uint64_t)(uint32_t)tok << 32) | lp),
        tok, lp, 1, 0
    };
    char *row = mtpRingBuf->contents + (size_t)(sl & 1023u) * 12288u;
    memcpy(row, &tag, sizeof tag);
    memcpy(row + 12288u - sizeof tag, &tag, sizeof tag);
}

static int readMtpRingSlot(unsigned sl, MtpRowTag *out){
    if(!mtpRingBuf) return 0;
    MtpRowTag head, tail;
    char *row = mtpRingBuf->contents + (size_t)(sl & 1023u) * 12288u;
    memcpy(&head, row, sizeof head);
    memcpy(&tail, row + 12288u - sizeof tail, sizeof tail);
    if(head.magic != MTPROW_MAGIC || tail.magic != MTPROW_MAGIC) return 0;
    if(memcmp(&head, &tail, sizeof head) != 0) return -1;
    *out = head;
    return 1;
}

static void writeStateSlot(FakeBuffer *b, unsigned slot, const StateTag *tag){
    size_t slotBytes = b->length / 8;
    require(slot < 8 && slotBytes >= 128, "bad state slot geometry");
    memcpy(b->contents + slot * slotBytes, tag, sizeof(StateTag));
    memcpy(b->contents + (slot + 1) * slotBytes - sizeof(StateTag), tag, sizeof(StateTag));
}

static int readStateSlot(FakeBuffer *b, unsigned slot, StateTag *out){
    size_t slotBytes = b->length / 8;
    require(slot < 8 && slotBytes >= 128, "bad state slot geometry");
    StateTag head, tail;
    memcpy(&head, b->contents + slot * slotBytes, sizeof(StateTag));
    memcpy(&tail, b->contents + (slot + 1) * slotBytes - sizeof(StateTag), sizeof(StateTag));
    if(head.magic != STATE_MAGIC || tail.magic != STATE_MAGIC) return 0;
    if(memcmp(&head, &tail, sizeof(StateTag)) != 0) return -1; // truncated or corrupted copy!
    *out = head;
    return 1;
}

static uint64_t prefixTokenDigest(const int32_t *toks, unsigned n, uint64_t salt){
    uint64_t h = mix64(salt, 0x123456789abcdef0ULL);
    for(unsigned i = 0; i < n; i++) h = mix64(h, ((uint64_t)(uint32_t)toks[i] << 32) | i);
    return h;
}

static uint64_t currentStateDigest(unsigned pos){
    uint64_t h = 0xfeedfacecafebeefULL;
    unsigned slot = pos & 7u;
    for(unsigned i = 0; i < nstates; i++){
        FakeBuffer *b = (FakeBuffer *)states[i];
        StateTag tag;
        int ok = readStateSlot(b, slot, &tag);
        if(ok <= 0) return 0;
        h = mix64(h, tag.tokenHash);
        h = mix64(h, ((uint64_t)tag.pos << 32) | tag.stateIdx);
    }
    return h;
}

static uint64_t shadowRangeDigest(const SlotShadow *arr, unsigned n){
    uint64_t h = 0xabcdef0123456789ULL;
    for(unsigned i = 0; i < n; i++){
        if(!arr[i].valid) return 0;
        h = mix64(h, arr[i].hash);
        h = mix64(h, ((uint64_t)(uint32_t)arr[i].tok << 32) | arr[i].logicalPos);
    }
    return h;
}

static unsigned causalEndHost(const unsigned *p, unsigned row){
    return p[2 * BATCH + 1] == 2 ? p[1] + p[2 * (16 + row) + 1] : p[2 * row + 1];
}
static unsigned physicalKeyHost(const unsigned *p, unsigned row, unsigned j){
    if(p[2 * BATCH + 1] != 2 || j < p[1]) return j;
    return p[1] + ((p[2 * (20 + row)] >> (2 * (j - p[1]))) & 3u);
}

// Tracked dispatch record inside a command buffer
typedef struct {
    char name[48];
    FakeBuffer *bound[16];
    NSUInteger offsets[16];
    NSUInteger gx, gy, lx;
    int indirect;
} DispatchRec;

@interface FakeCommand : NSObject {
@public
    DispatchRec *ops;
    unsigned nops, capops;
    int isTree, isHead, isMtpOnly;
}
- (void)addOp:(const DispatchRec *)r;
@end

@interface FakeEncoder : NSObject {
@public
    FakeCommand *cmd;
    FakeKernel *kernel;
    FakeBuffer *bound[16];
    NSUInteger offsets[16];
}
@end

@interface FakeBlitEncoder : NSObject {
@public
    FakeCommand *cmd;
}
@end

@implementation FakeBlitEncoder
- (void)copyFromBuffer:(FakeBuffer *)src sourceOffset:(NSUInteger)srcOff
              toBuffer:(FakeBuffer *)dst destinationOffset:(NSUInteger)dstOff
                  size:(NSUInteger)size {
    require(src && dst && srcOff + size <= src->length && dstOff + size <= dst->length, "bad blit copy bounds");
    if(simReady){
        memcpy(dst->contents + dstOff, src->contents + srcOff, size);
        reqBlitCopies++;
        if(injectBug == 1 && injectArmed && dst->stateIdx == 31 && size >= 64){
            // Corrupt last byte of restored state slot to prove tail-tag check catches partial/corrupted copies!
            dst->contents[dstOff + size - 1] ^= 0xff;
            injectArmed = 0;
        }
    }
}
- (void)endEncoding {}
@end

@implementation FakeEncoder
- (void)setComputePipelineState:(id)p { require(p != nil, "nil pipeline"); kernel = p; }
- (void)setBuffer:(FakeBuffer *)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    require(b != nil && off < b->length && i < 16, "bad binding");
    bound[i] = b; offsets[i] = off;
}
- (void)setBuffers:(FakeBuffer *const *)b offsets:(const NSUInteger *)off withRange:(NSRange)r {
    for(NSUInteger i = 0; i < r.length; i++) [self setBuffer:b[i] offset:off[i] atIndex:r.location + i];
}
- (void)memoryBarrierWithScope:(NSUInteger)s { (void)s; }
- (void)run:(MTLSize)a group:(MTLSize)g indirect:(int)ind {
    require(kernel && a.width && a.height && g.width, "empty dispatch");
    if(!simReady) return;
    DispatchRec r;
    memset(&r, 0, sizeof r);
    snprintf(r.name, sizeof r.name, "%s", kernel->name.UTF8String);
    for(int i = 0; i < 16; i++){ r.bound[i] = bound[i]; r.offsets[i] = offsets[i]; }
    r.gx = a.width; r.gy = a.height; r.lx = g.width; r.indirect = ind;
    if(!strcmp(r.name, "tree_accept")) cmd->isTree = 1;
    for(int i = 0; i < 16; i++) if(bound[i] && bound[i] == (FakeBuffer *)logits.b) cmd->isHead = 1;
    [cmd addOp:&r];
}
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)g { [self run:a group:g indirect:0]; }
- (void)dispatchThreads:(MTLSize)a threadsPerThreadgroup:(MTLSize)g { [self run:a group:g indirect:0]; }
- (void)dispatchThreadgroupsWithIndirectBuffer:(FakeBuffer *)b indirectBufferOffset:(NSUInteger)off threadsPerThreadgroup:(MTLSize)g {
    (void)b; (void)off;
    [self run:MTLSizeMake(1, 1, 1) group:g indirect:1];
}
- (void)endEncoding {}
@end

static void executeRecurrent(FakeBuffer *sb, const unsigned *p, const char *kname, unsigned width, unsigned activeTileNow){
    int idx = sb->stateIdx;
    require(idx >= 0 && (unsigned)idx < nstates, "untracked state buffer");
    const int isTree = (p[2 * BATCH + 1] == 2);
    unsigned pos0 = p[1];
    StateTag cur;
    memset(&cur, 0, sizeof cur);
    if(pos0 == 0){
        cur.magic = STATE_MAGIC;
        cur.stateIdx = (unsigned)idx;
        cur.pos = 0;
        cur.slot = 0;
        cur.steps = 0;
        cur.tokenHash = mix64(0x10000ULL + (uint64_t)idx, 0x123456789abcdef0ULL);
        cur.blockHash = mix64(0x20000ULL + (uint64_t)idx, 0ULL);
    } else {
        if(injectBug == 1 && injectArmed && idx == 31){
            // Negative control: corrupt tail byte of recurrent state 31 before read to prove detection!
            size_t slotBytes = sb->length / 8;
            sb->contents[(pos0 & 7u) * slotBytes + slotBytes - 1] ^= 0xff;
            injectArmed = 0;
        }
        int ok = readStateSlot(sb, pos0 & 7u, &cur);
        CHECKF(ok != -1, "CHECK FAIL: corrupted/truncated recurrent state slot (head/tail tag mismatch)!");
        CHECKF(ok == 1, "CHECK FAIL: missing recurrent state tag at pos=%u slot=%u state=%d!", pos0, pos0 & 7u, idx);
        CHECKF(cur.stateIdx == (unsigned)idx, "CHECK FAIL: wrong state buffer index %u != %d!", cur.stateIdx, idx);
        CHECKF(cur.pos == pos0, "CHECK FAIL: recurrent state pos mismatch: slot has %u, expected %u!", cur.pos, pos0);
        // Verify tokenHash matches exact current request prefix ids[0..pos0-1]!
        const int32_t *curIds = *nano_mtp_host.tokens;
        uint64_t wantTokHash = prefixTokenDigest(curIds, pos0, 0x10000ULL + (uint64_t)idx);
        CHECKF(cur.tokenHash == wantTokHash,
                "CHECK FAIL: recurrent state %d at pos=%u has stale/wrong token history!", idx, pos0);
    }

    if(!isTree){
        StateTag next = cur;
        for(unsigned t = 0; t < width; t++){
            unsigned tok = p[2 * t];
            unsigned pos = p[2 * t + 1];
            require(pos == pos0 + t, "non-contiguous linear recurrent positions");
            next.tokenHash = mix64(next.tokenHash, ((uint64_t)tok << 32) | pos);
        }
        next.pos = pos0 + width;
        next.slot = next.pos & 7u;
        next.steps++;
        next.blockHash = mix64(next.blockHash, ((uint64_t)pos0 << 32) | ((uint64_t)width << 12) | activeTileNow);
        // conv_block/gdp_block writes final slot ((pos0+width)&7) (or every slot if p[MAX_BATCH].y != 0)
        if(p[2 * BATCH + 1]){
            StateTag step = cur;
            for(unsigned t = 0; t < width; t++){
                unsigned tok = p[2 * t], pos = p[2 * t + 1];
                step.tokenHash = mix64(step.tokenHash, ((uint64_t)tok << 32) | pos);
                step.pos = pos + 1;
                step.slot = step.pos & 7u;
                step.steps++;
                step.blockHash = next.blockHash;
                writeStateSlot(sb, step.slot, &step);
            }
        } else {
            writeStateSlot(sb, next.slot, &next);
        }
        (void)kname;
    } else {
        // Tree verify: 4 rows with parent indices p[16+t].x (t=0..width-1)
        StateTag node[8];
        for(unsigned t = 0; t < width; t++){
            StateTag par = cur;
            if(t > 0){
                unsigned parIdx = p[2 * (16 + t)];
                require(parIdx < t, "bad tree parent");
                par = node[parIdx];
            }
            unsigned tok = p[2 * t];
            unsigned logPos = pos0 + p[2 * (16 + t) + 1];
            par.tokenHash = mix64(par.tokenHash, ((uint64_t)tok << 32) | logPos);
            par.pos = logPos + 1;
            par.slot = (pos0 + t + 1) & 7u;
            par.steps++;
            node[t] = par;
            writeStateSlot(sb, (pos0 + t + 1) & 7u, &par);
        }
    }
}

static void executeTreeState(FakeBuffer *sb, const unsigned *p, const unsigned *ctl){
    unsigned n = ctl[24], src = ctl[19 + n] + 1;
    if(src != n){
        StateTag tag;
        int ok = readStateSlot(sb, (p[1] + src) & 7u, &tag);
        require(ok == 1, "CHECK FAIL: tree_state reading invalid source slot");
        tag.slot = (p[1] + n) & 7u;
        writeStateSlot(sb, tag.slot, &tag);
    }
}

static void executeKvOrKeyWrite(SlotShadow *arr, int isKey, int layer, const unsigned *p, unsigned width, int isMtpSync){
    const int32_t *curIds = *nano_mtp_host.tokens;
    const int isTree = (!isMtpSync && p[2 * BATCH + 1] == 2);
    for(unsigned t = 0; t < width; t++){
        unsigned phys = isMtpSync ? p[2 * t + 1] : p[2 * t + 1];
        unsigned tok = p[2 * t];
        unsigned logPos = isTree ? causalEndHost(p, t) : phys;
        require(phys < CTX, "KV/key write out of bounds");
        if(!isTree && !isMtpSync){
            require(tok == (unsigned)curIds[phys], "KV/key token mismatch vs ids[]");
        }
        uint64_t salt = (isKey ? 0x50000ULL : 0x30000ULL) + (uint64_t)layer;
        arr[phys].tok = (int32_t)tok;
        arr[phys].logicalPos = logPos;
        arr[phys].hash = mix64(salt, ((uint64_t)tok << 32) | logPos);
        arr[phys].valid = 1;
    }
    if(injectBug == 2 && injectArmed && !isKey && layer == 0 && !isMtpSync && width > 1 && p[1] + width > 650){
        // Negative control: corrupt KV at pos 650 to prove reader validation catches stale KV!
        arr[650].tok ^= 0x5555;
        arr[650].hash ^= 0xdeadbeefULL;
        injectArmed = 0;
    }
    if(injectBug == 4 && injectArmed && isKey && layer == 0 && !isMtpSync && width > 1 && p[1] + width > 2050){
        // Negative control: corrupt indexer key at pos 1500 right before >2048 index_score read!
        arr[1500].tok ^= 0x3333;
        arr[1500].hash ^= 0xbaadf00dULL;
        injectArmed = 0;
    }
}

static void executeTreeCache(SlotShadow *arr, const unsigned *p, const unsigned *ctl, const unsigned *cfg){
    unsigned base = cfg[1] ? p[1] : 0;
    for(unsigned j = 1; j < ctl[24]; j++){
        unsigned src = ctl[20 + j];
        if(j != src){
            arr[base + j] = arr[base + src];
            arr[base + j].logicalPos = base + j;
        }
    }
}

static void verifyKvOrKeyRead(const SlotShadow *arr, int isKey, int layer, const unsigned *p, unsigned width, int isMtp){
    const int32_t *curIds = *nano_mtp_host.tokens;
    if(isMtp){
        // MTP attention/index reads positions 0..pos (params[0].y = pos)
        unsigned endPos = p[1];
        for(unsigned j = 0; j < endPos; j++){
            CHECKF(arr[j].valid, "CHECK FAIL: MTP %s[%u] uninitialized (pos=%u)!", isKey ? "key" : "kv", j, endPos);
            // MTP sync at position j uses token ids[j+1] paired with hidden[j]!
            CHECKF(arr[j].tok == curIds[j + 1],
                    "CHECK FAIL: stale MTP %s[%u]: has tok %d, expected ids[%u]=%d!",
                    isKey ? "key" : "kv", j, arr[j].tok, j + 1, curIds[j + 1]);
        }
        return;
    }
    const int isTree = (p[2 * BATCH + 1] == 2);
    unsigned maxEnd = 0;
    for(unsigned t = 0; t < width; t++){
        unsigned ce = causalEndHost(p, t);
        if(ce > maxEnd) maxEnd = ce;
    }
    // Check prefix 0..min(p[1], maxEnd)-1 once (all rows share prefix before tree root)
    unsigned sharedEnd = isTree ? p[1] : (maxEnd + 1);
    for(unsigned j = 0; j < sharedEnd; j++){
        CHECKF(arr[j].valid, "CHECK FAIL: target %s layer %d pos %u uninitialized!", isKey ? "key" : "kv", layer, j);
        CHECKF(arr[j].tok == curIds[j],
                "CHECK FAIL: stale target %s layer %d pos %u: has tok %d, expected %d!",
                isKey ? "key" : "kv", layer, j, arr[j].tok, curIds[j]);
    }
    if(isTree){
        for(unsigned t = 0; t < width; t++){
            unsigned ce = causalEndHost(p, t);
            for(unsigned j = p[1]; j <= ce; j++){
                unsigned phys = physicalKeyHost(p, t, j);
                CHECKF(arr[phys].valid, "CHECK FAIL: tree target %s layer %d phys %u uninitialized!", isKey ? "key" : "kv", layer, phys);
            }
        }
    }
}

static unsigned stateDependentToken(unsigned pos, uint64_t stateD, uint64_t kvD, uint64_t keyD){
    // Emit EOS deterministically after 16 generated tokens past reqPrompt so
    // limit>=512 requests (for NANO_LONG_DRAFT=1 budget gate) finish quickly
    // at the exact same position in both tree and target-only linear modes.
    if(reqPrompt && pos >= reqPrompt + 16 && (pos - reqPrompt) == 16) return file.eos_id;
    uint64_t h = mix64(pos, stateD);
    h = mix64(h, kvD);
    h = mix64(h, keyD);
    if(pos % 160 < 20) return 2000 + (unsigned)(h % 5);
    return 2000 + (unsigned)(h % 60000);
}

static uint64_t expectedStateDigestFromIds(const int32_t *toks, unsigned pos){
    uint64_t h = 0xfeedfacecafebeefULL;
    for(unsigned i = 0; i < nstates; i++){
        uint64_t th = prefixTokenDigest(toks, pos, 0x10000ULL + (uint64_t)i);
        h = mix64(h, th);
        h = mix64(h, ((uint64_t)pos << 32) | i);
    }
    return h;
}

static uint64_t expectedShadowDigestFromIds(const int32_t *toks, unsigned n, uint64_t salt){
    uint64_t h = 0xabcdef0123456789ULL;
    for(unsigned i = 0; i < n; i++){
        uint64_t sh = mix64(salt, ((uint64_t)(uint32_t)toks[i] << 32) | i);
        h = mix64(h, sh);
        h = mix64(h, ((uint64_t)(uint32_t)toks[i] << 32) | i);
    }
    return h;
}

@implementation FakeCommand
- (id)init {
    self = [super init];
    capops = 64;
    ops = calloc(capops, sizeof(DispatchRec));
    return self;
}
- (void)dealloc { free(ops); [super dealloc]; }
- (void)addOp:(const DispatchRec *)r {
    if(nops == capops){ capops *= 2; ops = realloc(ops, capops * sizeof(DispatchRec)); }
    ops[nops++] = *r;
}
- (id)computeCommandEncoder { FakeEncoder *e = [[FakeEncoder new] autorelease]; e->cmd = self; return e; }
- (id)computeCommandEncoderWithDispatchType:(NSUInteger)t { (void)t; return [self computeCommandEncoder]; }
- (id)blitCommandEncoder { FakeBlitEncoder *e = [[FakeBlitEncoder new] autorelease]; e->cmd = self; return e; }
- (void)commit {
    if(!simReady) return;
    unsigned *p = params.b.contents;
    unsigned width = p[2 * BATCH];
    const int32_t *curIds = *nano_mtp_host.tokens;
    int sawTargetConv = 0;
    unsigned stepStartPos = p[1];

    for(unsigned oi = 0; oi < nops; oi++){
        DispatchRec *op = &ops[oi];
        if(op->indirect) continue; // provisional GPU-decided yield957 pass (params written on GPU)
        const char *k = op->name;

        // 1. Recurrent state kernels, MTP propose, & tree_accept (must run in exact GPU order!)
        if(!strncmp(k, "mtp_fork", 8) || !strcmp(k, "mtp_choose") || !strcmp(k, "mtp_pick")){
            // Populate params[1..3].x matching exact target token at pos+1 so lossless tree_accept
            // produces identical tokens to target-only linear decode when states/KV/keys are valid!
            unsigned pos = p[1];
            uint64_t sd1 = expectedStateDigestFromIds(curIds, pos + 1);
            uint64_t kvd1 = expectedShadowDigestFromIds(curIds, pos + 1, 0x30000ULL);
            uint64_t keyd1 = expectedShadowDigestFromIds(curIds, pos + 1, 0x50000ULL);
            p[2] = stateDependentToken(pos + 1, sd1, kvd1, keyd1);
            for(unsigned t = 2; t < 4; t++) p[2 * t] = stateDependentToken(pos + t, sd1, kvd1, keyd1);
        } else if(!strcmp(k, "tree_accept")){
            unsigned pos = p[1];
            uint64_t sd = currentStateDigest(pos + 1);
            uint64_t kvd = shadowRangeDigest(kvShadow[0], pos + 1);
            uint64_t keyd = shadowRangeDigest(keyShadow[0], pos + 1);
            CHECKF(sd != 0 && kvd != 0 && keyd != 0, "CHECK FAIL: invalid state/kv/key digest in tree_accept at pos=%u", pos);
            unsigned *ctl = treeCtl.b.contents;
            unsigned tok1 = stateDependentToken(pos + 1, sd, kvd, keyd);
            // Accept 2 if draft row 1 matched tok1 AND tok1 is not EOS, else accept 1!
            unsigned acceptN = (p[2] == tok1 && tok1 != file.eos_id && ((mix64(pos, sd) >> 62) & 1u)) ? 2u : 1u;
            ctl[0] = ctl[24] = acceptN;
            ctl[25] = ctl[29] = 0;
            for(unsigned t = 0; t < 4; t++) ctl[20 + t] = t;
            ctl[12] = tok1;
            if(acceptN == 2){
                uint64_t sdEnd = currentStateDigest(pos + 2);
                uint64_t kvdEnd = shadowRangeDigest(kvShadow[0], pos + 2);
                uint64_t keydEnd = shadowRangeDigest(keyShadow[0], pos + 2);
                CHECKF(sdEnd != 0 && kvdEnd != 0 && keydEnd != 0, "CHECK FAIL: invalid end digest in tree_accept");
                ctl[13] = stateDependentToken(pos + 2, sdEnd, kvdEnd, keydEnd);
            }
            reqDecodeSteps++;
            if(reqIndex == cancelReq && cancelStage == 2 && (int)reqDecodeSteps == cancelAt){
                cancelled = 1;
                reqCancelled = 1;
            }
        } else if(!strcmp(k, "conv") || !strcmp(k, "conv_block")){
            sawTargetConv = 1;
            unsigned w = !strcmp(k, "conv") ? 1u : width;
            const unsigned *pp = (const unsigned *)(op->bound[3]->contents + op->offsets[3]);
            executeRecurrent(op->bound[2], pp, k, w, activeHistoryTile);
            if(pp[2 * BATCH + 1] != 2) reqFinalPos = pp[1] + w;
        } else if(!strcmp(k, "gdp") || !strcmp(k, "gdp_block")){
            unsigned w = !strcmp(k, "gdp") ? 1u : width;
            executeRecurrent(op->bound[5], (const unsigned *)(op->bound[7]->contents + op->offsets[7]), k, w, activeHistoryTile);
        } else if(!strcmp(k, "tree_state")){
            const unsigned *pp = (const unsigned *)(op->bound[1]->contents + op->offsets[1]);
            const unsigned *ctl = (const unsigned *)(op->bound[2]->contents + op->offsets[2]);
            executeTreeState(op->bound[0], pp, ctl);
            reqFinalPos = pp[1] + ctl[24];
        }
        // 2. Target & MTP KV / Indexer key writes
        else if(!strcmp(k, "cache_kv")){
            FakeBuffer *dst = op->bound[2];
            const unsigned *pp = (const unsigned *)(op->bound[3]->contents + op->offsets[3]);
            if(dst->kvLayer >= 0 && dst->kvLayer < 8){
                executeKvOrKeyWrite(kvShadow[dst->kvLayer], 0, dst->kvLayer, pp, (unsigned)op->gy, 0);
            } else if(dst->kvLayer == 8){
                executeKvOrKeyWrite(kvShadow[8], 0, 8, pp, 1, 1);
            }
        } else if(!strncmp(k, "mtp_sync_kv", 11)){
            unsigned nMult = (unsigned)atoi(k + 11);
            if(!nMult) nMult = 1;
            const unsigned *pp = (const unsigned *)(op->bound[4]->contents + op->offsets[4]);
            executeKvOrKeyWrite(kvShadow[8], 0, 8, pp, (unsigned)op->gy * nMult, 1);
        } else if(!strcmp(k, "index_key")){
            FakeBuffer *dst = op->bound[3];
            const unsigned *pp = (const unsigned *)(op->bound[4]->contents + op->offsets[4]);
            if(dst->keyLayer >= 0 && dst->keyLayer < 8){
                executeKvOrKeyWrite(keyShadow[dst->keyLayer], 1, dst->keyLayer, pp, (unsigned)op->gy, 0);
            } else if(dst->keyLayer == 8){
                executeKvOrKeyWrite(keyShadow[8], 1, 8, pp, (unsigned)op->gy, 1);
            }
        } else if(!strcmp(k, "tree_cache")){
            FakeBuffer *dst = op->bound[0];
            const unsigned *pp = (const unsigned *)(op->bound[1]->contents + op->offsets[1]);
            const unsigned *ctl = (const unsigned *)(op->bound[2]->contents + op->offsets[2]);
            const unsigned *cfg = (const unsigned *)(op->bound[3]->contents + op->offsets[3]);
            if(dst->kvLayer >= 0 && dst->kvLayer < 8) executeTreeCache(kvShadow[dst->kvLayer], pp, ctl, cfg);
            else if(dst->keyLayer >= 0 && dst->keyLayer < 8) executeTreeCache(keyShadow[dst->keyLayer], pp, ctl, cfg);
        }
        // 3. Target & MTP KV / Indexer key reads (validation!)
        else if(!strcmp(k, "mqa") || !strcmp(k, "mqa_part") || !strncmp(k, "mqa_tile", 8)){
            FakeBuffer *kvb = op->bound[1];
            const unsigned *pp = (const unsigned *)(op->bound[3]->contents + op->offsets[3]);
            if(kvb->kvLayer >= 0 && kvb->kvLayer < 8){
                verifyKvOrKeyRead(kvShadow[kvb->kvLayer], 0, kvb->kvLayer, pp, width, 0);
            } else if(kvb->kvLayer == 8){
                verifyKvOrKeyRead(kvShadow[8], 0, 8, pp, 1, 1);
            }
        } else if(!strcmp(k, "index_score") || !strcmp(k, "long_dot")){
            FakeBuffer *kb = op->bound[1];
            const unsigned *pp = (const unsigned *)(op->bound[4]->contents + op->offsets[4]);
            if(kb->keyLayer >= 0 && kb->keyLayer < 8){
                verifyKvOrKeyRead(keyShadow[kb->keyLayer], 1, kb->keyLayer, pp, width, 0);
            } else if(kb->keyLayer == 8){
                verifyKvOrKeyRead(keyShadow[8], 1, 8, pp, 1, 1);
            }
        }
        // 4. MTP ring writes & reads (stored inside mtpInput.b.contents head+tail so CPU memcpy in checkpoints is tested!)
        else if(!strcmp(k, "read_hc") && op->bound[3] && op->bound[3]->isMtpRing){
            // Prompt MTP readout: writes op->gy rows into ring starting at offsets[3]/12288
            unsigned slot0 = (unsigned)(op->offsets[3] / 12288u);
            unsigned count = (unsigned)op->gy;
            unsigned srcRowOff = (unsigned)(op->offsets[0] / (3 * 3072 * 4));
            unsigned basePos = p[1] + srcRowOff;
            for(unsigned r = 0; r < count; r++){
                unsigned sl = (slot0 + r) & 1023u;
                unsigned lp = basePos + r;
                writeMtpRingSlot(sl, curIds[lp], lp);
            }
        } else if(!strcmp(k, "mtp_linear_hc")){
            const unsigned *pp = (const unsigned *)(op->bound[5]->contents + op->offsets[5]);
            unsigned basePos = pp[1];
            for(unsigned r = 0; r < (unsigned)op->gy; r++){
                unsigned lp = basePos + r;
                writeMtpRingSlot(lp & 1023u, curIds[lp], lp);
            }
        } else if(!strcmp(k, "mtp_gather")){
            const unsigned *pp = (const unsigned *)(op->bound[2]->contents + op->offsets[2]);
            const unsigned *ctl = (const unsigned *)(op->bound[3]->contents + op->offsets[3]);
            unsigned basePos = pp[1];
            for(unsigned j = 0; j < ctl[24]; j++){
                unsigned lp = basePos + j;
                int32_t tok = (j == 0) ? curIds[basePos] : (int32_t)ctl[12 + j - 1];
                writeMtpRingSlot(lp & 1023u, tok, lp);
            }
        } else if(!strcmp(k, "mtp_sync_input")){
            unsigned slot0 = (unsigned)(op->offsets[1] / 12288u);
            const unsigned *pp = (const unsigned *)(op->bound[5]->contents + op->offsets[5]);
            for(unsigned r = 0; r < (unsigned)op->gy; r++){
                unsigned sl = (slot0 + r) & 1023u;
                unsigned pos = pp[2 * r + 1];
                if(injectBug == 3 && injectArmed){
                    writeMtpRingSlot(sl, curIds[pos], pos ^ 1024u);
                    injectArmed = 0;
                }
                MtpRowTag rt;
                int ok = readMtpRingSlot(sl, &rt);
                CHECKF(ok != -1, "CHECK FAIL: MTP ring slot %u corrupted/truncated (head/tail mismatch)!", sl);
                CHECKF(ok == 1 && rt.logicalPos == pos,
                        "CHECK FAIL: MTP ring slot %u has pos %u (ok=%d), expected pos %u!",
                        sl, ok == 1 ? rt.logicalPos : 0u, ok, pos);
                CHECKF(rt.tok == curIds[pos],
                        "CHECK FAIL: MTP ring slot %u has stale token %d, expected ids[%u]=%d!",
                        sl, rt.tok, pos, curIds[pos]);
            }
        } else if(!strcmp(k, "mtp_input")){
            unsigned sl = (unsigned)(op->offsets[1] / 12288u);
            const unsigned *pp = (const unsigned *)(op->bound[5]->contents + op->offsets[5]);
            unsigned pos = pp[1];
            if(op->bound[1] && op->bound[1]->isMtpRing){
                if(injectBug == 3 && injectArmed){
                    writeMtpRingSlot(sl, curIds[pos], pos ^ 1024u);
                    injectArmed = 0;
                }
                MtpRowTag rt;
                int ok = readMtpRingSlot(sl, &rt);
                CHECKF(ok != -1, "CHECK FAIL: MTP root ring slot %u corrupted/truncated (head/tail mismatch)!", sl);
                CHECKF(ok == 1 && rt.logicalPos == pos,
                        "CHECK FAIL: MTP root ring slot %u has pos %u (ok=%d), expected pos %u!",
                        sl, ok == 1 ? rt.logicalPos : 0u, ok, pos);
                CHECKF(rt.tok == curIds[pos],
                        "CHECK FAIL: MTP root ring slot %u has stale token %d, expected ids[%u]=%d!",
                        sl, rt.tok, pos, curIds[pos]);
            }
        }
        // 5. Generic compute-kernel state copy support (if checkpoint saves/restores states[i] via Metal compute)
        else if((strstr(k, "check") || strstr(k, "state") || strstr(k, "copy")) && strcmp(k, "tree_state")){
            FakeBuffer *stateB = nil, *otherB = nil;
            NSUInteger stateOff = 0, otherOff = 0;
            int stateArgIdx = -1, otherArgIdx = -1;
            for(int bi = 0; bi < 16; bi++) if(op->bound[bi]){
                if(op->bound[bi]->stateIdx >= 0 && !stateB){ stateB = op->bound[bi]; stateOff = op->offsets[bi]; stateArgIdx = bi; }
                else if(op->bound[bi]->stateIdx < 0 && !op->bound[bi]->mapped && op->bound[bi]->length >= 200000 && !otherB){
                    otherB = op->bound[bi]; otherOff = op->offsets[bi]; otherArgIdx = bi;
                }
            }
            if(stateB && otherB){
                size_t slotBytes = stateB->length / 8;
                // Heuristic: save kernel copies state->other (arg0=src, arg1=dst or name contains save/load)
                int isLoad = strstr(k, "load") || strstr(k, "restore") || (stateArgIdx > otherArgIdx && !strstr(k, "save"));
                if(isLoad){
                    require(otherOff + slotBytes <= otherB->length && stateOff + slotBytes <= stateB->length, "compute load bounds");
                    memcpy(stateB->contents + stateOff, otherB->contents + otherOff, slotBytes);
                } else {
                    require(stateOff + slotBytes <= stateB->length && otherOff + slotBytes <= otherB->length, "compute save bounds");
                    memcpy(otherB->contents + otherOff, stateB->contents + stateOff, slotBytes);
                }
                reqComputeStateCopies++;
            }
        }
    }

    // Record prefill step schedule
    if(sawTargetConv && !isTree && stepStartPos < reqPrompt){
        if(prefillLogN < 512){
            PrefillRec *pr = &prefillLog[prefillLogN++];
            pr->startPos = stepStartPos;
            pr->width = width;
            pr->activeTile = activeHistoryTile;
            snprintf(pr->kind, sizeof pr->kind, "%s", width == 1 ? "single" : (width <= 8 ? "short" : "block"));
        }
        reqPrefillCount++;
        if(reqIndex == cancelReq && cancelStage == 1 && (int)reqPrefillCount == cancelAt){
            cancelled = 1;
            reqCancelled = 1;
        }
    }

    // Produce deterministic state-dependent outputs for linear head (tree_accept already ran in-order above)!
    if(!isTree && isHead){
        static unsigned lastSet[8];
        float *z = logits.b.contents;
        unsigned lastPos = (p[2 * BATCH] > 8 || !p[2 * BATCH + 1]) ? p[2 * (p[2 * BATCH] - 1) + 1] : p[1];
        uint64_t sd = currentStateDigest(lastPos + 1);
        uint64_t kvd = shadowRangeDigest(kvShadow[0], lastPos + 1);
        uint64_t keyd = shadowRangeDigest(keyShadow[0], lastPos + 1);
        CHECKF(sd != 0 && kvd != 0 && keyd != 0, "CHECK FAIL: invalid state/kv/key digest in head commit at pos=%u", lastPos);
        for(unsigned r = 0; r < 8; r++){
            z[r * 262144 + lastSet[r]] = 0;
            unsigned rpos = p[2 * r + 1];
            lastSet[r] = stateDependentToken(rpos + 1, sd, kvd, keyd);
            z[r * 262144 + lastSet[r]] = 200;
        }
        if(p[2 * BATCH] > 8 || !p[2 * BATCH + 1]){
            z[lastSet[0]] = 0;
            lastSet[0] = stateDependentToken(lastPos + 1, sd, kvd, keyd);
            z[lastSet[0]] = 200;
        }
        if(ballots.b) memset(ballots.b.contents, 255, ballots.b.length);
        if(lastPos + 1 >= reqPrompt){
            reqDecodeSteps++;
            if(reqIndex == cancelReq && cancelStage == 2 && (int)reqDecodeSteps == cancelAt){
                cancelled = 1;
                reqCancelled = 1;
            }
        }
    }
}
- (void)waitUntilCompleted {}
- (NSUInteger)status { return MTLCommandBufferStatusCompleted; }
- (NSError *)error { return nil; }
- (double)GPUStartTime { return 0; }
- (double)GPUEndTime { return 1e-6; }
@end

@interface FakeDevice : NSObject @end
@implementation FakeDevice
- (id)add:(NSUInteger)n contents:(void *)p mapped:(int)m {
    FakeBuffer *b = [FakeBuffer new];
    b->length = n; b->contents = p; b->mapped = m;
    b->stateIdx = -1; b->kvLayer = -1; b->keyLayer = -1; b->isMtpRing = 0;
    return b;
}
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    (void)o;
    totalAlloc += n;
    if(simReady) extraAlloc += n;
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    require(p != MAP_FAILED, "mmap");
    return [self add:n contents:p mapped:0];
}
- (id)newBufferWithBytes:(const void *)s length:(NSUInteger)n options:(NSUInteger)o {
    id b = [self newBufferWithLength:n options:o];
    if(s) memcpy(((FakeBuffer *)b)->contents, s, n);
    return b;
}
- (id)newBufferWithBytesNoCopy:(void *)p length:(NSUInteger)n options:(NSUInteger)o deallocator:(id)d {
    (void)o; (void)d;
    return [self add:n contents:p mapped:1];
}
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e { (void)s; (void)o; (void)e; return [self retain]; }
- (id)newFunctionWithName:(NSString *)name { FakeKernel *k = [FakeKernel new]; k->name = [name copy]; return k; }
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(NSUInteger)o reflection:(void *)r error:(NSError **)e {
    (void)o; (void)r; (void)e;
    return [(id)d.computeFunction retain];
}
- (id)newCommandQueue { return [self retain]; }
- (id)commandBuffer { return [[FakeCommand new] autorelease]; }
- (id)commandBufferWithUnretainedReferences { return [self commandBuffer]; }
@end

// Intercept nano_control calls from nano_serve.S to log request start/end cleanly!
void fakeReady(void);
int sim_nano_control(unsigned code, unsigned value){
    if(code == 0xfffffff0u && !simReady){
        fakeReady();
    }
    if((code & 0x80000000u) && code < 0xfffffff0u){
        // Request start: code = 0x80000000 | prompt, value = cached
        reqIndex++;
        reqPrompt = code & 0x7fffffffu;
        reqCached = value;
        reqCancelled = 0;
        reqDecodeSteps = 0;
        reqPrefillCount = 0;
        reqFinalPos = value;
        prefillLogN = 0;
        reqBlitCopies = 0;
        reqComputeStateCopies = 0;
        if(injectBug && reqIndex == 1) injectArmed = 1;
    } else if(code == 0xfffffff2u){
        // Request done! Dump full JSONL telemetry record for differential check.
        if(checkLog){
            unsigned bestPos = reqFinalPos;
            uint64_t sd = bestPos ? currentStateDigest(bestPos) : 0;
            uint64_t kvd = bestPos ? shadowRangeDigest(kvShadow[0], bestPos) : 0;
            uint64_t keyd = bestPos ? shadowRangeDigest(keyShadow[0], bestPos) : 0;
            fprintf(checkLog,
                    "{\"req\":%d,\"prompt\":%u,\"cached\":%u,\"done\":%u,\"cancelled\":%u,"
                    "\"final_pos\":%u,\"state_digest\":\"%016llx\",\"kv0_digest\":\"%016llx\",\"key0_digest\":\"%016llx\","
                    "\"mtp_count\":%u,\"mtp_synced\":%u,\"target_only\":%u,\"long_draft\":%u,"
                    "\"blit_copies\":%llu,\"compute_copies\":%llu,\"prefill\":[",
                    reqIndex, reqPrompt, reqCached, value, reqCancelled, bestPos,
                    (unsigned long long)sd, (unsigned long long)kvd, (unsigned long long)keyd,
                    nano_mtp_host.count, nano_mtp_host.synced ? *nano_mtp_host.synced : 0u,
                    nano_mtp_host.targetOnly, nano_mtp_host.longDraft,
                    (unsigned long long)reqBlitCopies, (unsigned long long)reqComputeStateCopies);
            for(unsigned i = 0; i < prefillLogN; i++){
                fprintf(checkLog, "%s[\"%s\",%u,%u,%u]", i ? "," : "",
                        prefillLog[i].kind, prefillLog[i].startPos, prefillLog[i].width, prefillLog[i].activeTile);
            }
            fprintf(checkLog, "]}\n");
            fflush(checkLog);
        }
    } else if(code == 0xfffffff1u){
        if(checkLog){
            fprintf(checkLog, "{\"refusal\":%u}\n", value);
            fflush(checkLog);
        }
    }
    return nano_control(code, value);
}

id<MTLDevice> fakeDevice(void){ return (id)[FakeDevice new]; }

void fakeReady(void){
    // Tag all recurrent states, KV caches, indexer keys, and MTP buffers!
    for(unsigned i = 0; i < nstates; i++){
        ((FakeBuffer *)states[i])->stateIdx = (int)i;
    }
    numKvLayers = 0; numKeyLayers = 0;
    for(unsigned j = 0; j < block.n; j++){
        Step *s = &block.steps[j];
        FakeKernel *fk = (FakeKernel *)s->pipeline;
        if(!fk) continue;
        if([fk->name isEqualToString:@"cache_kv"]){
            FakeBuffer *kvb = (FakeBuffer *)s->args[2].b;
            if(kvb->kvLayer < 0 && numKvLayers < 8){
                kvb->kvLayer = (int)numKvLayers;
                targetKvBufs[numKvLayers++] = kvb;
            }
        } else if([fk->name isEqualToString:@"index_key"]){
            FakeBuffer *kb = (FakeBuffer *)s->args[3].b;
            if(kb->keyLayer < 0 && numKeyLayers < 8){
                kb->keyLayer = (int)numKeyLayers;
                targetKeyBufs[numKeyLayers++] = kb;
            }
        }
    }
    CHECKF(nstates == 64 && numKvLayers == 8 && numKeyLayers == 8,
            "unexpected model geometry: nstates=%u kv=%u keys=%u", nstates, numKvLayers, numKeyLayers);

    // Tag MTP buffers
    if(mtpInput.b){
        mtpRingBuf = (FakeBuffer *)mtpInput.b;
        mtpRingBuf->isMtpRing = 1;
    }
    if(mtpBody.n > 6){
        mtpKvBuf = (FakeBuffer *)mtpBody.steps[6].args[2].b;
        if(mtpKvBuf) mtpKvBuf->kvLayer = 8;
    }
    if(mtpIndexKeys.b){
        mtpKeyBuf = (FakeBuffer *)mtpIndexKeys.b;
        mtpKeyBuf->keyLayer = 8;
    }

    for(int l = 0; l < 9; l++){
        kvShadow[l] = calloc(CTX, sizeof(SlotShadow));
        keyShadow[l] = calloc(CTX, sizeof(SlotShadow));
    }

    const char *cs = getenv("CANCEL_SPEC");
    if(cs && *cs){
        char st[32] = {};
        if(sscanf(cs, "%d:%31[^:]:%d", &cancelReq, st, &cancelAt) == 3){
            cancelStage = !strcmp(st, "prefill") ? 1 : !strcmp(st, "decode") ? 2 : 0;
        }
    }
    const char *ib = getenv("INJECT_BUG");
    if(ib){
        if(!strcmp(ib, "state_tail")) injectBug = 1;
        else if(!strcmp(ib, "kv_stale")) injectBug = 2;
        else if(!strcmp(ib, "mtp_ring")) injectBug = 3;
        else if(!strcmp(ib, "key_stale")) injectBug = 4;
    }

    baselineAlloc = totalAlloc;
    size_t stateSlotBytes = 0;
    for(unsigned i = 0; i < nstates; i++) stateSlotBytes += states[i].length / 8;
    if(getenv("CHECK_LOG")){
        checkLog = fopen(getenv("CHECK_LOG"), "w");
        require(checkLog != NULL, "open CHECK_LOG");
        fprintf(checkLog, "{\"startup\":true,\"total_alloc\":%zu,\"nstates\":%u,\"state_slot_bytes\":%zu}\n",
                totalAlloc, nstates, stateSlotBytes);
        fflush(checkLog);
    }
    simReady = 1;
}

int main(int argc, char **argv){
    int rc = nano_worker_main(argc, argv);
    if(checkLog){
        fprintf(checkLog, "{\"shutdown\":true,\"total_alloc\":%zu,\"extra_alloc\":%zu}\n", totalAlloc, extraAlloc);
        fclose(checkLog);
    }
    return rc;
}
