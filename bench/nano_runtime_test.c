// CPU-only differential, ABI, guard-page, and failure test for nano_drop,
// nano_draft, and nano_target in src/aarch64/nano_runtime.S.
// Mocks nano_chain, nano_dfselect, objc_release, and fail callback; zero Metal/GPU.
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
#define DRAFT_VOCAB 65536

typedef struct {
    unsigned char raw[224];
} Step;

typedef struct {
    Step steps[2048];
    unsigned n;
} Graph;

typedef struct {
    void *prepared, *lead;
    Graph *draft, *verify, *single, *block;
    void *(*encode)(Graph *, unsigned, unsigned, unsigned, unsigned, unsigned);
    unsigned until, split;
} NanoChain;

typedef struct {
    unsigned char raw[144];
} NanoPrompt;

typedef struct {
    NanoChain chain;
    void *queue;
    unsigned *params;
    int32_t *ids;
    void *books[4];
    unsigned tile, dense, expert, concurrent;
    void (*fail)(void);
    Graph *graphs[8];
    NanoPrompt plans[8];
} NanoRuntime;

_Static_assert(sizeof(Step) == 224 && offsetof(Graph, n) == 2048 * 224 &&
               sizeof(NanoChain) == 64 && offsetof(NanoChain, until) == 56 &&
               offsetof(NanoChain, split) == 60 &&
               offsetof(NanoRuntime, queue) == 64 &&
               offsetof(NanoRuntime, params) == 72 &&
               offsetof(NanoRuntime, ids) == 80 &&
               offsetof(NanoRuntime, books) == 88 &&
               offsetof(NanoRuntime, tile) == 120 &&
               offsetof(NanoRuntime, dense) == 124 &&
               offsetof(NanoRuntime, expert) == 128 &&
               offsetof(NanoRuntime, concurrent) == 132 &&
               offsetof(NanoRuntime, fail) == 136 &&
               offsetof(NanoRuntime, graphs) == 144 &&
               offsetof(NanoRuntime, plans) == 208 &&
               sizeof(NanoPrompt) == 144 &&
               sizeof(NanoRuntime) == 1360,
               "NanoRuntime ABI layout mismatch");

extern NanoRuntime nano_runtime;
extern void nano_drop(void);
extern void nano_draft(unsigned pos, unsigned *path);
extern void nano_target(unsigned index, unsigned end, unsigned skipHead,
                        unsigned tile, unsigned drafting);

// Unused stubs only to satisfy link references from nano_slice in the same .S object.
int nano_range(void *enc, const void *r) { (void)enc; (void)r; assert(0 && "unexpected nano_range"); return 0; }
int nano_prompt(void *enc, const void *p) { (void)enc; (void)p; assert(0 && "unexpected nano_prompt"); return 0; }

typedef enum {
    EV_RELEASE = 1,
    EV_CHAIN = 2,
    EV_DFSELECT = 3,
    EV_FAIL = 4,
} EventKind;

typedef struct {
    EventKind kind;
    uintptr_t p0, p1, p2, p3, p4;
    unsigned u0, u1, u2, u3, u4, u5;
} Event;

typedef struct {
    Event ev[64];
    unsigned n;
} EventLog;

static EventLog g_log;
static int g_chain_calls;
static int g_chain_fail_mask; // bit k == 1 -> k-th nano_chain call returns 0
static uint64_t g_checks = 0;

static void log_reset(int fail_mask) {
    memset(&g_log, 0, sizeof(g_log));
    g_chain_calls = 0;
    g_chain_fail_mask = fail_mask;
}

static void log_push(Event e) {
    assert(g_log.n < 64);
    g_log.ev[g_log.n++] = e;
}

// Mock objc_release (overrides libobjc's _objc_release inside this test binary)
void objc_release(void *obj) {
    Event e = {
        .kind = EV_RELEASE,
        .p0 = (uintptr_t)obj,
        // Snapshot prepared & lead DURING release to prove both were cleared beforehand!
        .p1 = (uintptr_t)nano_runtime.chain.prepared,
        .p2 = (uintptr_t)nano_runtime.chain.lead,
    };
    log_push(e);
}

// Mock nano_chain
int nano_chain(NanoChain *c, Graph *g, unsigned steps, unsigned end, unsigned width) {
    int idx = g_chain_calls++;
    Event e = {
        .kind = EV_CHAIN,
        .p0 = (uintptr_t)c,
        .p1 = (uintptr_t)g,
        .u0 = steps,
        .u1 = end,
        .u2 = width,
        .u3 = nano_runtime.tile, // live tile observed during submission!
        .u4 = nano_runtime.params ? nano_runtime.params[0] : 0u,
        .u5 = nano_runtime.params ? nano_runtime.params[1] : 0u,
    };
    log_push(e);
    return (g_chain_fail_mask & (1 << idx)) ? 0 : 1;
}

// Mock nano_dfselect
void nano_dfselect(const uint16_t *logits, const uint16_t *hidden,
                   const uint16_t *pred, const uint16_t *succ,
                   unsigned *path, unsigned rows, unsigned vocab) {
    Event e = {
        .kind = EV_DFSELECT,
        .p0 = (uintptr_t)logits,
        .p1 = (uintptr_t)hidden,
        .p2 = (uintptr_t)pred,
        .p3 = (uintptr_t)succ,
        .p4 = (uintptr_t)path,
        .u0 = rows,
        .u1 = vocab,
    };
    log_push(e);
}

static void mock_fail(void) {
    Event e = {
        .kind = EV_FAIL,
        .u0 = nano_runtime.tile, // must already be cleared to 0 on nano_target failure!
    };
    log_push(e);
}

// Independent C references matching nano.m:dropPrepared/submitDraft/submitTarget
static void ref_drop(void) {
    void *prepared = nano_runtime.chain.prepared;
    void *lead = nano_runtime.chain.lead;
    nano_runtime.chain.prepared = NULL;
    nano_runtime.chain.lead = NULL;
    if (lead) objc_release(lead);
    if (prepared) objc_release(prepared);
}

static void ref_draft(unsigned pos, unsigned *path) {
    nano_runtime.params[0] = (unsigned)nano_runtime.ids[pos];
    nano_runtime.params[1] = pos;
    nano_runtime.params[2 * BATCH] = 16u;
    if (!nano_chain(&nano_runtime.chain, nano_runtime.chain.draft,
                    nano_runtime.chain.draft->n, pos, 16u)) {
        nano_runtime.fail();
        return;
    }
    nano_dfselect(nano_runtime.books[0], nano_runtime.books[1],
                  nano_runtime.books[2], nano_runtime.books[3],
                  path, VERIFY, DRAFT_VOCAB);
}

static void ref_target(unsigned index, unsigned end, unsigned skipHead,
                       unsigned tile, unsigned drafting) {
    nano_runtime.tile = tile;
    Graph *g = nano_runtime.graphs[index];
    unsigned width = nano_runtime.params[2 * BATCH];
    int ok = nano_chain(&nano_runtime.chain, g, g->n - 2u * skipHead, end, width);
    nano_runtime.tile = 0;
    if (!ok) {
        nano_runtime.fail();
        return;
    }
    if (drafting) {
        Graph *ctx = nano_runtime.graphs[6];
        if (!nano_chain(&nano_runtime.chain, ctx, ctx->n, end, width)) {
            nano_runtime.fail();
        }
    }
}

static int compare_logs(const EventLog *a, const EventLog *b, const char *ctx, int fatal) {
    if (a->n != b->n) {
        if (fatal) {
            fprintf(stderr, "LOG COUNT MISMATCH (%s): ref=%u asm=%u\n", ctx, a->n, b->n);
            exit(1);
        }
        return 0;
    }
    for (unsigned i = 0; i < a->n; i++) {
        if (memcmp(&a->ev[i], &b->ev[i], sizeof(Event)) != 0) {
            if (fatal) {
                const Event *ea = &a->ev[i], *eb = &b->ev[i];
                fprintf(stderr,
                        "EVENT MISMATCH (%s) #%u: ref(k=%d p=%lx,%lx u=%u,%u,%u,%u) vs asm(k=%d p=%lx,%lx u=%u,%u,%u,%u)\n",
                        ctx, i, ea->kind, (unsigned long)ea->p0, (unsigned long)ea->p1,
                        ea->u0, ea->u1, ea->u2, ea->u3,
                        eb->kind, (unsigned long)eb->p0, (unsigned long)eb->p1,
                        eb->u0, eb->u1, eb->u2, eb->u3);
                exit(1);
            }
            return 0;
        }
    }
    return 1;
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

// Allocate 8 distinct Graph structs (only .n at offset 2048*224 is read by runtime!)
static Graph *g_graphs[8];
static char g_sentinels[16];

static void setup_runtime(unsigned *params, int32_t *ids) {
    memset(&nano_runtime, 0, sizeof(nano_runtime));
    nano_runtime.chain.draft  = g_graphs[5];
    nano_runtime.chain.verify = g_graphs[3];
    nano_runtime.chain.single = g_graphs[0];
    nano_runtime.chain.block  = g_graphs[2];
    nano_runtime.chain.until  = 1234u;
    nano_runtime.chain.split  = 77u;
    nano_runtime.queue        = &g_sentinels[0];
    nano_runtime.params       = params;
    nano_runtime.ids          = ids;
    nano_runtime.books[0]     = &g_sentinels[1];
    nano_runtime.books[1]     = &g_sentinels[2];
    nano_runtime.books[2]     = &g_sentinels[3];
    nano_runtime.books[3]     = &g_sentinels[4];
    nano_runtime.tile         = 0u;
    nano_runtime.dense        = 40u;
    nano_runtime.expert       = 48u;
    nano_runtime.concurrent   = 1u;
    nano_runtime.fail         = mock_fail;
    for (unsigned i = 0; i < 8; i++) nano_runtime.graphs[i] = g_graphs[i];
}

static void test_nano_drop(unsigned *params, int32_t *ids) {
    void *P = &g_sentinels[8];
    void *L = &g_sentinels[9];
    struct { void *prep, *lead; unsigned exp_releases; } cases[4] = {
        {NULL, NULL, 0},
        {P,    NULL, 1},
        {NULL, L,    1},
        {P,    L,    2},
    };
    for (int i = 0; i < 4; i++) {
        setup_runtime(params, ids);
        nano_runtime.chain.prepared = cases[i].prep;
        nano_runtime.chain.lead = cases[i].lead;
        NanoRuntime before = nano_runtime;

        log_reset(0);
        ref_drop();
        EventLog lref = g_log;
        NanoRuntime after_ref = nano_runtime;

        nano_runtime = before;
        log_reset(0);
        nano_drop();
        EventLog lasm = g_log;
        NanoRuntime after_asm = nano_runtime;

        assert(lasm.n == cases[i].exp_releases);
        assert(after_asm.chain.prepared == NULL && after_asm.chain.lead == NULL);
        // Verify all other fields of nano_runtime were NOT clobbered.
        assert(memcmp(&after_ref, &after_asm, sizeof(NanoRuntime)) == 0);
        compare_logs(&lref, &lasm, "nano_drop", 1);
        // Verify release order (lead first, then prepared) and cleared pointers during release!
        if (cases[i].lead && cases[i].prep) {
            assert(lasm.ev[0].p0 == (uintptr_t)L && lasm.ev[1].p0 == (uintptr_t)P);
            assert(lasm.ev[0].p1 == 0 && lasm.ev[0].p2 == 0);
        }
        g_checks++;
    }
}

static void test_nano_draft(GuardBuf gp, GuardBuf gi) {
    const unsigned positions[] = {0, 1, 7, 42, 2047, 2048, 65534};
    unsigned path_buf[8] = {0};

    for (size_t pi = 0; pi < sizeof(positions) / sizeof(positions[0]); pi++) {
        unsigned pos = positions[pi];
        // Place params flush against PROT_NONE right after params[1024], and ids flush right after ids[pos]!
        unsigned *params_ref = (unsigned *)guard_at_end(gp, (2 * BATCH + 1) * sizeof(unsigned));
        int32_t *ids_buf = (int32_t *)guard_at_end(gi, (pos + 1) * sizeof(int32_t));
        ids_buf[pos] = (pi == 0) ? 0 : (pi == 1) ? 262143 : (int32_t)(10000 + pos);

        for (int fail = 0; fail <= 1; fail++) {
            memset(params_ref, 0xAA, (2 * BATCH + 1) * sizeof(unsigned));
            setup_runtime(params_ref, ids_buf);
            log_reset(fail ? 1 : 0);
            ref_draft(pos, path_buf);
            EventLog lref = g_log;
            unsigned p0_r = params_ref[0], p1_r = params_ref[1], pw_r = params_ref[2 * BATCH];

            memset(params_ref, 0xAA, (2 * BATCH + 1) * sizeof(unsigned));
            setup_runtime(params_ref, ids_buf);
            log_reset(fail ? 1 : 0);
            nano_draft(pos, path_buf);
            EventLog lasm = g_log;

            assert(params_ref[0] == p0_r && params_ref[1] == p1_r && params_ref[2 * BATCH] == pw_r);
            assert(params_ref[0] == (unsigned)ids_buf[pos] && params_ref[1] == pos && params_ref[2 * BATCH] == 16u);
            compare_logs(&lref, &lasm, fail ? "nano_draft_fail" : "nano_draft_ok", 1);
            if (fail) {
                assert(lasm.n == 2 && lasm.ev[0].kind == EV_CHAIN && lasm.ev[1].kind == EV_FAIL);
            } else {
                assert(lasm.n == 2 && lasm.ev[0].kind == EV_CHAIN && lasm.ev[1].kind == EV_DFSELECT);
                assert(lasm.ev[1].u0 == VERIFY && lasm.ev[1].u1 == DRAFT_VOCAB);
            }
            g_checks++;
        }
    }
}

static void test_nano_target(GuardBuf gp, int32_t *ids) {
    unsigned *params = (unsigned *)guard_at_end(gp, (2 * BATCH + 1) * sizeof(unsigned));
    const unsigned widths[] = {1, 2, 4, 8, 32, 48, 512};
    const unsigned tiles[]  = {0, 8, 48, 64, 96, 128};
    const unsigned ends[]   = {1, 2048, 2049, 65536};

    for (unsigned idx = 0; idx < 8; idx++) {
        for (unsigned skip = 0; skip <= 1; skip++) {
            for (unsigned drafting = 0; drafting <= 2; drafting++) { // also test non-1 truthy drafting=2!
                unsigned w = widths[(idx + skip + drafting) % (sizeof(widths) / sizeof(widths[0]))];
                unsigned tile = tiles[(idx * 3 + skip + drafting) % (sizeof(tiles) / sizeof(tiles[0]))];
                unsigned end = ends[(idx + drafting) % (sizeof(ends) / sizeof(ends[0]))];

                // Test fail masks: 0 (all ok), 1 (1st chain fails), 2 (2nd/context chain fails)
                for (int fmask = 0; fmask <= (drafting ? 2 : 1); fmask++) {
                    params[0] = 777u;
                    params[1] = 888u;
                    params[2 * BATCH] = w;
                    setup_runtime(params, ids);
                    log_reset(fmask);
                    ref_target(idx, end, skip, tile, drafting);
                    EventLog lref = g_log;
                    assert(nano_runtime.tile == 0);

                    setup_runtime(params, ids);
                    log_reset(fmask);
                    nano_target(idx, end, skip, tile, drafting);
                    EventLog lasm = g_log;
                    assert(nano_runtime.tile == 0);

                    compare_logs(&lref, &lasm, "nano_target", 1);
                    // Explicit invariants:
                    assert(lasm.ev[0].kind == EV_CHAIN && lasm.ev[0].p1 == (uintptr_t)g_graphs[idx]);
                    assert(lasm.ev[0].u0 == g_graphs[idx]->n - 2u * skip);
                    assert(lasm.ev[0].u2 == w && lasm.ev[0].u3 == tile);
                    if (fmask == 1) {
                        assert(lasm.n == 2 && lasm.ev[1].kind == EV_FAIL && lasm.ev[1].u0 == 0);
                    } else if (drafting && fmask == 0) {
                        assert(lasm.n == 2 && lasm.ev[1].kind == EV_CHAIN);
                        assert(lasm.ev[1].p1 == (uintptr_t)g_graphs[6]); // contextGraph!
                        assert(lasm.ev[1].u0 == g_graphs[6]->n && lasm.ev[1].u1 == end && lasm.ev[1].u2 == w);
                        assert(lasm.ev[1].u3 == 0); // tile MUST be 0 during context submission!
                    } else if (drafting && fmask == 2) {
                        assert(lasm.n == 3 && lasm.ev[1].kind == EV_CHAIN && lasm.ev[2].kind == EV_FAIL);
                    } else {
                        assert(lasm.n == 1);
                    }
                    g_checks++;
                }
            }
        }
    }
}

// Verify AAPCS64 callee-saved registers (x19..x28, d8..d15, sp) + dirty upper 32 bits
// across nano_drop, nano_draft (ok & fail), nano_target (ok, drafting, fail#1, fail#2).
static void test_abi_preservation(unsigned *params, int32_t *ids) {
    unsigned path_buf[8] = {0};

    // 1. nano_drop (with both prepared and lead set)
    {
        setup_runtime(params, ids);
        nano_runtime.chain.prepared = &g_sentinels[8];
        nano_runtime.chain.lead = &g_sentinels[9];
        log_reset(0);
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
            "mov x19, #0x111\n mov x20, #0x222\n mov x21, #0x333\n mov x22, #0x444\n"
            "mov x23, #0x555\n mov x24, #0x666\n mov x25, #0x777\n mov x26, #0x888\n"
            "mov x27, #0x999\n mov x28, sp\n"
            "fmov d8, x19\n fmov d9, x20\n fmov d10, x21\n fmov d11, x22\n"
            "fmov d12, x23\n fmov d13, x24\n fmov d14, x25\n fmov d15, x26\n"
            "bl _nano_drop\n"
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
            : "=r"(r_ok)
            :
            : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8",
              "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x30",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory");
        assert(r_ok == 1 && g_log.n == 2);
        g_checks++;
    }

    // 2. nano_draft (ok & fail) with dirty upper 32 bits in x0 (pos)
    for (int fail = 0; fail <= 1; fail++) {
        setup_runtime(params, ids);
        ids[5] = 4321;
        log_reset(fail);
        register uint64_t r0 __asm__("x0") = 0xdeadbeef00000005ULL;
        register uint64_t r1 __asm__("x1") = (uint64_t)(uintptr_t)path_buf;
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
            "bl _nano_draft\n"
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
            : "+r"(r0), "+r"(r1), "=r"(r_ok)
            :
            : "x2", "x3", "x4", "x5", "x6", "x7", "x8",
              "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x30",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory");
        assert(r_ok == 1 && g_log.n == 2 && params[0] == 4321u && params[1] == 5u);
        g_checks++;
    }

    // 3. nano_target (ok, fail#1, fail#2) with dirty upper 32 bits in x0..x4!
    for (int fmask = 0; fmask <= 2; fmask++) {
        setup_runtime(params, ids);
        params[2 * BATCH] = 4u;
        log_reset(fmask);
        register uint64_t r0 __asm__("x0") = 0xdeadbeef00000002ULL; // index = 2 (block)
        register uint64_t r1 __asm__("x1") = 0xcafebabe00000801ULL; // end = 2049
        register uint64_t r2 __asm__("x2") = 0xfeedface00000001ULL; // skipHead = 1
        register uint64_t r3 __asm__("x3") = 0x1234567800000030ULL; // tile = 48
        register uint64_t r4 __asm__("x4") = 0xabcdef0100000001ULL; // drafting = 1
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
            "bl _nano_target\n"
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
            : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4), "=r"(r_ok)
            :
            : "x5", "x6", "x7", "x8",
              "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x30",
              "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory");
        assert(r_ok == 1 && nano_runtime.tile == 0);
        assert(g_log.ev[0].u3 == 48u && g_log.ev[0].u1 == 2049u);
        g_checks++;
    }
}

static void test_negative_control(void) {
    EventLog a = {.n = 2};
    a.ev[0] = (Event){.kind = EV_CHAIN, .p1 = 0x1000, .u0 = 40, .u3 = 48};
    a.ev[1] = (Event){.kind = EV_DFSELECT, .u0 = 4, .u1 = 65536};
    EventLog b = a;
    assert(compare_logs(&a, &b, "neg_eq", 0) == 1);
    b.ev[0].u3 = 0; // tile mismatch
    assert(compare_logs(&a, &b, "neg_tile", 0) == 0);
    b = a; b.ev[0].p1 = 0x2000; // graph mismatch
    assert(compare_logs(&a, &b, "neg_graph", 0) == 0);
    b = a; b.ev[0].u0 = 38; // steps mismatch
    assert(compare_logs(&a, &b, "neg_steps", 0) == 0);
    b = a; b.ev[1].u1 = 49152; // vocab mismatch
    assert(compare_logs(&a, &b, "neg_vocab", 0) == 0);
    b = a; b.n = 1; // count mismatch
    assert(compare_logs(&a, &b, "neg_count", 0) == 0);
}

int main(void) {
    // Allocate 8 graphs with distinct step counts (all >= 2 for skipHead=1)
    const unsigned g_ns[8] = {120, 96, 144, 128, 110, 42, 30, 110};
    for (unsigned i = 0; i < 8; i++) {
        g_graphs[i] = (Graph *)calloc(1, sizeof(Graph));
        assert(g_graphs[i] != NULL);
        g_graphs[i]->n = g_ns[i];
    }

    GuardBuf gp = guard_alloc((2 * BATCH + 4) * sizeof(unsigned));
    GuardBuf gi = guard_alloc(65536 * sizeof(int32_t));
    unsigned *params = (unsigned *)guard_at_end(gp, (2 * BATCH + 1) * sizeof(unsigned));
    int32_t *ids = (int32_t *)guard_at_end(gi, 65536 * sizeof(int32_t));

    test_nano_drop(params, ids);
    test_nano_draft(gp, gi);
    test_nano_target(gp, ids);
    test_abi_preservation(params, ids);
    test_negative_control();

    printf("nano_runtime differential (drop/draft/target): %llu checks passed, 0 mismatches "
           "(guard pages + ABI + dirty upper-32 clean)\n",
           (unsigned long long)g_checks);
    printf("negative control: ok (5/5 perturbations caught)\n");

    guard_free(gi);
    guard_free(gp);
    for (unsigned i = 0; i < 8; i++) free(g_graphs[i]);
    return 0;
}
