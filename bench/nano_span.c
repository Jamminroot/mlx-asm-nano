// Differential test, guard-page bounds audit, negative control and CPU microbench
// for ARM64 ASM historySpan & prompt chunk width selection (bench/nano_span.S).
#define _DARWIN_C_SOURCE
#include <assert.h>
#include <mach/mach_time.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum {
    NANO_BATCH = 512,
    NANO_SPAN_BATCH_TAIL = 1,
    NANO_SPAN_EXACT_HISTORY = 2,
    NANO_SPAN_DENSE8 = 4,
};

typedef struct {
    unsigned span;        // +0  in/out
    int      assistant;   // +4  in/out
    unsigned eos_id;      // +8  in
    unsigned historyTile; // +12 in
    unsigned remain;      // +16 out
    unsigned width;       // +20 out
    unsigned tail;        // +24 out
    unsigned activeTile;  // +28 out
} NanoSpanState;

_Static_assert(sizeof(NanoSpanState) == 32 &&
               offsetof(NanoSpanState, span) == 0 &&
               offsetof(NanoSpanState, assistant) == 4 &&
               offsetof(NanoSpanState, eos_id) == 8 &&
               offsetof(NanoSpanState, historyTile) == 12 &&
               offsetof(NanoSpanState, remain) == 16 &&
               offsetof(NanoSpanState, width) == 20 &&
               offsetof(NanoSpanState, tail) == 24 &&
               offsetof(NanoSpanState, activeTile) == 28,
               "NanoSpanState ABI layout mismatch");

extern unsigned nano_history_span(const int32_t *ids, unsigned start,
                                  unsigned prompt, unsigned eos_id, int *assistant);
extern unsigned nano_prompt_width(unsigned remain, unsigned batch_tail, unsigned *tail_out);
extern unsigned nano_prompt_step(const int32_t *ids, unsigned pos, unsigned prompt,
                                 NanoSpanState *st, unsigned flags);

// Exact C reference copied from src/metal/nano.m:1641-1653 & 2193-2218, 2285.
static unsigned ref_history_span(const int32_t *ids, unsigned start,
                                 unsigned prompt, unsigned eos_id, int *assistant) {
    for (unsigned j = start; j < prompt; j++) {
        unsigned tok = (unsigned)ids[j];
        if (*assistant && (tok == eos_id || tok == 3 || tok == 7 || tok == 17 || tok == 36)) {
            if (j > start) return j;
            *assistant = 0;
        }
        if (tok == 4 || (tok == 8 && (j + 1 == prompt || (unsigned)ids[j + 1] != 7))) {
            if (j + 1 > start) return j + 1;
        }
    }
    return prompt;
}

static unsigned ref_prompt_width(unsigned remain, unsigned batch_tail, unsigned *tail_out) {
    unsigned width = remain >= 32 ? (remain < NANO_BATCH ? remain : NANO_BATCH) : remain > 8 ? 8 : 1;
    unsigned tail = (batch_tail && remain >= 2 && remain <= 8) ? 1u : 0u;
    if (tail) width = remain;
    if (tail_out) *tail_out = tail;
    return width;
}

static unsigned ref_prompt_step(const int32_t *ids, unsigned pos, unsigned prompt,
                                NanoSpanState *st, unsigned flags) {
    int batchTail = (flags & NANO_SPAN_BATCH_TAIL) != 0;
    int exactHistory = (flags & NANO_SPAN_EXACT_HISTORY) != 0;
    int dense8 = (flags & NANO_SPAN_DENSE8) != 0;
    unsigned remain = pos < prompt ? prompt - pos : 0;
    if (exactHistory && remain) {
        while (st->span <= pos) {
            st->assistant = st->span && (ids[st->span - 1] == 4 || ids[st->span - 1] == 8);
            st->span = ref_history_span(ids, st->span, prompt, st->eos_id, &st->assistant);
        }
        remain = st->span - pos;
        if (st->assistant) {
            unsigned cap = st->historyTile;
            if (cap >= 32 && remain > cap && remain < cap + 32 && remain >= 64)
                cap = (remain - 32) & ~7u;
            unsigned lim = remain >= 32 ? cap : 8u;
            if (lim < remain) remain = lim;
        }
    }
    if (dense8 && remain > 8) remain = 8;
    unsigned tail = 0;
    unsigned width = ref_prompt_width(remain, (unsigned)batchTail, &tail);
    st->remain = remain;
    st->width = width;
    st->tail = tail;
    st->activeTile = (exactHistory && st->assistant && remain) ? st->historyTile : 0u;
    return width;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t next_u32(void) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 32);
}

// Guarded region: [PROT_NONE page] [RW pages...] [PROT_NONE page]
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
    uint8_t *p = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(p != MAP_FAILED);
    assert(mprotect(p, page, PROT_NONE) == 0);
    assert(mprotect(p + page + rw, page, PROT_NONE) == 0);
    return (GuardBuf){p, page, rw, total};
}

static void guard_free(GuardBuf g) {
    assert(munmap(g.base, g.total_bytes) == 0);
}

static int32_t *guard_at_end(GuardBuf g, size_t n_elems) {
    size_t bytes = n_elems * sizeof(int32_t);
    assert(bytes <= g.rw_bytes);
    return (int32_t *)(g.base + g.page + g.rw_bytes - bytes);
}

static int32_t *guard_at_start(GuardBuf g, size_t align_elems) {
    return (int32_t *)(g.base + g.page) + align_elems;
}

static uint64_t g_checks = 0;

static void check_history_span_case(const int32_t *ids, unsigned start,
                                    unsigned prompt, unsigned eos_id, int init_asst) {
    int a_ref = init_asst, a_asm = init_asst;
    unsigned r_ref = ref_history_span(ids, start, prompt, eos_id, &a_ref);
    unsigned r_asm = nano_history_span(ids, start, prompt, eos_id, &a_asm);
    if (r_ref != r_asm || a_ref != a_asm) {
        fprintf(stderr, "MISMATCH nano_history_span: start=%u prompt=%u eos=%u init_asst=%d "
                        "ref=(%u,%d) asm=(%u,%d)\n",
                start, prompt, eos_id, init_asst, r_ref, a_ref, r_asm, a_asm);
        exit(1);
    }
    g_checks++;
}

static void check_trajectory(const int32_t *ids, unsigned prompt, unsigned eos_id,
                             unsigned historyTile, unsigned flags, unsigned init_pos) {
    NanoSpanState sr = {0, 0, eos_id, historyTile, 0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu};
    NanoSpanState sa = sr;
    unsigned pos = init_pos;
    unsigned steps = 0;
    while (pos < prompt) {
        unsigned wr = ref_prompt_step(ids, pos, prompt, &sr, flags);
        unsigned wa = nano_prompt_step(ids, pos, prompt, &sa, flags);
        if (wr != wa || memcmp(&sr, &sa, sizeof(sr)) != 0) {
            fprintf(stderr, "MISMATCH nano_prompt_step: pos=%u prompt=%u eos=%u tile=%u flags=%u\n"
                            "  ref: ret=%u span=%u asst=%d rem=%u w=%u tail=%u act=%u\n"
                            "  asm: ret=%u span=%u asst=%d rem=%u w=%u tail=%u act=%u\n",
                    pos, prompt, eos_id, historyTile, flags,
                    wr, sr.span, sr.assistant, sr.remain, sr.width, sr.tail, sr.activeTile,
                    wa, sa.span, sa.assistant, sa.remain, sa.width, sa.tail, sa.activeTile);
            exit(1);
        }
        assert(wr >= 1 && wr <= NANO_BATCH);
        pos += wr;
        steps++;
        assert(steps <= prompt + 4);
        g_checks++;
    }
    // Also verify post-prompt decode calls (pos == prompt, prompt+1, prompt+5)
    for (unsigned extra = 0; extra < 3; extra++) {
        unsigned p2 = prompt + extra * 3;
        unsigned wr = ref_prompt_step(ids, p2, prompt, &sr, flags);
        unsigned wa = nano_prompt_step(ids, p2, prompt, &sa, flags);
        if (wr != wa || memcmp(&sr, &sa, sizeof(sr)) != 0) {
            fprintf(stderr, "MISMATCH post-prompt step pos=%u prompt=%u\n", p2, prompt);
            exit(1);
        }
        g_checks++;
    }
}

static int32_t random_token(unsigned eos_id, unsigned density) {
    uint32_t r = next_u32() % 100;
    if (r < density) {
        static const int32_t specials[] = {
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 18, 35, 36, 37, 38, -1, -7
        };
        uint32_t k = next_u32() % (sizeof(specials) / sizeof(specials[0]) + 2);
        if (k < sizeof(specials) / sizeof(specials[0])) return specials[k];
        return (int32_t)eos_id;
    }
    return (int32_t)(1000 + (next_u32() % 260000));
}

static void test_prompt_width(void) {
    for (unsigned rem = 0; rem <= 1024; rem++) {
        for (unsigned bt = 0; bt <= 1; bt++) {
            unsigned tr = 99, ta = 99;
            unsigned wr = ref_prompt_width(rem, bt, &tr);
            unsigned wa = nano_prompt_width(rem, bt, &ta);
            assert(wr == wa && tr == ta);
            unsigned wa_null = nano_prompt_width(rem, bt, NULL);
            assert(wa_null == wr);
            g_checks += 2;
        }
    }
    // High boundary values near uint32 max
    const unsigned highs[] = {511, 512, 513, 65535, 65536, 0x7fffffffu, 0xffffffffu};
    for (size_t i = 0; i < sizeof(highs) / sizeof(highs[0]); i++) {
        for (unsigned bt = 0; bt <= 1; bt++) {
            unsigned tr = 99, ta = 99;
            assert(ref_prompt_width(highs[i], bt, &tr) == nano_prompt_width(highs[i], bt, &ta));
            assert(tr == ta);
            g_checks++;
        }
    }
}

static void test_history_span_exhaustive(void) {
    GuardBuf g = guard_alloc(65536 * sizeof(int32_t));
    const unsigned eos_list[] = {2, 0, 4, 8, 36, 37, 151645};

    // 1. Guarded at end: prompt 0..40, every start 0..prompt, both assistant modes, all eos_id
    for (unsigned prompt = 0; prompt <= 40; prompt++) {
        int32_t *buf = guard_at_end(g, prompt);
        for (unsigned trial = 0; trial < 6; trial++) {
            unsigned eos = eos_list[(prompt + trial) % (sizeof(eos_list) / sizeof(eos_list[0]))];
            for (unsigned i = 0; i < prompt; i++) {
                if (trial == 0) buf[i] = 1000 + (int32_t)i;
                else if (trial == 1) buf[i] = (i % 2 == 0) ? 8 : 7;
                else if (trial == 2) buf[i] = (i == prompt - 1) ? 8 : 1000;
                else buf[i] = random_token(eos, trial * 15);
            }
            for (unsigned start = 0; start <= prompt; start++) {
                check_history_span_case(buf, start, prompt, eos, 0);
                check_history_span_case(buf, start, prompt, eos, 1);
            }
        }
    }

    // 2. Guarded at start across 4 alignments (0..3 elements from start of RW page)
    for (unsigned align = 0; align < 4; align++) {
        int32_t *buf = guard_at_start(g, align);
        for (unsigned prompt = 1; prompt <= 33; prompt++) {
            for (unsigned i = 0; i < prompt; i++) buf[i] = random_token(2, 35);
            for (unsigned start = 0; start <= prompt; start++) {
                check_history_span_case(buf, start, prompt, 2, 0);
                check_history_span_case(buf, start, prompt, 2, 1);
            }
        }
    }

    // 3. Single delimiter placement at EVERY position in a 129-token buffer (end-guarded)
    const int32_t probe_toks[] = {2, 3, 4, 7, 8, 17, 36, 37, 0, -1};
    int32_t *b129 = guard_at_end(g, 129);
    for (size_t k = 0; k < sizeof(probe_toks) / sizeof(probe_toks[0]); k++) {
        for (unsigned pos = 0; pos < 129; pos++) {
            for (unsigned i = 0; i < 129; i++) b129[i] = 5000;
            b129[pos] = probe_toks[k];
            if (probe_toks[k] == 8 && pos + 1 < 129) {
                // Check both [8, 7] (does NOT split) and [8, 5000] (splits at pos+1)
                check_history_span_case(b129, 0, 129, 2, 0);
                check_history_span_case(b129, 0, 129, 2, 1);
                b129[pos + 1] = 7;
                check_history_span_case(b129, 0, 129, 2, 0);
                check_history_span_case(b129, 0, 129, 2, 1);
            } else {
                check_history_span_case(b129, 0, 129, 2, 0);
                check_history_span_case(b129, 0, 129, 2, 1);
                if (pos > 0) {
                    check_history_span_case(b129, pos, 129, 2, 1);
                    check_history_span_case(b129, pos - 1, 129, 2, 1);
                }
            }
        }
    }

    // 4. Large lengths up to 65536 (end-guarded)
    const unsigned bigs[] = {511, 512, 513, 2047, 2048, 2049, 8192, 65536};
    for (size_t b = 0; b < sizeof(bigs) / sizeof(bigs[0]); b++) {
        unsigned n = bigs[b];
        int32_t *buf = guard_at_end(g, n);
        for (unsigned i = 0; i < n; i++) buf[i] = 2000 + (int32_t)(i & 1023);
        // Place a few realistic turns
        buf[n / 3] = 4;
        buf[n / 2] = 8;
        if (n / 2 + 1 < n) buf[n / 2 + 1] = 7;
        buf[(2 * n) / 3] = 2;
        buf[n - 1] = 8;
        check_history_span_case(buf, 0, n, 2, 0);
        check_history_span_case(buf, n / 3 + 1, n, 2, 1);
        check_history_span_case(buf, n - 5, n, 2, 1);
    }

    guard_free(g);
}

static void test_prompt_step_trajectories(void) {
    GuardBuf g = guard_alloc(16384 * sizeof(int32_t));
    const unsigned tiles[] = {0, 8, 16, 32, 40, 48, 64, 80, 96, 128, 256, 512};

    // 1. Sweep EVERY assistant span length 1..165 across all tiles and flags (end-guarded)
    for (unsigned asst_len = 1; asst_len <= 165; asst_len++) {
        // Structure: [BOS=1, 3, user(10), 4, assistant(asst_len), 2, 3, user(7), 4]
        unsigned prompt = 1 + 1 + 10 + 1 + asst_len + 1 + 1 + 7 + 1;
        int32_t *buf = guard_at_end(g, prompt);
        unsigned p = 0;
        buf[p++] = 1;
        buf[p++] = 3;
        for (unsigned i = 0; i < 10; i++) buf[p++] = 3000 + (int32_t)i;
        buf[p++] = 4;
        for (unsigned i = 0; i < asst_len; i++) buf[p++] = 4000 + (int32_t)i;
        buf[p++] = 2;
        buf[p++] = 3;
        for (unsigned i = 0; i < 7; i++) buf[p++] = 5000 + (int32_t)i;
        buf[p++] = 4;
        assert(p == prompt);

        for (size_t ti = 0; ti < sizeof(tiles) / sizeof(tiles[0]); ti++) {
            for (unsigned flags = 0; flags < 8; flags++) {
                check_trajectory(buf, prompt, 2, tiles[ti], flags, 0);
            }
        }
        // Cached prefix starting mid-assistant span and right on boundaries
        unsigned mids[] = {1, 12, 13, 13 + asst_len / 2, 13 + asst_len, prompt - 1};
        for (size_t m = 0; m < sizeof(mids) / sizeof(mids[0]); m++) {
            if (mids[m] < prompt)
                check_trajectory(buf, prompt, 2, 48, NANO_SPAN_BATCH_TAIL | NANO_SPAN_EXACT_HISTORY, mids[m]);
        }
    }

    // 2. Multi-turn random realistic + adversarial trajectories (including consecutive 4/8/7/3/17/36/eos)
    const unsigned lens[] = {1, 2, 7, 8, 9, 31, 32, 33, 63, 64, 79, 80, 128, 511, 512, 513, 1025, 2500};
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        unsigned n = lens[li];
        int32_t *buf = (li & 1) ? guard_at_end(g, n) : guard_at_start(g, li % 4);
        for (unsigned trial = 0; trial < 4; trial++) {
            for (unsigned i = 0; i < n; i++) buf[i] = random_token(2, trial == 0 ? 5 : trial == 1 ? 25 : 60);
            for (unsigned flags = 0; flags < 8; flags++) {
                unsigned tile = tiles[(li + trial + flags) % (sizeof(tiles) / sizeof(tiles[0]))];
                unsigned init_pos = (trial == 3 && n > 3) ? (next_u32() % (n - 1)) : 0;
                check_trajectory(buf, n, 2, tile, flags, init_pos);
            }
        }
    }

    guard_free(g);
}

static void test_negative_control(void) {
    int32_t ids[16] = {1, 3, 1000, 1001, 4, 2000, 2001, 2002, 2, 3, 3000, 4, 8, 7, 4000, 8};
    int a1 = 1, a2 = 1;
    unsigned r1 = nano_history_span(ids, 5, 16, 2, &a1);
    unsigned r2 = ref_history_span(ids, 5, 16, 2, &a2);
    assert(r1 == 8 && r1 == r2 && a1 == 1 && a2 == 1);
    // Flip token at index 8 (eos -> ordinary): span MUST change
    ids[8] = 9999;
    unsigned r3 = nano_history_span(ids, 5, 16, 2, &a1);
    assert(r3 == 9 && r3 != r1);
    // Test [8, 7] non-splitting vs [8, 9999] splitting
    int a0 = 0;
    assert(nano_history_span(ids, 12, 16, 2, &a0) == 16);
    ids[13] = 9999;
    assert(nano_history_span(ids, 12, 16, 2, &a0) == 13);
}

static double ns_per_tick(void) {
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    return (double)tb.numer / (double)tb.denom;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void benchmark(void) {
    double scale = ns_per_tick();
    const unsigned lens[] = {32, 256, 1024, 4096, 16384, 65536};
    int32_t *buf = malloc(65536 * sizeof(int32_t));
    assert(buf != NULL);
    for (unsigned i = 0; i < 65536; i++) buf[i] = 2000 + (int32_t)(i & 4095);

    printf("history_span median ns (31 runs, delimiter at end):\n");
    printf("%7s %10s %10s %10s %10s\n", "n", "C(asst=0)", "ASM(0)", "C(asst=1)", "ASM(1)");
    volatile unsigned sink = 0;
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        unsigned n = lens[li];
        unsigned reps = n <= 256 ? 4096 : n <= 4096 ? 512 : 64;
        buf[n - 1] = 4;
        double med[4];
        for (int mode = 0; mode < 4; mode++) {
            int asst_init = mode >= 2;
            int use_asm = mode & 1;
            double samples[31];
            for (int r = -3; r < 31; r++) {
                uint64_t t0 = mach_absolute_time();
                unsigned acc = 0;
                for (unsigned k = 0; k < reps; k++) {
                    int a = asst_init;
                    acc += use_asm ? nano_history_span(buf, 0, n, 2, &a)
                                   : ref_history_span(buf, 0, n, 2, &a);
                }
                uint64_t t1 = mach_absolute_time();
                sink += acc;
                if (r >= 0) samples[r] = (double)(t1 - t0) * scale / (double)reps;
            }
            qsort(samples, 31, sizeof(double), cmp_double);
            med[mode] = samples[15];
        }
        buf[n - 1] = 2000;
        printf("%7u %10.1f %10.1f %10.1f %10.1f\n", n, med[0], med[1], med[2], med[3]);
    }
    (void)sink;
    free(buf);
}

int main(void) {
    test_prompt_width();
    test_history_span_exhaustive();
    test_prompt_step_trajectories();
    test_negative_control();
    printf("differential: %llu checks passed, 0 mismatches (guard pages clean)\n",
           (unsigned long long)g_checks);
    printf("negative control: ok\n");
    benchmark();
    return 0;
}
