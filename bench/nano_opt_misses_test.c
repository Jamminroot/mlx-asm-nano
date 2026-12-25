// CPU-only differential, OS-level mincore page-fault, guard-page, ABI, and
// real-GGUF 264-matrix verification for bench/nano_opt_misses.S.
#include <assert.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../src/gguf.h"

extern unsigned nano_pack_misses(const void *w, unsigned tiles);
extern unsigned nano_opt_misses(const void *w, unsigned tiles);
extern unsigned nano_opt_misses_run(const void *w, unsigned tiles, unsigned mode);

static double now_us(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1000.0;
}

static inline unsigned tile_miss_c(const uint16_t *p) {
    uint8_t lo = 255, hi = 0;
    for (unsigned j = 0; j < 128; j++) {
        uint8_t e = (uint8_t)((p[j] >> 7) & 255u);
        if (e < lo) lo = e;
        if (e > hi) hi = e;
    }
    return (unsigned)(hi - lo) > 15u;
}

static unsigned add_page_unique(uint64_t *pages, unsigned n, uint64_t pg) {
    for (unsigned i = 0; i < n; i++) {
        if (pages[i] == pg) return n;
    }
    pages[n] = pg;
    return n + 1;
}

// Independent C reference computing both exact return value and exact distinct
// 16 KiB pages touched.
static unsigned ref_orig(const void *w, unsigned tiles, unsigned *pages_out) {
    if (!tiles) {
        if (pages_out) *pages_out = 0;
        return 0;
    }
    const uint8_t *base = (const uint8_t *)w;
    uint64_t pages[2048];
    unsigned np = 0;
    unsigned misses = 0;
    for (unsigned i = 0; i < 1024; i++) {
        uint32_t w3 = ((i * 633u) & 1023u) | (i << 10);
        uint64_t tile = ((uint64_t)w3 * (uint64_t)tiles) >> 20;
        const uint8_t *p = base + (tile << 8);
        uintptr_t a0 = (uintptr_t)p;
        uintptr_t a1 = a0 + 255;
        np = add_page_unique(pages, np, a0 >> 14);
        np = add_page_unique(pages, np, a1 >> 14);
        misses += tile_miss_c((const uint16_t *)p);
    }
    if (pages_out) *pages_out = np;
    return misses;
}

static unsigned ref_opt(const void *w, unsigned tiles, unsigned mode, unsigned *pages_out) {
    if (!tiles) {
        if (pages_out) *pages_out = 0;
        return 0;
    }
    if (mode == 0) return ref_orig(w, tiles, pages_out);

    uintptr_t addr = (uintptr_t)w;
    uint64_t first_p = (addr + 16383u) >> 14;
    uint64_t end_p = (addr + ((uint64_t)tiles << 8)) >> 14;
    if (end_p <= first_p || (end_p - first_p) < 90) {
        return ref_orig(w, tiles, pages_out);
    }

    uint64_t n_full_p = end_p - first_p;
    uint64_t step = n_full_p / 30u;
    uint64_t rem = addr & 255u;
    unsigned third = 0;
    unsigned slot = 5;
    unsigned misses = 0;
    uint64_t pages[64];
    unsigned np = 0;

    for (unsigned i = 0; i < 30; i++) {
        uint64_t idx = (uint64_t)third * 10u + (uint64_t)slot;
        uint64_t lo = idx * step;
        unsigned cur = (unsigned)(lo % 3u);
        int delta = (int)third - (int)cur;
        if (delta < 0) delta += 3;
        uint64_t pi = lo + (uint64_t)delta;
        uintptr_t t_addr = ((uintptr_t)(first_p + pi) << 14) | (uintptr_t)rem;

        // Verify invariants: exact tile alignment, in-bounds, single 16 KiB page
        assert(((t_addr - addr) & 255u) == 0);
        assert(t_addr >= addr && t_addr + 8192 <= addr + ((uint64_t)tiles << 8));
        assert((t_addr >> 14) == ((t_addr + 8191) >> 14));

        np = add_page_unique(pages, np, t_addr >> 14);
        const uint16_t *p = (const uint16_t *)t_addr;
        for (unsigned t = 0; t < 32; t++) {
            misses += tile_miss_c(p + (t << 7));
        }

        third++;
        if (third == 3) {
            third = 0;
            slot += 3;
            if (slot >= 10) slot -= 10;
        }

        unsigned k = i + 1;
        if (k == 1 && mode == 2 && (misses <= 1 || misses >= 15)) {
            if (pages_out) *pages_out = np;
            return misses << 5;
        }
        if (k == 3 && (misses <= 13 || misses >= 35)) {
            if (pages_out) *pages_out = np;
            return (misses << 5) / 3u;
        }
        if (k == 6 && (misses <= 32 || misses >= 64)) {
            if (pages_out) *pages_out = np;
            return (misses << 4) / 3u;
        }
        if (k == 12 && (misses <= 74 || misses >= 118)) {
            if (pages_out) *pages_out = np;
            return (misses << 3) / 3u;
        }
        if (k == 24 && (misses <= 162 || misses >= 222)) {
            if (pages_out) *pages_out = np;
            return (misses << 2) / 3u;
        }
    }
    if (pages_out) *pages_out = np;
    return (misses << 4) / 15u;
}

// Callee-saved register + poisoned-upper-32-bit ABI checker via standalone asm trampoline
extern unsigned call_checked_abi(void *fn, const void *w, uint64_t x1_arg, uint64_t x2_arg, int *ok_out);
__asm__(
    ".text\n"
    ".p2align 4\n"
    "_call_checked_abi:\n"
    "sub sp, sp, #176\n"
    "stp x29, x30, [sp, #0]\n"
    "stp x19, x20, [sp, #16]\n"
    "stp x21, x22, [sp, #32]\n"
    "stp x23, x24, [sp, #48]\n"
    "stp x25, x26, [sp, #64]\n"
    "stp x27, x28, [sp, #80]\n"
    "stp d8,  d9,  [sp, #96]\n"
    "stp d10, d11, [sp, #112]\n"
    "stp d12, d13, [sp, #128]\n"
    "stp d14, d15, [sp, #144]\n"
    "str x4, [sp, #160]\n"
    // Arrange call arguments
    "mov x16, x0\n"
    "mov x0,  x1\n"
    "mov x1,  x2\n"
    "mov x2,  x3\n"
    // Fill callee-saved registers with distinct sentinels
    "movz x19, #0x1119\n" "movk x19, #0x1919, lsl #48\n"
    "movz x20, #0x2220\n" "movk x20, #0x2020, lsl #48\n"
    "movz x21, #0x3321\n" "movk x21, #0x2121, lsl #48\n"
    "movz x22, #0x4422\n" "movk x22, #0x2222, lsl #48\n"
    "movz x23, #0x5523\n" "movk x23, #0x2323, lsl #48\n"
    "movz x24, #0x6624\n" "movk x24, #0x2424, lsl #48\n"
    "movz x25, #0x7725\n" "movk x25, #0x2525, lsl #48\n"
    "movz x26, #0x8826\n" "movk x26, #0x2626, lsl #48\n"
    "movz x27, #0x9927\n" "movk x27, #0x2727, lsl #48\n"
    "movz x28, #0xaa28\n" "movk x28, #0x2828, lsl #48\n"
    "fmov d8,  x19\n" "fmov d9,  x20\n"
    "fmov d10, x21\n" "fmov d11, x22\n"
    "fmov d12, x23\n" "fmov d13, x24\n"
    "fmov d14, x25\n" "fmov d15, x26\n"
    "blr x16\n"
    // Verify every sentinel
    "mov x9, #0\n"
    "movz x10, #0x1119\n" "movk x10, #0x1919, lsl #48\n" "eor x11, x19, x10\n" "orr x9, x9, x11\n" "fmov x11, d8\n"  "eor x11, x11, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0x2220\n" "movk x10, #0x2020, lsl #48\n" "eor x11, x20, x10\n" "orr x9, x9, x11\n" "fmov x11, d9\n"  "eor x11, x11, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0x3321\n" "movk x10, #0x2121, lsl #48\n" "eor x11, x21, x10\n" "orr x9, x9, x11\n" "fmov x11, d10\n" "eor x11, x11, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0x4422\n" "movk x10, #0x2222, lsl #48\n" "eor x11, x22, x10\n" "orr x9, x9, x11\n" "fmov x11, d11\n" "eor x11, x11, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0x5523\n" "movk x10, #0x2323, lsl #48\n" "eor x11, x23, x10\n" "orr x9, x9, x11\n" "fmov x11, d12\n" "eor x11, x11, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0x6624\n" "movk x10, #0x2424, lsl #48\n" "eor x11, x24, x10\n" "orr x9, x9, x11\n" "fmov x11, d13\n" "eor x11, x11, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0x7725\n" "movk x10, #0x2525, lsl #48\n" "eor x11, x25, x10\n" "orr x9, x9, x11\n" "fmov x11, d14\n" "eor x11, x11, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0x8826\n" "movk x10, #0x2626, lsl #48\n" "eor x11, x26, x10\n" "orr x9, x9, x11\n" "fmov x11, d15\n" "eor x11, x11, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0x9927\n" "movk x10, #0x2727, lsl #48\n" "eor x11, x27, x10\n" "orr x9, x9, x11\n"
    "movz x10, #0xaa28\n" "movk x10, #0x2828, lsl #48\n" "eor x11, x28, x10\n" "orr x9, x9, x11\n"
    "cmp x9, #0\n"
    "cset w12, eq\n"
    "ldr x4, [sp, #160]\n"
    "str w12, [x4]\n"
    "ldp d14, d15, [sp, #144]\n"
    "ldp d12, d13, [sp, #128]\n"
    "ldp d10, d11, [sp, #112]\n"
    "ldp d8,  d9,  [sp, #96]\n"
    "ldp x27, x28, [sp, #80]\n"
    "ldp x25, x26, [sp, #64]\n"
    "ldp x23, x24, [sp, #48]\n"
    "ldp x21, x22, [sp, #32]\n"
    "ldp x19, x20, [sp, #16]\n"
    "ldp x29, x30, [sp, #0]\n"
    "add sp, sp, #176\n"
    "ret\n"
);

static unsigned call_checked(const void *w, unsigned tiles, unsigned mode, int use_two_arg) {
    uint64_t x1_arg = 0xdeadbeef00000000ULL | (uint64_t)tiles;
    uint64_t x2_arg = 0xcafebabe00000000ULL | (uint64_t)mode;
    void *fn = use_two_arg ? (void *)nano_opt_misses : (void *)nano_opt_misses_run;
    int ok = 0;
    unsigned res = call_checked_abi(fn, w, x1_arg, x2_arg, &ok);
    if (!ok) {
        fprintf(stderr, "FAIL: callee-saved register clobbered\n");
        exit(1);
    }
    return res;
}

static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static void fill_tile(uint16_t *dst, int is_miss) {
    uint8_t base = (uint8_t)(112 + (xorshift32() & 15u));
    for (unsigned j = 0; j < 128; j++) {
        uint32_t r = xorshift32();
        uint8_t e = (uint8_t)(base + (r & 15u));
        dst[j] = (uint16_t)((r & 0x807fu) | ((uint16_t)e << 7));
    }
    if (is_miss) {
        unsigned pos = xorshift32() & 127u;
        uint8_t e = (uint8_t)(base + 16u);
        dst[pos] = (uint16_t)((xorshift32() & 0x807fu) | ((uint16_t)e << 7));
    }
}

static void test_checkpack_and_bounds(void) {
    // 1. Exact checkPack() regression from src/metal/nano_checks.inc
    uint16_t *cp = (uint16_t *)calloc(1024 * 128, sizeof(uint16_t));
    assert(cp != NULL);
    for (unsigned i = 0; i < 1024; i++) {
        unsigned e = (i % 4 == 0) ? 16u : 15u;
        cp[128 * i + (i % 128)] = (uint16_t)((e << 7) | 0x807fu);
    }
    assert(nano_pack_misses(cp, 1024) == 256);
    assert(call_checked(cp, 1024, 1, 1) == 256);
    assert(call_checked(cp, 1024, 0, 0) == 256);
    assert(call_checked(cp, 1024, 1, 0) == 256);
    assert(call_checked(cp, 1024, 2, 0) == 256);
    free(cp);

    // 2. tiles == 0 must NOT dereference w (use PROT_NONE page)
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    assert(pg == 16384);
    void *dead = mmap(NULL, pg, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(dead != MAP_FAILED);
    assert(call_checked(dead, 0, 1, 1) == 0);
    assert(call_checked(dead, 0, 0, 0) == 0);
    assert(call_checked(dead, 0, 1, 0) == 0);
    assert(call_checked(dead, 0, 2, 0) == 0);
    munmap(dead, pg);

    // 3. Guard-page tests across small, threshold (n_full_p=89/90), and large
    //    matrices with unaligned offsets, flush against leading and trailing PROT_NONE.
    const unsigned tile_counts[] = {1, 2, 31, 32, 63, 64, 128, 1024, 5759, 5760, 5761, 5824, 5825, 6400, 18432};
    const unsigned offsets[] = {0, 2, 32, 64, 96, 128, 160, 192, 224, 254};

    for (size_t ti = 0; ti < sizeof(tile_counts) / sizeof(tile_counts[0]); ti++) {
        unsigned tiles = tile_counts[ti];
        size_t bytes = (size_t)tiles * 256u;
        for (size_t oi = 0; oi < sizeof(offsets) / sizeof(offsets[0]); oi++) {
            unsigned off = offsets[oi];
            for (int flush_end = 0; flush_end < 2; flush_end++) {
                size_t data_pages = (bytes + off + pg - 1) / pg;
                size_t total = (data_pages + 2) * pg;
                uint8_t *mem = (uint8_t *)mmap(NULL, total, PROT_READ | PROT_WRITE,
                                               MAP_PRIVATE | MAP_ANON, -1, 0);
                assert(mem != MAP_FAILED);
                assert(mprotect(mem, pg, PROT_NONE) == 0);
                assert(mprotect(mem + (data_pages + 1) * pg, pg, PROT_NONE) == 0);

                uint8_t *buf;
                if (!flush_end) {
                    buf = mem + pg + off;
                } else {
                    // Place end of matrix flush with trailing guard page (preserving mod-256 alignment as close as possible)
                    size_t end_off = data_pages * pg - bytes;
                    // Adjust down slightly to test exact alignment mod 256 if room allows
                    if (end_off >= 256) {
                        size_t rem_cur = end_off & 255u;
                        size_t back = (rem_cur + 256u - off) & 255u;
                        if (end_off >= back) end_off -= back;
                    }
                    buf = mem + pg + end_off;
                }

                // Fill pattern with varying miss density (~0%, ~25%, ~50%)
                unsigned pattern = (unsigned)((ti + oi) % 3);
                for (unsigned t = 0; t < tiles; t++) {
                    int miss = (pattern == 0) ? (t % 37 == 0)
                             : (pattern == 1) ? (t % 4 == 0)
                                              : (t % 2 == 0);
                    fill_tile((uint16_t *)(buf + (size_t)t * 256u), miss);
                }

                for (unsigned m = 0; m <= 2; m++) {
                    unsigned ref_pg = 0;
                    unsigned expect = ref_opt(buf, tiles, m, &ref_pg);
                    unsigned got = call_checked(buf, tiles, m, 0);
                    if (got != expect) {
                        fprintf(stderr, "FAIL bounds tiles=%u off=%u flush=%d mode=%u: got=%u expect=%u\n",
                                tiles, off, flush_end, m, got, expect);
                        exit(1);
                    }
                    if (m == 1) {
                        unsigned got2 = call_checked(buf, tiles, 1, 1);
                        assert(got2 == expect);
                    }
                }
                munmap(mem, total);
            }
        }
    }
    printf("checkPack + bounds + guard pages + ABI (300 cases x 3 modes): OK\n");
}

static unsigned count_mincore(void *base, size_t len) {
    size_t pg = 16384;
    size_t np = (len + pg - 1) / pg;
    char *vec = (char *)malloc(np);
    assert(vec != NULL);
    int rc = mincore(base, len, vec);
    assert(rc == 0);
    unsigned cnt = 0;
    for (size_t i = 0; i < np; i++) {
        if (vec[i] & MINCORE_INCORE) cnt++;
    }
    free(vec);
    return cnt;
}

static void test_os_mincore_faults(void) {
    // Verify real Darwin VM page residency via mincore() on fresh untouched MAP_ANON
    // regions matching real Nano matrix dimensions and non-page-aligned offsets.
    // All-zero MAP_ANON tiles have min_e=max_e=0 -> 0 misses -> clean early exit.
    const struct {
        const char *label;
        unsigned k, n, off;
    } shapes[] = {
        {"ffn_latent_down 3072x768",  3072,   768,  96},
        {"attn_output    1536x3072",  1536,  3072, 160},
        {"attn_q         3072x3072",  3072,  3072, 224},
        {"ffn_down_shexp 4096x3072",  4096,  3072,  64},
        {"attn_k         3072x9216",  3072,  9216, 128},
        {"ffn_down      12288x3072", 12288,  3072, 224},
    };
    printf("Darwin kernel mincore() untouched MAP_ANON OS page-fault check:\n");
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
        unsigned tiles = (shapes[i].k * shapes[i].n) / 128u;
        size_t bytes = (size_t)tiles * 256u;
        size_t map_len = ((bytes + shapes[i].off + 16383u) & ~16383ULL);
        unsigned mc_counts[3] = {0, 0, 0};
        unsigned model_counts[3] = {0, 0, 0};

        for (unsigned m = 0; m <= 2; m++) {
            uint8_t *base = (uint8_t *)mmap(NULL, map_len, PROT_READ,
                                            MAP_PRIVATE | MAP_ANON, -1, 0);
            assert(base != MAP_FAILED);
            assert(count_mincore(base, map_len) == 0);

            const void *w = base + shapes[i].off;
            unsigned got = (m == 0) ? nano_pack_misses(w, tiles)
                                    : nano_opt_misses_run(w, tiles, m);
            assert(got == 0);
            mc_counts[m] = count_mincore(base, map_len);

            // Compare against independent C page count model
            unsigned mod_pg = 0;
            unsigned ref_v = ref_opt(w, tiles, m, &mod_pg);
            assert(ref_v == 0);
            model_counts[m] = mod_pg;

            // Kernel mincore() on MAP_ANON must match exact pages touched (no hidden extra faults!)
            if (mc_counts[m] != model_counts[m]) {
                fprintf(stderr, "FAIL mincore mismatch %s mode=%u: kernel=%u model=%u\n",
                        shapes[i].label, m, mc_counts[m], model_counts[m]);
                exit(1);
            }
            munmap(base, map_len);
        }
        assert(mc_counts[1] == 3);
        assert(mc_counts[2] == 1);
        printf("  %-26s  orig=%4u pg -> mode1=%2u pg (%.0fx)  mode2=%2u pg (%.0fx)\n",
               shapes[i].label, mc_counts[0],
               mc_counts[1], (double)mc_counts[0] / (double)mc_counts[1],
               mc_counts[2], (double)mc_counts[0] / (double)mc_counts[2]);
    }
}

static void test_adversarial_and_negative_control(void) {
    // 1. k=12288 (96 tiles/row) with 24/96 (25.00%) dead cols concentrated in ONE third
    //    across all 3 thirds and 32 alignment shifts -> mode 1 MUST return >= 256 (0/96 errors).
    unsigned tiles12k = 294912;
    size_t bytes12k = (size_t)tiles12k * 256u + 32768u;
    uint8_t *buf = (uint8_t *)mmap(NULL, bytes12k, PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(buf != MAP_FAILED);

    for (unsigned third = 0; third < 3; third++) {
        // Fill 1 template row of 96 tiles, then replicate 3072 times
        uint16_t row_tpl[96 * 128];
        for (unsigned c = 0; c < 96; c++) {
            int is_miss = (c >= third * 32 && c < third * 32 + 24);
            fill_tile(row_tpl + c * 128, is_miss);
        }
        for (unsigned r = 0; r < 3072; r++) {
            memcpy(buf + 16384 + (size_t)r * sizeof(row_tpl), row_tpl, sizeof(row_tpl));
        }
        for (unsigned sh = 0; sh < 32; sh++) {
            const uint8_t *w = buf + 16384 + (size_t)sh * 256 + 32;
            unsigned sub_tiles = tiles12k - 64;
            unsigned got = nano_opt_misses(w, sub_tiles);
            unsigned ref_pg = 0;
            unsigned expect = ref_opt(w, sub_tiles, 1, &ref_pg);
            assert(got == expect);
            if (got < 256) {
                fprintf(stderr, "FAIL adversarial k=12288 24/96 third=%u sh=%u got=%u\n",
                        third, sh, got);
                exit(1);
            }
        }
    }

    // 2. Third-split row heterogeneity: 1/3 of rows 100% miss, 2/3 of rows 0% miss (true=33.3%)
    unsigned tiles4k = 98304;
    uint16_t t_hit[128], t_miss[128];
    fill_tile(t_hit, 0);
    fill_tile(t_miss, 1);
    for (unsigned pos = 0; pos < 3; pos++) {
        uint8_t *w = buf + 16384 + 96;
        for (unsigned t = 0; t < tiles4k; t++) {
            int is_miss = (t / (tiles4k / 3)) == pos;
            memcpy(w + (size_t)t * 256, is_miss ? t_miss : t_hit, 256);
        }
        unsigned got = nano_opt_misses(w, tiles4k);
        assert(got >= 256);
    }

    // 3. Negative control: on an all-zero matrix, corrupt ONE tile on the first
    //    sampled page -> mode 1 and mode 2 MUST observe that exact +1 tile miss.
    uint8_t *w = buf + 16384 + 96;
    memset(w, 0, (size_t)tiles4k * 256u);
    assert(nano_opt_misses(w, tiles4k) == 0);
    assert(nano_opt_misses_run(w, tiles4k, 2) == 0);

    uintptr_t addr = (uintptr_t)w;
    uint64_t first_p = (addr + 16383u) >> 14;
    uint64_t end_p = (addr + ((uint64_t)tiles4k << 8)) >> 14;
    uint64_t step = (end_p - first_p) / 30u;
    uint64_t lo = 5u * step;
    unsigned cur = (unsigned)(lo % 3u);
    uint64_t pi = lo + ((3u - cur) % 3u);
    uint16_t *sampled_tile = (uint16_t *)(((first_p + pi) << 14) | (addr & 255u));
    // Set single outlier weight (exp=16 vs 0 -> span 16 > 15 -> 1 miss)
    sampled_tile[7] = (uint16_t)(16u << 7);
    assert(nano_opt_misses(w, tiles4k) == (1u << 5) / 3u);        // (1*32)/3 = 10
    assert(nano_opt_misses_run(w, tiles4k, 2) == (1u << 5));      // 1*32 = 32
    // Verify sign-bit-only difference does NOT trigger miss (exp 0 vs exp 0 with sign bit 1)
    sampled_tile[7] = 0x807fu;
    assert(nano_opt_misses(w, tiles4k) == 0);
    assert(nano_opt_misses_run(w, tiles4k, 2) == 0);

    munmap(buf, bytes12k);
    printf("Adversarial (k=12288 25%% 1-third x 96, third-split, negative control): OK\n");
}

static int is_mv_name(const char *kind) {
    static const char *const names[] = {
        "attn_q", "attn_k", "attn_v", "attn_output",
        "ffn_up", "ffn_down", "ffn_up_shexp", "ffn_down_shexp",
        "ffn_latent_down", "ffn_latent_up",
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (strcmp(kind, names[i]) == 0) return 1;
    }
    return 0;
}

typedef struct {
    const void *ptr;
    unsigned tiles;
    int layer;
    char name[96];
    unsigned ref_orig;
    unsigned orig_pages;
    unsigned m1_val, m1_pages;
    unsigned m2_val, m2_pages;
} MatEntry;

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void test_real_gguf(const char *shard1, const char *shard2) {
    gguf_file_t f[2];
    if (gguf_open(&f[0], shard1) != 0 || gguf_open(&f[1], shard2) != 0) {
        fprintf(stderr, "FAIL: cannot open GGUF shards\n");
        exit(1);
    }

    MatEntry mats[512];
    unsigned nmats = 0;
    for (int s = 0; s < 2; s++) {
        for (uint64_t ti = 0; ti < f[s].n_tensors; ti++) {
            const gguf_tensor_t *t = &f[s].tensors[ti];
            if (t->ggml_type != GGUF_TYPE_BF16 || t->ndims < 2) continue;
            if (strncmp(t->name, "blk.", 4) != 0) continue;
            const char *dot1 = strchr(t->name + 4, '.');
            if (!dot1) continue;
            const char *w_suf = strstr(dot1 + 1, ".weight");
            if (!w_suf || w_suf[7] != '\0') continue;
            char kind[64];
            size_t klen = (size_t)(w_suf - (dot1 + 1));
            if (klen >= sizeof(kind)) continue;
            memcpy(kind, dot1 + 1, klen);
            kind[klen] = '\0';
            if (!is_mv_name(kind)) continue;
            uint64_t k = t->dims[0], n = t->dims[1];
            if (n < 768) continue;
            assert(nmats < 512);
            MatEntry *e = &mats[nmats++];
            e->ptr = gguf_tensor_data(&f[s], t);
            e->tiles = (unsigned)((k * n) / 128u);
            e->layer = atoi(t->name + 4);
            snprintf(e->name, sizeof(e->name), "%s", t->name);
        }
    }

    if (nmats != 264) {
        fprintf(stderr, "FAIL: expected 264 dense mv(n>=768) BF16 matrices, found %u\n", nmats);
        exit(1);
    }

    uint64_t tot_orig_pg = 0, tot_m1_pg = 0, tot_m2_pg = 0;
    unsigned n_skip_orig = 0, n_skip_m1 = 0, n_skip_m2 = 0;
    unsigned dec_err_m1 = 0, dec_err_m2 = 0;
    unsigned max_pack_m1 = 0, min_skip_m1 = 9999;
    unsigned max_pack_m2 = 0, min_skip_m2 = 9999;
    unsigned m1_pg_hist[32] = {0}, m2_pg_hist[32] = {0};

    for (unsigned i = 0; i < nmats; i++) {
        MatEntry *e = &mats[i];
        unsigned orig_asm = nano_pack_misses(e->ptr, e->tiles);
        unsigned orig_c = ref_orig(e->ptr, e->tiles, &e->orig_pages);
        unsigned m0_asm = nano_opt_misses_run(e->ptr, e->tiles, 0);
        assert(orig_asm == orig_c);
        assert(m0_asm == orig_c);
        e->ref_orig = orig_asm;

        unsigned m1_asm = nano_opt_misses(e->ptr, e->tiles);
        unsigned m1_asm_r = nano_opt_misses_run(e->ptr, e->tiles, 1);
        unsigned m1_c = ref_opt(e->ptr, e->tiles, 1, &e->m1_pages);
        assert(m1_asm == m1_c && m1_asm_r == m1_c);
        e->m1_val = m1_asm;

        unsigned m2_asm = nano_opt_misses_run(e->ptr, e->tiles, 2);
        unsigned m2_c = ref_opt(e->ptr, e->tiles, 2, &e->m2_pages);
        assert(m2_asm == m2_c);
        e->m2_val = m2_asm;

        int skip0 = (e->ref_orig >= 256);
        int skip1 = (e->m1_val >= 256);
        int skip2 = (e->m2_val >= 256);
        n_skip_orig += (unsigned)skip0;
        n_skip_m1 += (unsigned)skip1;
        n_skip_m2 += (unsigned)skip2;
        if (skip1 != skip0) {
            dec_err_m1++;
            fprintf(stderr, "MISMATCH mode1 %s: orig=%u m1=%u\n", e->name, e->ref_orig, e->m1_val);
        }
        if (skip2 != skip0) {
            dec_err_m2++;
            fprintf(stderr, "MISMATCH mode2 %s: orig=%u m2=%u\n", e->name, e->ref_orig, e->m2_val);
        }

        if (skip0) {
            if (e->m1_val < min_skip_m1) min_skip_m1 = e->m1_val;
            if (e->m2_val < min_skip_m2) min_skip_m2 = e->m2_val;
        } else {
            if (e->m1_val > max_pack_m1) max_pack_m1 = e->m1_val;
            if (e->m2_val > max_pack_m2) max_pack_m2 = e->m2_val;
        }

        tot_orig_pg += e->orig_pages;
        tot_m1_pg += e->m1_pages;
        tot_m2_pg += e->m2_pages;
        if (e->m1_pages < 32) m1_pg_hist[e->m1_pages]++;
        if (e->m2_pages < 32) m2_pg_hist[e->m2_pages]++;
    }

    assert(dec_err_m1 == 0 && dec_err_m2 == 0);
    assert(n_skip_orig == 20 && n_skip_m1 == 20 && n_skip_m2 == 20);

    printf("Real GGUF 264-matrix check: ASM == C oracle 100%% (modes 0/1/2), decisions %u/%u LBF12 + %u/%u ESC12, 0 diffs\n",
           nmats - n_skip_m1, nmats - n_skip_orig, n_skip_m1, n_skip_orig);
    printf("  16 KiB pages touched across 264 matrices:\n");
    printf("    orig  (nano_pack_misses): %7llu pages (%.2f MiB)  1.0x\n",
           (unsigned long long)tot_orig_pg, (double)tot_orig_pg * 16384.0 / (1024.0 * 1024.0));
    printf("    mode1 (balanced 3..30pg): %7llu pages (%.2f MiB)  %.1fx fewer  [pack<=%u, skip>=%u, gap=%u]\n",
           (unsigned long long)tot_m1_pg, (double)tot_m1_pg * 16384.0 / (1024.0 * 1024.0),
           (double)tot_orig_pg / (double)tot_m1_pg, max_pack_m1, min_skip_m1, min_skip_m1 - max_pack_m1);
    printf("    mode2 (min1     1..30pg): %7llu pages (%.2f MiB)  %.1fx fewer  [pack<=%u, skip>=%u, gap=%u]\n",
           (unsigned long long)tot_m2_pg, (double)tot_m2_pg * 16384.0 / (1024.0 * 1024.0),
           (double)tot_orig_pg / (double)tot_m2_pg, max_pack_m2, min_skip_m2, min_skip_m2 - max_pack_m2);

    printf("  mode1 page-count histogram:");
    for (unsigned p = 0; p < 32; p++) if (m1_pg_hist[p]) printf(" %upg:%u", p, m1_pg_hist[p]);
    printf("\n  mode2 page-count histogram:");
    for (unsigned p = 0; p < 32; p++) if (m2_pg_hist[p]) printf(" %upg:%u", p, m2_pg_hist[p]);
    printf("\n");

    // Warm resident CPU microbenchmark (15 passes, randomized arm order)
    enum { ITERS = 15 };
    double times[3][ITERS];
    volatile unsigned sink = 0;
    for (int it = 0; it < ITERS; it++) {
        int order[3] = {0, 1, 2};
        // Rotate order per iteration
        for (int a = 0; a < 3; a++) {
            int arm = order[(a + it) % 3];
            double t0 = now_us();
            unsigned acc = 0;
            for (unsigned i = 0; i < nmats; i++) {
                if (arm == 0) acc += nano_pack_misses(mats[i].ptr, mats[i].tiles);
                else if (arm == 1) acc += nano_opt_misses(mats[i].ptr, mats[i].tiles);
                else acc += nano_opt_misses_run(mats[i].ptr, mats[i].tiles, 2);
            }
            double dt = now_us() - t0;
            times[arm][it] = dt;
            sink ^= acc;
        }
    }
    (void)sink;
    for (int arm = 0; arm < 3; arm++) qsort(times[arm], ITERS, sizeof(double), cmp_double);
    double med0 = times[0][ITERS / 2], med1 = times[1][ITERS / 2], med2 = times[2][ITERS / 2];
    printf("  Warm resident CPU time across all 264 matrices (median of %d):\n", ITERS);
    printf("    orig : %8.2f us (1.00x)\n", med0);
    printf("    mode1: %8.2f us (%.2fx faster)\n", med1, med0 / med1);
    printf("    mode2: %8.2f us (%.2fx faster)\n", med2, med0 / med2);

    gguf_close(&f[0]);
    gguf_close(&f[1]);
}

int main(int argc, char **argv) {
    test_checkpack_and_bounds();
    test_os_mincore_faults();
    test_adversarial_and_negative_control();
    if (argc == 3) {
        test_real_gguf(argv[1], argv[2]);
    } else if (argc == 2 && strcmp(argv[1], "--no-gguf") == 0) {
        printf("GGUF check skipped (--no-gguf)\n");
    } else {
        fprintf(stderr, "usage: %s [--no-gguf | shard1.gguf shard2.gguf]\n", argv[0]);
        return 2;
    }
    return 0;
}
