// Differential test, guard-page bounds audit, ABI register-preservation check,
// negative control, and CPU microbench for bench/nano_tensor_name.S.
#define _DARWIN_C_SOURCE
#include <assert.h>
#include <limits.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

extern size_t nano_tensor_name(const char *name, int layer, char *dst, size_t capacity);

// Exact reference copied from src/metal/nano.m:181-182.
static size_t ref_tensor_name(const char *name, int layer, char *dst, size_t capacity) {
    int n;
    if (layer < 0)
        n = snprintf(dst, capacity, "%s.weight", name);
    else
        n = snprintf(dst, capacity, "blk.%d.%s%s", layer, name, strstr(name, ".bias") ? "" : ".weight");
    assert(n >= 0);
    return (size_t)n;
}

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

static char *guard_end_ptr(GuardBuf g, size_t bytes) {
    assert(bytes <= g.rw_bytes);
    return (char *)(g.base + g.page + g.rw_bytes - bytes);
}

static char *guard_start_ptr(GuardBuf g) {
    return (char *)(g.base + g.page);
}

static char *guard_none_ptr(GuardBuf g) {
    return (char *)g.base; // PROT_NONE page
}

static uint64_t g_checks = 0;

static void check_case(const char *name, int layer, size_t cap, GuardBuf gd) {
    char ref_buf[512];
    assert(cap <= sizeof(ref_buf));
    memset(ref_buf, 0xA5, sizeof(ref_buf));

    size_t r_ref = ref_tensor_name(name, layer, cap ? ref_buf : NULL, cap);

    // 1. Test at end of RW page (flush against trailing PROT_NONE page)
    char *dst_end = cap ? guard_end_ptr(gd, cap) : guard_none_ptr(gd);
    if (cap) memset(dst_end, 0xA5, cap);
    size_t r_asm = nano_tensor_name(name, layer, dst_end, cap);
    if (r_asm != r_ref) {
        fprintf(stderr, "LEN MISMATCH name='%s' layer=%d cap=%zu ref=%zu asm=%zu\n",
                name, layer, cap, r_ref, r_asm);
        exit(1);
    }
    if (cap) {
        size_t written = r_ref < cap - 1 ? r_ref : cap - 1;
        if (memcmp(dst_end, ref_buf, written + 1) != 0) {
            fprintf(stderr, "STR MISMATCH name='%s' layer=%d cap=%zu ref='%s' asm='%s'\n",
                    name, layer, cap, ref_buf, dst_end);
            exit(1);
        }
        // Verify untouched canary tail bytes [written+1 .. cap-1]
        for (size_t i = written + 1; i < cap; i++) {
            if ((unsigned char)dst_end[i] != 0xA5) {
                fprintf(stderr, "CANARY CLOBBER name='%s' layer=%d cap=%zu idx=%zu\n",
                        name, layer, cap, i);
                exit(1);
            }
        }
    }

    // 2. Test at start of RW page (flush against leading PROT_NONE page) + NULL for cap==0
    char *dst_start = cap ? guard_start_ptr(gd) : NULL;
    if (cap) memset(dst_start, 0x5A, cap);
    size_t r_asm2 = nano_tensor_name(name, layer, dst_start, cap);
    assert(r_asm2 == r_ref);
    if (cap) {
        size_t written = r_ref < cap - 1 ? r_ref : cap - 1;
        assert(memcmp(dst_start, ref_buf, written + 1) == 0);
        for (size_t i = written + 1; i < cap; i++) {
            assert((unsigned char)dst_start[i] == 0x5A);
        }
    }
    g_checks += 2;
}

static void check_guarded_name(const char *name, int layer, size_t cap, GuardBuf gn, GuardBuf gd) {
    size_t nlen = strlen(name) + 1;
    char *gname = guard_end_ptr(gn, nlen);
    memcpy(gname, name, nlen);
    check_case(gname, layer, cap, gd);
}

static void test_differential(void) {
    GuardBuf gn = guard_alloc(4096);
    GuardBuf gd = guard_alloc(4096);

    static const char *const real_names[] = {
        "token_embd", "output", "output_norm", "hc_head_read",
        "hc_attn_read", "attn_norm", "hc_moe_read", "ffn_pre_exp_norm",
        "ssm_conv1d", "ssm_dt.bias", "ssm_a", "ssm_norm",
        "ssm_in", "ssm_out", "ssm_alpha", "ssm_beta", "attn_gate",
        "attn_q", "attn_k", "attn_v", "attn_output",
        "indexer.attn_k", "indexer.k_norm", "indexer.k_norm.bias",
        "indexer.q_norm", "indexer.q_norm.bias", "indexer.proj",
        "hc_attn_mix", "hc_attn_write", "hc_ffn_read", "ffn_norm",
        "ffn_gate_inp", "exp_probs_b.bias", "ffn_up_exps", "ffn_down_exps",
        "ffn_up_shexp", "ffn_down_shexp", "ffn_routed_norm",
        "hc_ffn_mix", "hc_ffn_write",
        "nextn.eh_proj", "nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm",
    };

    static const char *const edge_names[] = {
        "", ".", ".b", ".bi", ".bia", ".bias",
        "x.bias", ".biasx", "a.bias.b",
        "..bias", ".b.bias", ".bi.bias", ".bia.bias", ".bias.bias",
        "foo.", "foo.b", "foo.bi", "foo.bia", "foo.bias",
        "bias", ".BIAS", "a.bias_0", ".bias.", "...bias",
        "a.bi.bia.b.bias", "a.bi.bia.b.biax",
    };

    // 1. All real names across layers -1 and 0..40 at standard capacity 128 + boundary caps
    const size_t std_caps[] = {0, 1, 2, 4, 5, 6, 7, 8, 15, 16, 31, 32, 128};
    for (size_t ni = 0; ni < sizeof(real_names) / sizeof(real_names[0]); ni++) {
        for (int layer = -1; layer <= 40; layer++) {
            check_guarded_name(real_names[ni], layer, 128, gn, gd);
            if (layer == -1 || layer == 0 || layer == 9 || layer == 10 || layer == 39 || layer == 40) {
                for (size_t ci = 0; ci < sizeof(std_caps) / sizeof(std_caps[0]); ci++) {
                    check_guarded_name(real_names[ni], layer, std_caps[ci], gn, gd);
                }
            }
        }
    }

    // 2. All .bias / partial-match / empty edge names across signed and boundary layers,
    //    sweeping EVERY capacity from 0 to full_len + 4 (end-guarded name & dst).
    const int edge_layers[] = {INT_MIN, -1000, -2, -1, 0, 1, 9, 10, 39, 40, 99, 100, 999, 1000, 123456789, INT_MAX};
    for (size_t ni = 0; ni < sizeof(edge_names) / sizeof(edge_names[0]); ni++) {
        for (size_t li = 0; li < sizeof(edge_layers) / sizeof(edge_layers[0]); li++) {
            int layer = edge_layers[li];
            size_t full = ref_tensor_name(edge_names[ni], layer, NULL, 0);
            for (size_t cap = 0; cap <= full + 4; cap++) {
                check_guarded_name(edge_names[ni], layer, cap, gn, gd);
            }
        }
    }

    // 3. Overflow / truncation with long names (100..260 chars), including .bias AFTER capacity!
    char long_name[300];
    const size_t long_lens[] = {110, 118, 119, 120, 121, 127, 128, 129, 160, 240};
    for (size_t li = 0; li < sizeof(long_lens) / sizeof(long_lens[0]); li++) {
        size_t n = long_lens[li];
        for (size_t i = 0; i < n; i++) long_name[i] = (char)('a' + (i % 26));
        long_name[n] = '\0';

        // Plain long name
        const int ls[] = {-1, 0, 7, 40, INT_MAX};
        const size_t caps[] = {0, 1, 5, 64, 127, 128, 129, n + 20};
        for (size_t k = 0; k < sizeof(ls) / sizeof(ls[0]); k++) {
            for (size_t c = 0; c < sizeof(caps) / sizeof(caps[0]); c++) {
                check_guarded_name(long_name, ls[k], caps[c], gn, gd);
            }
        }

        // Long name ending in ".bias" (placed past cap=128 when n>=125 -> MUST still omit ".weight"!)
        memcpy(long_name + n, ".bias", 6);
        for (size_t k = 0; k < sizeof(ls) / sizeof(ls[0]); k++) {
            for (size_t c = 0; c < sizeof(caps) / sizeof(caps[0]); c++) {
                check_guarded_name(long_name, ls[k], caps[c], gn, gd);
            }
        }
    }

    guard_free(gd);
    guard_free(gn);
}

// Verify AAPCS64 callee-saved registers (x19..x28, d8..d15, sp) and dirty upper-32 bits of w1.
static void test_abi_preservation(void) {
    char dst[128];
    const int layers[] = {-1, 0, 7, 40, INT_MIN, INT_MAX};
    const char *names[] = {"token_embd", "ssm_dt.bias", "indexer.k_norm.bias", "ffn_up_exps"};

    for (size_t li = 0; li < sizeof(layers) / sizeof(layers[0]); li++) {
        for (size_t ni = 0; ni < sizeof(names) / sizeof(names[0]); ni++) {
            uint64_t dirty_layer = 0xdeadbeef00000000ULL | (uint32_t)layers[li];
            register uint64_t r0 __asm__("x0") = (uint64_t)(uintptr_t)names[ni];
            register uint64_t r1 __asm__("x1") = dirty_layer;
            register uint64_t r2 __asm__("x2") = (uint64_t)(uintptr_t)dst;
            register uint64_t r3 __asm__("x3") = 128;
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
                "mov x19, #0x111\n"
                "mov x20, #0x222\n"
                "mov x21, #0x333\n"
                "mov x22, #0x444\n"
                "mov x23, #0x555\n"
                "mov x24, #0x666\n"
                "mov x25, #0x777\n"
                "mov x26, #0x888\n"
                "mov x27, #0x999\n"
                "mov x28, sp\n"
                "fmov d8,  x19\n"
                "fmov d9,  x20\n"
                "fmov d10, x21\n"
                "fmov d11, x22\n"
                "fmov d12, x23\n"
                "fmov d13, x24\n"
                "fmov d14, x25\n"
                "fmov d15, x26\n"
                "bl _nano_tensor_name\n"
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
                "ldp d14, d15, [sp, #128]\n"
                "ldp d12, d13, [sp, #112]\n"
                "ldp d10, d11, [sp, #96]\n"
                "ldp d8,  d9,  [sp, #80]\n"
                "ldp x27, x28, [sp, #64]\n"
                "ldp x25, x26, [sp, #48]\n"
                "ldp x23, x24, [sp, #32]\n"
                "ldp x21, x22, [sp, #16]\n"
                "ldp x19, x20, [sp], #144\n"
                : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "=r"(r_ok)
                :
                : "x4", "x5", "x6", "x7", "x8", "x10", "x11", "x12", "x13",
                  "x14", "x15", "x16", "x17", "x30", "v0", "v1", "v2", "v3",
                  "v4", "v5", "v6", "v7", "cc", "memory");
            size_t ret = (size_t)r0;
            uint64_t ok = r_ok;
            assert(ok == 1);
            char ref[128];
            size_t r = ref_tensor_name(names[ni], layers[li], ref, sizeof(ref));
            assert(ret == r && strcmp(dst, ref) == 0);
            g_checks++;
        }
    }
}

static void test_negative_control(void) {
    char a[128], b[128];
    size_t la = nano_tensor_name("ssm_dt.bias", 12, a, sizeof(a));
    size_t lb = nano_tensor_name("ssm_dt.biax", 12, b, sizeof(b));
    assert(la == 18 && strcmp(a, "blk.12.ssm_dt.bias") == 0);
    assert(lb == 25 && strcmp(b, "blk.12.ssm_dt.biax.weight") == 0);
    // Negative layer must NOT omit .weight even for .bias
    size_t lc = nano_tensor_name("ssm_dt.bias", -1, a, sizeof(a));
    assert(lc == 18 && strcmp(a, "ssm_dt.bias.weight") == 0);
    // Overflow must report full length > cap and truncate to cap-1 + NUL
    size_t ld = nano_tensor_name("indexer.k_norm.bias", 40, a, 10);
    assert(ld == 26 && strcmp(a, "blk.40.in") == 0);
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
    struct { const char *label; const char *name; int layer; } cases[] = {
        {"layer=-1",      "token_embd",          -1},
        {"layer=7 norm",  "ffn_pre_exp_norm",     7},
        {"layer=25 bias", "indexer.k_norm.bias", 25},
        {"layer=40 mtp",  "nextn.eh_proj",       40},
    };
    double scale = ns_per_tick();
    char dst[128];
    volatile size_t sink = 0;

    printf("tensor_name median ns (31 runs x 4096 calls, cap=128):\n");
    printf("%-16s %10s %10s %8s\n", "case", "C(snprintf)", "ASM", "speedup");
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        double med[2];
        for (int use_asm = 0; use_asm <= 1; use_asm++) {
            double samples[31];
            for (int r = -3; r < 31; r++) {
                uint64_t t0 = mach_absolute_time();
                size_t acc = 0;
                for (unsigned k = 0; k < 4096; k++) {
                    acc += use_asm
                        ? nano_tensor_name(cases[ci].name, cases[ci].layer, dst, sizeof(dst))
                        : ref_tensor_name(cases[ci].name, cases[ci].layer, dst, sizeof(dst));
                    acc += (unsigned char)dst[0];
                }
                uint64_t t1 = mach_absolute_time();
                sink += acc;
                if (r >= 0) samples[r] = (double)(t1 - t0) * scale / 4096.0;
            }
            qsort(samples, 31, sizeof(double), cmp_double);
            med[use_asm] = samples[15];
        }
        printf("%-16s %10.1f %10.1f %7.2fx\n",
               cases[ci].label, med[0], med[1], med[0] / med[1]);
    }
    (void)sink;
}

int main(void) {
    test_differential();
    test_abi_preservation();
    test_negative_control();
    printf("differential: %llu checks passed, 0 mismatches (guard pages + ABI clean)\n",
           (unsigned long long)g_checks);
    printf("negative control: ok\n");
    benchmark();
    return 0;
}
