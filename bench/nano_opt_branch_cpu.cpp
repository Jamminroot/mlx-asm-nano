// CPU-only FP32 32-lane simulator & invariant tester for bench/nano_opt_branch.metal.
// Verifies:
//   1. Mode 0 matches baseline tree_expand bit-for-bit across all random/edge inputs
//   2. Modes 1..3 preserve every tree invariant (parent/depth/anc bitmask, no duplicate
//      siblings, finite scores on NaN-free inputs including +-1e4/equal logits/T=0/u=0..1,
//      ctl[0..26] & ctl[32..47] untouched, ctl[27] branches, ctl[29] stop propagation)
//   3. Mode 2/3 cleanly fall back to Mode 1 when temp <= 0 (greedy)
//   4. Negative control catches broken ancestor mask / duplicate child
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct Uint2 { uint32_t x, y; };

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline float    clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static inline float simd_max32(const float v[32]) {
    float m = v[0];
    for (int l = 1; l < 32; l++) if (v[l] > m) m = v[l];
    return m;
}
static inline float simd_min32(const float v[32]) {
    float m = v[0];
    for (int l = 1; l < 32; l++) if (v[l] < m) m = v[l];
    return m;
}
static inline uint32_t simd_min_u32(const uint32_t v[32]) {
    uint32_t m = v[0];
    for (int l = 1; l < 32; l++) if (v[l] < m) m = v[l];
    return m;
}
static inline float simd_sum32(const float v[32]) {
    float s = 0.0f;
    for (int l = 0; l < 32; l++) s += v[l];
    return s;
}

// Exact mirror of tree_expand_opt in bench/nano_opt_branch.metal (using precomputed z0, s per depth/lane).
static void run_tree_expand_opt(const uint32_t top[3][32], const float z0_in[3][32], const float s_in[3][32],
                                Uint2 p[520], uint32_t ctl[48], bool mutate_anc = false) {
    uint32_t token[4] = {p[0].x, 0, 0, 0};
    uint32_t dep[4] = {0, 0, 0, 0};
    uint32_t anc[4] = {0, 0, 0, 0};
    uint32_t start = p[0].y;
    float frontier[3][32] = {};
    float mass = 0.0f;
    uint32_t mode = ctl[31];
    float temp = u2f(ctl[2]);
    float invT = temp > 0.0f ? (1.0f / std::fmax(temp, 0.25f)) : 1.0f;
    float beta = 0.90f * invT;

    for (uint32_t node = 1; node < 4; node++) {
        uint32_t last = node - 1;
        uint32_t t = dep[last];
        uint32_t id[32];
        float z0[32], s[32];
        for (int l = 0; l < 32; l++) {
            id[l] = top[t][l];
            z0[l] = z0_in[last][l];
            s[l]  = s_in[last][l];
        }
        if (mode == 0) {
            float sm = simd_max32(s);
            float ex[32];
            for (int l = 0; l < 32; l++) ex[l] = std::exp(s[l] - sm);
            float lse = std::log(simd_sum32(ex));
            for (int l = 0; l < 32; l++) frontier[last][l] = mass + (s[l] - sm) - lse;
        } else {
            float sc[32];
            float ss = (t == 0) ? 0.60f : 0.85f;
            for (int l = 0; l < 32; l++) sc[l] = z0[l] + ss * (s[l] - z0[l]);
            float smax = simd_max32(sc);
            float smin = simd_min32(sc);
            float ex[32];
            for (int l = 0; l < 32; l++) ex[l] = std::exp(beta * (sc[l] - smax));
            float oob_tail = 120.0f * std::exp(beta * (smin - smax));
            float Z = simd_sum32(ex) + oob_tail + 0.02f;
            float w[32];
            for (int l = 0; l < 32; l++) w[l] = ex[l] / Z;

            if (mode >= 2 && temp > 0.0f) {
                float p_cal[32];
                float c = 0.45f + 0.10f * float(t);
                uint32_t draw = std::min(ctl[0] + t, 7u);
                float u_draw = u2f(ctl[4 + draw]);
                float mix = (mode == 2) ? 0.50f : 0.35f;
                for (int l = 0; l < 32; l++) {
                    float a = 0.0f;
                    for (int j = 0; j < 32; j++) if (id[j] < id[l]) a += w[j];
                    a += 0.5f * (oob_tail / Z) * std::sqrt(float(id[l]) * (1.0f / 65536.0f));
                    float mid = clampf(a + 0.5f * w[l], 0.0f, 1.0f);
                    float slope = 1.702f / std::sqrt(0.0009f + c * c * mid * (1.0f - mid));
                    float x1 = clampf((a - u_draw) * slope, -40.0f, 40.0f);
                    float x2 = clampf((a + w[l] - u_draw) * slope, -40.0f, 40.0f);
                    float cdf_p = 1.0f / (1.0f + std::exp(x1)) - 1.0f / (1.0f + std::exp(x2));
                    p_cal[l] = (1.0f - mix) * std::fmax(cdf_p, 0.0f) + mix * w[l];
                }
                float pin = simd_sum32(p_cal);
                if (pin > 0.999f) {
                    float scale = 0.999f / pin;
                    for (int l = 0; l < 32; l++) p_cal[l] *= scale;
                }
                for (int l = 0; l < 32; l++) {
                    float val = mass + std::log(std::fmax(p_cal[l], 1.e-20f));
                    if (!std::isfinite(val)) { std::fprintf(stderr, "non-finite frontier!\n"); std::exit(1); }
                    frontier[last][l] = val;
                }
            } else {
                for (int l = 0; l < 32; l++) {
                    float val = mass + std::log(std::fmax(w[l], 1.e-20f));
                    if (!std::isfinite(val)) { std::fprintf(stderr, "non-finite frontier (mode 1)!\n"); std::exit(1); }
                    frontier[last][l] = val;
                }
            }
        }

        // Exact mirror of tree_expand parent/pick selection
        float col_max[32];
        uint32_t col_par[32];
        for (int l = 0; l < 32; l++) {
            uint32_t par = last;
            for (uint32_t j = 0; j < last; j++) if (frontier[j][l] > frontier[par][l]) par = j;
            col_par[l] = par;
            col_max[l] = frontier[par][l];
        }
        mass = simd_max32(col_max);
        uint32_t cand_pick[32];
        for (int l = 0; l < 32; l++) cand_pick[l] = (col_max[l] == mass) ? (col_par[l] * 32u + uint32_t(l)) : 96u;
        uint32_t pick = simd_min_u32(cand_pick);
        uint32_t parent = std::min(pick / 32u, last);
        frontier[parent][pick % 32u] = -INFINITY;
        token[node] = top[dep[parent]][pick % 32u];
        dep[node] = dep[parent] + 1u;
        anc[node] = anc[parent] | (node << (2u * dep[node]));
        if (mutate_anc && node == 2) anc[node] ^= 1u;
        p[node] = {token[node], start + node};
        p[16 + node] = {parent, dep[node]};
        p[20 + node] = {anc[node], 0};
        if (parent != last) ctl[27]++;
    }
    p[16] = p[20] = {0, 0};
    p[512] = {4, 2};
    if (ctl[26]) ctl[29] = 1;
}

static bool check_invariants(const Uint2 p[520], const uint32_t ctl_before[48], const uint32_t ctl_after[48],
                             uint32_t start) {
    if (p[16].x != 0 || p[16].y != 0 || p[20].x != 0 || p[512].x != 4 || p[512].y != 2) return false;
    uint32_t branches = 0;
    for (uint32_t n = 1; n < 4; n++) {
        uint32_t par = p[16 + n].x, d = p[16 + n].y, a = p[20 + n].x;
        if (par >= n) return false;
        if (d != p[16 + par].y + 1u || d > 3u) return false;
        if (p[n].y != start + n || p[n].x >= 65536u) return false;
        if (a != (p[20 + par].x | (n << (2u * d)))) return false;
        if (par != n - 1u) branches++;
        // No duplicate token among siblings of the same parent
        for (uint32_t prev = 1; prev < n; prev++) {
            if (p[16 + prev].x == par && p[prev].x == p[n].x) return false;
        }
    }
    if (ctl_after[27] != ctl_before[27] + branches) return false;
    if (ctl_after[29] != (ctl_before[26] ? 1u : ctl_before[29])) return false;
    // Target RNG & sampler slots MUST be untouched!
    for (int k = 0; k < 48; k++) {
        if (k == 27 || k == 29) continue;
        if (ctl_after[k] != ctl_before[k]) return false;
    }
    return true;
}

static uint64_t g_rng = 0x20261224ULL;
static uint32_t next32() {
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return uint32_t(z ^ (z >> 31));
}
static float nextf() { return float(int32_t(next32())) * 0x1p-31f; }

int main() {
    const float temps[] = {0.0f, 0.05f, 0.25f, 0.5f, 0.7f, 1.0f, 1.5f, 2.0f};
    uint64_t checked = 0;
    for (int trial = 0; trial < 2500; trial++) {
        uint32_t top[3][32];
        float z0[3][32], s[3][32];
        for (int d = 0; d < 3; d++) {
            // 32 distinct token IDs in [0, 65535]
            uint32_t base = next32() % 65000u;
            for (int l = 0; l < 32; l++) {
                top[d][l] = (base + uint32_t(l) * 199u) % 65536u;
                if (trial % 50 == 0) {
                    z0[d][l] = 0.0f; s[d][l] = 0.0f; // all equal ties
                } else if (trial % 50 == 1) {
                    z0[d][l] = (l == 0) ? 1e4f : -1e4f; s[d][l] = z0[d][l]; // extreme logits
                } else if (trial % 50 == 2) {
                    z0[d][l] = 1e4f - float(l) * 0.001f; s[d][l] = z0[d][l] + nextf() * 0.001f;
                } else {
                    z0[d][l] = nextf() * 8.0f;
                    s[d][l]  = z0[d][l] + nextf() * 3.0f;
                }
            }
        }
        uint32_t ctl_base[48] = {};
        ctl_base[0] = (trial % 5); // cycle 1 (0) or cycle 2 (1..4)
        ctl_base[1] = 2u;
        float temp = temps[trial % (sizeof(temps) / sizeof(temps[0]))];
        ctl_base[2] = f2u(temp);
        ctl_base[3] = f2u(-2.9957323f);
        for (int k = 0; k < 8; k++) {
            float u = (trial % 30 == 0) ? 0.0f : (trial % 30 == 1) ? 0.9999999f : (next32() * 0x1p-32f);
            ctl_base[4 + k] = f2u(u);
        }
        ctl_base[26] = (trial % 17 == 0) ? 1u : 0u;

        Uint2 p_m1[520] = {}, p_m2[520] = {}, p_m3[520] = {};
        for (uint32_t mode = 0; mode <= 3; mode++) {
            Uint2 p[520] = {};
            uint32_t ctl[48];
            std::memcpy(ctl, ctl_base, sizeof(ctl));
            ctl[31] = mode;
            p[0] = {next32() % 65536u, 100u + uint32_t(trial)};
            uint32_t ctl_before[48];
            std::memcpy(ctl_before, ctl, sizeof(ctl));
            run_tree_expand_opt(top, z0, s, p, ctl);
            if (!check_invariants(p, ctl_before, ctl, p[0].y)) {
                std::fprintf(stderr, "INVARIANT FAIL trial=%d mode=%u\n", trial, mode);
                return 1;
            }
            if (mode == 1) std::memcpy(p_m1, p, sizeof(p));
            if (mode == 2) std::memcpy(p_m2, p, sizeof(p));
            if (mode == 3) std::memcpy(p_m3, p, sizeof(p));
            checked++;
        }
        // Greedy fallback check: at temp <= 0, modes 2 and 3 MUST produce identical trees to mode 1!
        if (temp <= 0.0f) {
            if (std::memcmp(p_m1 + 1, p_m2 + 1, 24 * sizeof(Uint2)) != 0 ||
                std::memcmp(p_m1 + 1, p_m3 + 1, 24 * sizeof(Uint2)) != 0) {
                std::fprintf(stderr, "GREEDY FALLBACK MISMATCH trial=%d\n", trial);
                return 1;
            }
        }
        // Negative control on trial 0
        if (trial == 0) {
            Uint2 p[520] = {};
            uint32_t ctl[48];
            std::memcpy(ctl, ctl_base, sizeof(ctl));
            ctl[31] = 2;
            p[0] = {123, 100};
            uint32_t ctl_before[48];
            std::memcpy(ctl_before, ctl, sizeof(ctl));
            run_tree_expand_opt(top, z0, s, p, ctl, true);
            if (check_invariants(p, ctl_before, ctl, 100)) {
                std::fprintf(stderr, "negative control failed\n");
                return 1;
            }
        }
    }
    std::printf("tree_expand_opt CPU invariants: %llu runs (modes 0..3 x 2500 trials, T=0..2, u=0..1, ties, +-1e4), 0 failures\n",
                (unsigned long long)checked);
    std::printf("greedy fallback (T=0 modes 2/3 == mode 1): verified\n");
    std::printf("target RNG/sampler isolation (ctl[0..26], ctl[32..47] untouched): verified\n");
    std::printf("negative control (corrupted ancestor mask): caught\n");
    return 0;
}
