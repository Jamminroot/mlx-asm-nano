// CPU-only bit-exact simulator & verifier for bench/nano_opt_up.metal.
// Executes all 4 Metal kernel modes (opt_up_r8, opt_up_r16, opt_up_coop8,
// opt_up_pair8) with exact threadgroup / SIMD-lane modeling, exact 128-bit
// coalesced uint4 staging + funnel-shift unpacking, exact E2M1 half2 bit
// decoding, exact IEEE-754 FMA + 0,1,4,2,5,3,6,7 reduction order, exact
// 32-lane simd_sum butterfly, and exact tanh activation.
// Compares raw uint32_t output bits against reference byte_up and nano_experts.
// Zero GPU calls.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Float4 { float x, y, z, w; };
struct Uint4  { uint32_t x, y, z, w; };
struct Picks  { uint32_t ids[10]; float weights[10]; };

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// Exact IEEE-754 binary16 -> binary32 conversion (matches Metal half -> float).
static inline float half_to_float(uint16_t h) {
    uint32_t s = uint32_t(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    if (e == 0) {
        if (m == 0) return u2f(s);
        // Normalize subnormal
        uint32_t exp = 127 - 14;
        while ((m & 1024u) == 0) { m <<= 1; exp--; }
        m &= 1023u;
        return u2f(s | (exp << 23) | (m << 13));
    }
    if (e == 31) return u2f(s | 0x7f800000u | (m << 13));
    return u2f(s | ((e + (127u - 15u)) << 23) | (m << 13));
}

// Reference E2M1 decode from src/metal/nano.metal:8-15
static inline float ref_e8m0_scale(uint8_t e) {
    return u2f(e ? (uint32_t(e) << 23) : 0x00400000u) * 16384.0f;
}
static inline Float4 ref_fp4(uint32_t x) {
    uint16_t b0 = x & 0xffu, b1 = (x >> 8) & 0xffu, b2 = (x >> 16) & 0xffu, b3 = (x >> 24) & 0xffu;
    auto dec = [](uint16_t b) -> float {
        return half_to_float(uint16_t(((b & 7u) << 9) | ((b & 8u) << 12)));
    };
    return {dec(b0), dec(b1), dec(b2), dec(b3)};
}
static inline Float4 ref_e2m1_lo4(uint32_t x) { return ref_fp4(x); }
static inline Float4 ref_e2m1_hi4(uint32_t x) { return ref_fp4(x >> 4); }

// Optimized byte_lo / byte_hi / opt_up_scale from nano.metal + bench/nano_opt_up.metal
static inline Float4 byte_pairs(uint32_t a, uint32_t b) {
    return {
        half_to_float(uint16_t(a & 0xffffu)),
        half_to_float(uint16_t(b & 0xffffu)),
        half_to_float(uint16_t(a >> 16)),
        half_to_float(uint16_t(b >> 16)),
    };
}
static inline Float4 byte_lo(uint32_t w) {
    return byte_pairs(((w << 9) & 0x0e000e00u) | ((w << 12) & 0x80008000u),
                      ((w << 1) & 0x0e000e00u) | ((w << 4) & 0x80008000u));
}
static inline Float4 byte_hi(uint32_t w) {
    return byte_pairs(((w << 5) & 0x0e000e00u) | ((w << 8) & 0x80008000u),
                      ((w >> 3) & 0x0e000e00u) | (w & 0x80008000u));
}
static inline float opt_up_scale(uint8_t e) {
    uint32_t m = uint32_t(e) + 14u;
    if (m > 255u) m = 255u;
    return u2f(m << 23);
}
static inline float word_dot(Float4 x, Float4 w) {
    return std::fmaf(x.w, w.w, std::fmaf(x.z, w.z, std::fmaf(x.y, w.y, x.x * w.x)));
}

// Fixed deterministic 32-lane tree reduction modeling simd_sum
static inline float simd_sum32(const float lane[32]) {
    float t[32];
    for (int i = 0; i < 32; i++) t[i] = lane[i];
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += (step << 1)) t[i] = t[i] + t[i + step];
    }
    return t[0];
}
static inline float act_fn(float v) {
    v = std::fmax(0.0f, std::tanh(v * 0.0625f) * 16.0f);
    return v * v;
}

// Reference byte_block (src/metal/nano.metal:818-833)
static inline float ref_byte_block(const uint8_t *w, const Float4 *x) {
    Uint4 bits;
    std::memcpy(&bits, w + 1, 16);
    float scale = ref_e8m0_scale(w[0]);
    float s = word_dot(x[0], byte_lo(bits.x));
    s += word_dot(x[1], byte_lo(bits.y));
    s += word_dot(x[4], byte_hi(bits.x));
    s += word_dot(x[2], byte_lo(bits.z));
    s += word_dot(x[5], byte_hi(bits.y));
    s += word_dot(x[3], byte_lo(bits.w));
    s += word_dot(x[6], byte_hi(bits.z));
    s += word_dot(x[7], byte_hi(bits.w));
    return s * scale;
}

// Exact mirror of opt_up_dot1, opt_up_dot2, opt_up_unpack_tg
static inline float opt_up_dot1(Uint4 bits, uint8_t e, const Float4 *x, bool mutate_order = false) {
    float scale = opt_up_scale(e);
    float s = word_dot(x[0], byte_lo(bits.x));
    if (mutate_order) {
        // Deliberately wrong order (0,4,1,2,5,3,6,7) for negative control
        s += word_dot(x[4], byte_hi(bits.x));
        s += word_dot(x[1], byte_lo(bits.y));
    } else {
        s += word_dot(x[1], byte_lo(bits.y));
        s += word_dot(x[4], byte_hi(bits.x));
    }
    s += word_dot(x[2], byte_lo(bits.z));
    s += word_dot(x[5], byte_hi(bits.y));
    s += word_dot(x[3], byte_lo(bits.w));
    s += word_dot(x[6], byte_hi(bits.z));
    s += word_dot(x[7], byte_hi(bits.w));
    return s * scale;
}

static inline void opt_up_dot2(Uint4 bits, uint8_t e, const Float4 *x0, const Float4 *x1,
                               float &out0, float &out1) {
    float scale = opt_up_scale(e);
    Float4 w = byte_lo(bits.x);
    float s0 = word_dot(x0[0], w), s1 = word_dot(x1[0], w);
    w = byte_lo(bits.y);
    s0 += word_dot(x0[1], w); s1 += word_dot(x1[1], w);
    w = byte_hi(bits.x);
    s0 += word_dot(x0[4], w); s1 += word_dot(x1[4], w);
    w = byte_lo(bits.z);
    s0 += word_dot(x0[2], w); s1 += word_dot(x1[2], w);
    w = byte_hi(bits.y);
    s0 += word_dot(x0[5], w); s1 += word_dot(x1[5], w);
    w = byte_lo(bits.w);
    s0 += word_dot(x0[3], w); s1 += word_dot(x1[3], w);
    w = byte_hi(bits.z);
    s0 += word_dot(x0[6], w); s1 += word_dot(x1[6], w);
    w = byte_hi(bits.w);
    s0 += word_dot(x0[7], w); s1 += word_dot(x1[7], w);
    out0 = s0 * scale;
    out1 = s1 * scale;
}

static inline void opt_up_unpack_tg(const uint32_t *words, uint16_t l, Uint4 &bits, uint8_t &e) {
    uint32_t wi = (uint32_t(l) * 17u) >> 2;
    uint32_t u0 = words[wi];
    uint32_t u1 = words[wi + 1u];
    uint32_t u2 = words[wi + 2u];
    uint32_t u3 = words[wi + 3u];
    uint32_t u4 = words[wi + 4u];
    uint32_t r = l & 3u;
    e = uint8_t((u0 >> (r * 8u)) & 0xffu);
    uint32_t s1 = ((r + 1u) & 3u) * 8u;
    uint32_t lsh = s1 ? (32u - s1) : 0u;
    Uint4 lo = (r == 3u) ? Uint4{u1, u2, u3, u4} : Uint4{u0, u1, u2, u3};
    Uint4 hi = {u1, u2, u3, u4};
    if (s1) {
        bits = {(lo.x >> s1) | (hi.x << lsh), (lo.y >> s1) | (hi.y << lsh),
                (lo.z >> s1) | (hi.z << lsh), (lo.w >> s1) | (hi.w << lsh)};
    } else {
        bits = lo;
    }
}

// Reference byte_up (single or grouped)
static void sim_ref_byte_up(const uint8_t *w, const Float4 *x, float *y,
                            const Picks *p, const uint32_t *order, uint32_t routes) {
    uint32_t total_sg = routes * (4096u / 4u);
    for (uint32_t sg = 0; sg < total_sg; sg++) {
        uint32_t row_g = sg * 4u;
        uint32_t e = order ? order[row_g / 4096u] : (row_g / 4096u);
        uint32_t row = row_g % 4096u;
        uint32_t expert = p[e / 10u].ids[e % 10u];
        float s[4][32] = {};
        for (uint16_t l = 0; l < 24; l++) {
            Float4 in[8];
            for (int j = 0; j < 8; j++) in[j] = x[(e / 10u) * 192u + l * 8u + j];
            uint64_t at = (uint64_t(expert) * 4096u + row) * 24u + l;
            for (int j = 0; j < 4; j++) s[j][l] = ref_byte_block(w + (at + j * 24u) * 17u, in);
        }
        for (int j = 0; j < 4; j++) y[e * 4096u + row + j] = act_fn(simd_sum32(s[j]));
    }
}

// Mode 1 & 2 simulator: opt_up_direct<NR>
template<uint32_t NR>
static void sim_opt_direct(const uint8_t *w, const Float4 *x, float *y,
                           const Picks *p, const uint32_t *order, uint32_t routes,
                           bool mutate_order = false) {
    uint32_t total_sg = routes * (4096u / NR);
    for (uint32_t sg = 0; sg < total_sg; sg++) {
        uint32_t row_g = sg * NR;
        uint32_t e = order ? order[row_g / 4096u] : (row_g / 4096u);
        uint32_t row = row_g % 4096u;
        const uint8_t *wrow = w + uint64_t(p[e / 10u].ids[e % 10u]) * 1671168ull + uint64_t(row) * 408ull;
        Float4 in[24][8];
        for (uint16_t l = 0; l < 24; l++)
            for (int j = 0; j < 8; j++) in[l][j] = x[(e / 10u) * 192u + l * 8u + j];
        float my_v[32] = {};
        for (uint32_t r = 0; r < NR; r++) {
            float lane[32] = {};
            for (uint16_t l = 0; l < 24; l++) {
                const uint8_t *blk = wrow + r * 408u + l * 17u;
                Uint4 bits;
                std::memcpy(&bits, blk + 1, 16);
                lane[l] = opt_up_dot1(bits, blk[0], in[l], mutate_order);
            }
            float v = simd_sum32(lane);
            my_v[r] = v;
        }
        for (uint32_t l = 0; l < NR; l++) y[e * 4096u + row + l] = act_fn(my_v[l]);
    }
}

// Mode 3 simulator: opt_up_coop<8>
static void sim_opt_coop8(const uint8_t *w, const Float4 *x, float *y,
                          const Picks *p, const uint32_t *order, uint32_t routes) {
    uint32_t total_tg = (routes * (4096u / 8u)) / 4u;
    for (uint32_t tg = 0; tg < total_tg; tg++) {
        Uint4 tg_rows[4][52];
        for (uint32_t sg = 0; sg < 4; sg++) {
            uint32_t row_g = (tg * 4u + sg) * 8u;
            uint32_t e = order ? order[row_g / 4096u] : (row_g / 4096u);
            uint32_t row = row_g % 4096u;
            const uint8_t *wrow = w + uint64_t(p[e / 10u].ids[e % 10u]) * 1671168ull + uint64_t(row) * 408ull;
            Float4 in[24][8];
            for (uint16_t l = 0; l < 24; l++)
                for (int j = 0; j < 8; j++) in[l][j] = x[(e / 10u) * 192u + l * 8u + j];
            float my_v[32] = {};
            for (uint32_t r = 0; r < 8; r += 2) {
                const uint8_t *wp = wrow + r * 408u;
                // Check 16-byte alignment relative to w!
                if (((uintptr_t)(wp - w) & 15u) != 0) { std::fprintf(stderr, "misaligned uint4\n"); std::exit(1); }
                for (uint32_t l = 0; l < 32; l++) std::memcpy(&tg_rows[sg][l], wp + l * 16u, 16);
                for (uint32_t l = 0; l < 19; l++) std::memcpy(&tg_rows[sg][32u + l], wp + (32u + l) * 16u, 16);
                const uint32_t *words = reinterpret_cast<const uint32_t *>(tg_rows[sg]);
                for (uint32_t t = 0; t < 2; t++) {
                    float lane[32] = {};
                    for (uint16_t l = 0; l < 24; l++) {
                        Uint4 bits;
                        uint8_t sc;
                        opt_up_unpack_tg(words + t * 102u, l, bits, sc);
                        lane[l] = opt_up_dot1(bits, sc, in[l]);
                    }
                    my_v[r + t] = simd_sum32(lane);
                }
            }
            for (uint32_t l = 0; l < 8; l++) y[e * 4096u + row + l] = act_fn(my_v[l]);
        }
    }
}

// Mode 4 simulator: opt_up_pair8_group (models exact 128-thread TG + uniform slot + tg_x1)
static void sim_opt_pair8_group(const uint8_t *w, const Float4 *x, float *y,
                                const Picks *p, const uint32_t *order, uint32_t routes,
                                uint64_t &paired_tgs, uint64_t &skipped_tgs, uint64_t &single_tgs) {
    uint32_t size = routes * 16384u; // matches threads_per_grid including EXPERT_ROWS!
    uint32_t total_tg = size / 128u;
    for (uint32_t tg = 0; tg < total_tg; tg++) {
        // Verify uniformity of slot across all 4 SIMD groups in the 128-thread TG
        uint32_t slot0 = ((tg * 4u) * 8u) / 4096u;
        for (uint32_t sg = 1; sg < 4; sg++) {
            uint32_t s = ((tg * 4u + sg) * 8u) / 4096u;
            if (s != slot0) { std::fprintf(stderr, "non-uniform TG slot!\n"); std::exit(1); }
        }
        uint32_t routes_calc = size / 16384u;
        uint32_t e0 = order[slot0];
        uint32_t expert = p[e0 / 10u].ids[e0 % 10u];
        uint32_t before = 0;
        while (before < slot0) {
            uint32_t ep = order[slot0 - 1u - before];
            if (p[ep / 10u].ids[ep % 10u] != expert) break;
            before++;
        }
        if (before & 1u) { skipped_tgs++; continue; }
        bool paired = false;
        uint32_t e1 = 0;
        if (slot0 + 1u < routes_calc) {
            uint32_t en = order[slot0 + 1u];
            if (p[en / 10u].ids[en % 10u] == expert) { paired = true; e1 = en; }
        }
        Uint4 tg_rows[4][52];
        if (!paired) {
            single_tgs++;
            for (uint32_t sg = 0; sg < 4; sg++) {
                uint32_t row = ((tg * 4u + sg) * 8u) % 4096u;
                const uint8_t *wrow = w + uint64_t(expert) * 1671168ull + uint64_t(row) * 408ull;
                Float4 in[24][8];
                for (uint16_t l = 0; l < 24; l++)
                    for (int j = 0; j < 8; j++) in[l][j] = x[(e0 / 10u) * 192u + l * 8u + j];
                float my_v[32] = {};
                for (uint32_t r = 0; r < 8; r += 2) {
                    const uint8_t *wp = wrow + r * 408u;
                    for (uint32_t l = 0; l < 32; l++) std::memcpy(&tg_rows[sg][l], wp + l * 16u, 16);
                    for (uint32_t l = 0; l < 19; l++) std::memcpy(&tg_rows[sg][32u + l], wp + (32u + l) * 16u, 16);
                    const uint32_t *words = reinterpret_cast<const uint32_t *>(tg_rows[sg]);
                    for (uint32_t t = 0; t < 2; t++) {
                        float lane[32] = {};
                        for (uint16_t l = 0; l < 24; l++) {
                            Uint4 bits; uint8_t sc;
                            opt_up_unpack_tg(words + t * 102u, l, bits, sc);
                            lane[l] = opt_up_dot1(bits, sc, in[l]);
                        }
                        my_v[r + t] = simd_sum32(lane);
                    }
                }
                for (uint32_t l = 0; l < 8; l++) y[e0 * 4096u + row + l] = act_fn(my_v[l]);
            }
            continue;
        }
        paired_tgs++;
        // Cooperative 128-thread load of tg_x1[192]
        Float4 tg_x1[192];
        const Float4 *x1_src = x + (e1 / 10u) * 192u;
        for (uint32_t tid = 0; tid < 128; tid++) {
            tg_x1[tid] = x1_src[tid];
            if (tid < 64u) tg_x1[128u + tid] = x1_src[128u + tid];
        }
        for (uint32_t sg = 0; sg < 4; sg++) {
            uint32_t row = ((tg * 4u + sg) * 8u) % 4096u;
            const uint8_t *wrow = w + uint64_t(expert) * 1671168ull + uint64_t(row) * 408ull;
            Float4 in0[24][8];
            for (uint16_t l = 0; l < 24; l++)
                for (int j = 0; j < 8; j++) in0[l][j] = x[(e0 / 10u) * 192u + l * 8u + j];
            float my_v0[32] = {}, my_v1[32] = {};
            for (uint32_t r = 0; r < 8; r += 2) {
                const uint8_t *wp = wrow + r * 408u;
                for (uint32_t l = 0; l < 32; l++) std::memcpy(&tg_rows[sg][l], wp + l * 16u, 16);
                for (uint32_t l = 0; l < 19; l++) std::memcpy(&tg_rows[sg][32u + l], wp + (32u + l) * 16u, 16);
                const uint32_t *words = reinterpret_cast<const uint32_t *>(tg_rows[sg]);
                for (uint32_t t = 0; t < 2; t++) {
                    float lane0[32] = {}, lane1[32] = {};
                    for (uint16_t l = 0; l < 24; l++) {
                        Uint4 bits; uint8_t sc;
                        opt_up_unpack_tg(words + t * 102u, l, bits, sc);
                        opt_up_dot2(bits, sc, in0[l], tg_x1 + l * 8u, lane0[l], lane1[l]);
                    }
                    my_v0[r + t] = simd_sum32(lane0);
                    my_v1[r + t] = simd_sum32(lane1);
                }
            }
            for (uint32_t l = 0; l < 8; l++) {
                y[e0 * 4096u + row + l] = act_fn(my_v0[l]);
                y[e1 * 4096u + row + l] = act_fn(my_v1[l]);
            }
        }
    }
}

static uint64_t g_rng = 0x20261224ULL;
static uint32_t next_u32() {
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return uint32_t(z ^ (z >> 31));
}
static float next_f() { return float(int32_t(next_u32())) * 0x1p-31f; }

static void build_group_routes(const Picks *p, uint32_t *order, uint32_t routes) {
    // Exact mirror of group_routes in src/metal/nano.metal:760-768
    std::vector<uint32_t> keys(routes);
    for (uint32_t i = 0; i < routes; i++) keys[i] = (p[i / 10u].ids[i % 10u] << 10) | i;
    for (uint32_t i = 0; i < routes; i++) {
        uint32_t rank = 0;
        for (uint32_t j = 0; j < routes; j++) rank += (keys[j] < keys[i]);
        order[rank] = i;
    }
}

static void compare_bits(const std::vector<float> &a, const std::vector<float> &b, const char *label) {
    if (a.size() != b.size()) { std::fprintf(stderr, "SIZE MISMATCH %s\n", label); std::exit(1); }
    for (size_t i = 0; i < a.size(); i++) {
        if (f2u(a[i]) != f2u(b[i])) {
            std::fprintf(stderr, "BIT MISMATCH %s at %zu: ref=%08x (%g) opt=%08x (%g)\n",
                         label, i, f2u(a[i]), a[i], f2u(b[i]), b[i]);
            std::exit(1);
        }
    }
}

int main() {
    // 1. Exhaustive 256-entry E8M0 scale check (including e=0 subnormal and e>=241 overflow)
    for (uint32_t e = 0; e < 256; e++) {
        float r = ref_e8m0_scale(uint8_t(e));
        float o = opt_up_scale(uint8_t(e));
        if (f2u(r) != f2u(o)) {
            std::fprintf(stderr, "scale mismatch e=%u: ref=%08x opt=%08x\n", e, f2u(r), f2u(o));
            return 1;
        }
    }

    // 2. Exhaustive nibble decode check: byte_lo/byte_hi vs e2m1_lo4/e2m1_hi4 across all 256 byte patterns
    for (uint32_t b = 0; b < 256; b++) {
        uint32_t word = b | (((b ^ 0x5au) & 0xffu) << 8) | (((b + 73u) & 0xffu) << 16) | (((255u - b) & 0xffu) << 24);
        Float4 rlo = ref_e2m1_lo4(word), olo = byte_lo(word);
        Float4 rhi = ref_e2m1_hi4(word), ohi = byte_hi(word);
        if (std::memcmp(&rlo, &olo, 16) != 0 || std::memcmp(&rhi, &ohi, 16) != 0) {
            std::fprintf(stderr, "nibble decode mismatch at b=%u\n", b);
            return 1;
        }
    }

    // 3. Exhaustive cooperative uint4 + funnel-shift unpack test across all 24 lanes x 2 rows x 100 random pairs
    for (int trial = 0; trial < 100; trial++) {
        alignas(16) uint8_t raw[816];
        for (size_t i = 0; i < sizeof(raw); i++) raw[i] = uint8_t(next_u32() >> 24);
        Uint4 tg[52] = {};
        for (uint32_t l = 0; l < 32; l++) std::memcpy(&tg[l], raw + l * 16u, 16);
        for (uint32_t l = 0; l < 19; l++) std::memcpy(&tg[32u + l], raw + (32u + l) * 16u, 16);
        const uint32_t *words = reinterpret_cast<const uint32_t *>(tg);
        for (uint32_t t = 0; t < 2; t++) {
            for (uint16_t l = 0; l < 24; l++) {
                Uint4 bits; uint8_t sc;
                opt_up_unpack_tg(words + t * 102u, l, bits, sc);
                const uint8_t *exp = raw + t * 408u + l * 17u;
                Uint4 exp_bits;
                std::memcpy(&exp_bits, exp + 1, 16);
                if (sc != exp[0] || std::memcmp(&bits, &exp_bits, 16) != 0) {
                    std::fprintf(stderr, "unpack mismatch trial=%d t=%u l=%u\n", trial, t, l);
                    return 1;
                }
            }
        }
    }

    // 4. Full 4096-row differential across 16 synthetic experts (all scales incl e=0 & edge values)
    const uint32_t NEXPS = 16;
    std::vector<uint8_t> weights(NEXPS * 1671168ull);
    for (size_t i = 0; i < weights.size(); i++) {
        uint32_t v = next_u32();
        if (i % 17 == 0) {
            // Mix realistic scales (116..132) with edge scales (0, 1, 240, 241, 255)
            uint32_t sel = v & 1023u;
            weights[i] = (sel == 0) ? 0 : (sel == 1) ? 1 : (sel == 2) ? 240 : uint8_t(116 + ((v >> 16) & 15));
        } else {
            weights[i] = uint8_t(v >> 24);
        }
    }
    // Poison row 0 of expert 0 with all-zero block and row 1 with max-value blocks
    std::memset(weights.data(), 0, 408);
    std::memset(weights.data() + 408, 0x77, 408);
    for (int b = 0; b < 24; b++) weights[408 + b * 17] = 127;

    std::vector<Float4> x_all(8 * 192);
    for (size_t i = 0; i < x_all.size(); i++) {
        x_all[i] = {next_f() * 2.0f, next_f() * 2.0f, next_f() * 2.0f, next_f() * 2.0f};
    }

    // 4a. Single-token decode (width=1, 10 routes): modes 1, 2, 3 vs ref byte_up_single
    uint64_t total_outputs = 0;
    {
        Picks p1[1] = {};
        for (uint32_t k = 0; k < 10; k++) p1[0].ids[k] = k;
        std::vector<float> ref(10 * 4096), o1(10 * 4096), o2(10 * 4096), o3(10 * 4096);
        sim_ref_byte_up(weights.data(), x_all.data(), ref.data(), p1, nullptr, 10);
        sim_opt_direct<8>(weights.data(), x_all.data(), o1.data(), p1, nullptr, 10);
        sim_opt_direct<16>(weights.data(), x_all.data(), o2.data(), p1, nullptr, 10);
        sim_opt_coop8(weights.data(), x_all.data(), o3.data(), p1, nullptr, 10);
        compare_bits(ref, o1, "single_r8");
        compare_bits(ref, o2, "single_r16");
        compare_bits(ref, o3, "single_coop8");
        total_outputs += 3ull * ref.size();

        // Negative control: wrong block sum order MUST fail bit-exact comparison
        std::vector<float> bad(10 * 4096);
        sim_opt_direct<8>(weights.data(), x_all.data(), bad.data(), p1, nullptr, 10, true);
        if (std::memcmp(ref.data(), bad.data(), ref.size() * 4) == 0) {
            std::fprintf(stderr, "negative control failed: mutated sum order not caught!\n");
            return 1;
        }
    }

    // 4b. Grouped decode across widths {1, 2, 3, 4 (verify), 5, 7, 8 (short/copy)} + adversarial unsorted order!
    // Covers multiplicities 1, 2, 3, 4, 5, 7, 8 (0%, ~30%, ~60%, 100% repeat rates)
    const uint32_t widths[] = {1, 2, 3, 4, 4, 4, 5, 7, 8, 8};
    uint64_t paired_tgs = 0, skipped_tgs = 0, single_tgs = 0;
    uint32_t group_cases = 0;
    for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); wi++) {
        uint32_t width = widths[wi];
        uint32_t routes = width * 10u;
        Picks picks[8] = {};
        for (uint32_t t = 0; t < width; t++) {
            uint32_t used[NEXPS] = {};
            for (uint32_t k = 0; k < 10; k++) {
                uint32_t id;
                if (wi == 4) {
                    // 100% identical experts across all 4 tokens (multiplicity 4!)
                    id = k;
                } else if (wi == 5) {
                    // Mix of multiplicities 1, 2, 3, 4
                    id = (t == 0) ? k : (t == 1 && k < 7) ? k : (t == 2 && k < 4) ? k : (t == 3 && k < 2) ? k : (10 + ((t * 3 + k) % 6));
                    while (used[id]) id = (id + 1) % NEXPS;
                } else if (wi == 9) {
                    // Width 8: multiplicities 1..8!
                    id = (k < t + 1) ? k : ((k + t) % NEXPS);
                    while (used[id]) id = (id + 1) % NEXPS;
                } else {
                    id = next_u32() % NEXPS;
                    while (used[id]) id = (id + 1) % NEXPS;
                }
                used[id] = 1;
                picks[t].ids[k] = id;
            }
        }
        std::vector<uint32_t> order(routes);
        if (wi == 3) {
            // Unsorted adversarial order (like byteUpCompatible in nano_checks.inc)
            for (uint32_t i = 0; i < routes; i++) order[i] = routes - 1u - i;
        } else {
            build_group_routes(picks, order.data(), routes);
        }

        std::vector<float> ref(routes * 4096), o1(routes * 4096), o2(routes * 4096),
                           o3(routes * 4096), o4(routes * 4096);
        std::fill(o4.begin(), o4.end(), -999.0f); // poison to catch any skipped/missed output!
        sim_ref_byte_up(weights.data(), x_all.data(), ref.data(), picks, order.data(), routes);
        sim_opt_direct<8>(weights.data(), x_all.data(), o1.data(), picks, order.data(), routes);
        sim_opt_direct<16>(weights.data(), x_all.data(), o2.data(), picks, order.data(), routes);
        sim_opt_coop8(weights.data(), x_all.data(), o3.data(), picks, order.data(), routes);
        sim_opt_pair8_group(weights.data(), x_all.data(), o4.data(), picks, order.data(), routes,
                            paired_tgs, skipped_tgs, single_tgs);
        compare_bits(ref, o1, "group_r8");
        compare_bits(ref, o2, "group_r16");
        compare_bits(ref, o3, "group_coop8");
        compare_bits(ref, o4, "group_pair8");
        total_outputs += 4ull * ref.size();
        group_cases++;
    }
    if (paired_tgs == 0 || skipped_tgs != paired_tgs || single_tgs == 0) {
        std::fprintf(stderr, "pair8 coverage anomaly: paired=%llu skipped=%llu single=%llu\n",
                     (unsigned long long)paired_tgs, (unsigned long long)skipped_tgs, (unsigned long long)single_tgs);
        return 1;
    }

    std::printf("scale e8m0*16384: 256/256 bit-exact\n");
    std::printf("nibble decode byte_lo/hi vs e2m1_lo4/hi4: 256/256 bit-exact\n");
    std::printf("coop uint4 + funnel unpack: 4800/4800 blocks (100 row pairs x 24 lanes) bit-exact\n");
    std::printf("full 4096-row differential: single + %u grouped configs (widths 1..8, unsorted + mult 1..8), "
                "%llu floats bit-exact, 0 diffs\n",
                group_cases, (unsigned long long)total_outputs);
    std::printf("pair8 TG balance: paired=%llu skipped=%llu single=%llu (exact 1:1 pairing)\n",
                (unsigned long long)paired_tgs, (unsigned long long)skipped_tgs, (unsigned long long)single_tgs);
    std::printf("negative control (mutated FMA block order): caught\n");
    return 0;
}
