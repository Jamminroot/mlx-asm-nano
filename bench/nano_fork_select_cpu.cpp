// CPU differential, tie-break, tree-topology, verifier-equivalence, and
// synthetic trace generator for bench/nano_fork_select.metal.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

struct MtpTileStat {
    float m1;
    uint32_t id1;
    float m2;
    uint32_t id2;
    float m3;
    uint32_t id3;
    float sum;
    uint32_t pad;
};

static inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static inline float mtp_eff_temp(float temp) { return temp > 0.85f ? temp : 0.85f; }
static inline float mtp_tail_cut(float temp, float logMinP) {
    return (temp > 0.f && std::isfinite(logMinP)) ? (logMinP > -8.f ? logMinP : -8.f) : -8.f;
}
static inline float mtp_band_score(float cdf, float p, float u, float var) {
    float a = cdf - u;
    float b = a + p;
    float band = 0.5f * std::max(0.f, b / std::sqrt(b * b + var) - a / std::sqrt(a * a + var));
    return 0.85f * band + 0.15f * p;
}

// Exact CPU model of mtp_tile_stats (64 tiles x 1024 entries)
static void cpu_tile_stats(const float *z, const uint32_t *ctl, MtpTileStat out[64]) {
    float temp = u2f(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, u2f(ctl[3]));
    for (uint32_t tg = 0; tg < 64; tg++) {
        uint32_t base = tg << 10;
        float m1 = -INFINITY; uint32_t id1 = 65536u;
        for (uint32_t k = 0; k < 1024; k++) {
            float v = z[base + k];
            if (v > m1 || (v == m1 && base + k < id1)) { m1 = v; id1 = base + k; }
        }
        float tsum = 0.f;
        if (std::isfinite(m1)) {
            for (uint32_t k = 0; k < 1024; k++) {
                float d = (z[base + k] - m1) * inv_t;
                if (d >= cut) tsum += std::exp(d);
            }
        }
        float m2 = -INFINITY; uint32_t id2 = 65536u;
        for (uint32_t k = 0; k < 1024; k++) {
            uint32_t idx = base + k;
            if (idx == id1) continue;
            float v = z[idx];
            if (v > m2 || (v == m2 && idx < id2)) { m2 = v; id2 = idx; }
        }
        float m3 = -INFINITY; uint32_t id3 = 65536u;
        for (uint32_t k = 0; k < 1024; k++) {
            uint32_t idx = base + k;
            if (idx == id1 || idx == id2) continue;
            float v = z[idx];
            if (v > m3 || (v == m3 && idx < id3)) { m3 = v; id3 = idx; }
        }
        out[tg] = MtpTileStat{m1, id1, m2, id2, m3, id3, tsum, 0u};
    }
}

static float cpu_tile_cdf_before(const float *z, uint32_t target_id, float g_m1, float inv_t, float cut) {
    uint32_t base = target_id & ~1023u;
    float acc = 0.f;
    for (uint32_t idx = base; idx < target_id; idx++) {
        float d = (z[idx] - g_m1) * inv_t;
        if (d >= cut) acc += std::exp(d);
    }
    return acc;
}

static void cpu_find_u_token(const float *z, uint32_t tg_u, float tile_pref, float target_mass,
                             float g_m1, float inv_t, float cut, float Z,
                             uint32_t fallback_id, float fallback_z, float fallback_cdf,
                             uint32_t &out_id, float &out_z, float &out_cdf, float &out_p) {
    float rem = std::max(0.f, target_mass - tile_pref);
    float running = tile_pref;
    uint32_t base = tg_u << 10;
    for (uint32_t chunk = 0; chunk < 32u; chunk++) {
        float ws[32], zs[32];
        float csum = 0.f;
        for (uint32_t l = 0; l < 32u; l++) {
            uint32_t idx = base + chunk * 32u + l;
            zs[l] = z[idx];
            float d = (zs[l] - g_m1) * inv_t;
            ws[l] = (std::isfinite(g_m1) && d >= cut) ? std::exp(d) : 0.f;
            csum += ws[l];
        }
        if (rem <= csum && csum > 0.f) {
            float inc = 0.f;
            uint32_t hit_l = 32u;
            for (uint32_t l = 0; l < 32u; l++) {
                inc += ws[l];
                if (ws[l] > 0.f && inc >= rem) { hit_l = l; break; }
            }
            if (hit_l >= 32u) {
                for (uint32_t l = 0; l < 32u; l++) if (ws[l] > 0.f) { hit_l = l; break; }
            }
            if (hit_l < 32u) {
                float exc = 0.f;
                for (uint32_t l = 0; l < hit_l; l++) exc += ws[l];
                out_id = base + chunk * 32u + hit_l;
                out_z = zs[hit_l];
                out_cdf = (running + exc) / Z;
                out_p = ws[hit_l] / Z;
                return;
            }
        }
        rem -= csum;
        running += csum;
    }
    out_id = fallback_id;
    out_z = fallback_z;
    out_cdf = fallback_cdf;
    out_p = std::isfinite(g_m1) ? std::exp((fallback_z - g_m1) * inv_t) / Z : 1.f;
}

// Exact CPU model of mtp_fork_sel1
static void cpu_fork_sel1(const MtpTileStat tiles[64], uint32_t next[4],
                          uint32_t p[48], const float *z, const uint32_t *ctl,
                          uint32_t state[32]) {
    float m1 = -INFINITY; uint32_t s0 = 65536u;
    for (uint32_t g = 0; g < 64; g++) {
        if (tiles[g].m1 > m1 || (tiles[g].m1 == m1 && tiles[g].id1 < s0)) {
            m1 = tiles[g].m1; s0 = tiles[g].id1;
        }
    }
    float m2 = -INFINITY; uint32_t s1 = 65536u;
    for (uint32_t g = 0; g < 64; g++) {
        float cm = (tiles[g].id1 == s0) ? tiles[g].m2 : tiles[g].m1;
        uint32_t ci = (tiles[g].id1 == s0) ? tiles[g].id2 : tiles[g].id1;
        if (cm > m2 || (cm == m2 && ci < s1)) { m2 = cm; s1 = ci; }
    }
    float m3 = -INFINITY; uint32_t s2 = 65536u;
    for (uint32_t g = 0; g < 64; g++) {
        float cm; uint32_t ci;
        if (tiles[g].id1 == s0 || tiles[g].id1 == s1) {
            if (tiles[g].id2 == s0 || tiles[g].id2 == s1) { cm = tiles[g].m3; ci = tiles[g].id3; }
            else { cm = tiles[g].m2; ci = tiles[g].id2; }
        } else { cm = tiles[g].m1; ci = tiles[g].id1; }
        if (cm > m3 || (cm == m3 && ci < s2)) { m3 = cm; s2 = ci; }
    }

    float temp = u2f(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, u2f(ctl[3]));
    float w[64], pref[64];
    float Z1 = 0.f;
    for (uint32_t g = 0; g < 64; g++) {
        float d = std::isfinite(m1) ? (tiles[g].m1 - m1) * inv_t : -INFINITY;
        w[g] = (d >= cut) ? tiles[g].sum * std::exp(d) : 0.f;
        pref[g] = Z1;
        Z1 += w[g];
    }
    if (Z1 < 1.f) Z1 = 1.f;

    float cdf0 = (pref[s0 >> 10] + cpu_tile_cdf_before(z, s0, m1, inv_t, cut)) / Z1;
    float cdf1 = (pref[s1 >> 10] + cpu_tile_cdf_before(z, s1, m1, inv_t, cut)) / Z1;

    float u0 = u2f(ctl[4u + ctl[0]]);
    float target_mass = std::min(1.f, std::max(0.f, u0)) * Z1;
    uint32_t tg_u = 64u;
    for (uint32_t g = 0; g < 64; g++) {
        if (w[g] > 0.f && pref[g] + w[g] >= target_mass) { tg_u = g; break; }
    }
    if (tg_u >= 64u) tg_u = s0 >> 10;
    uint32_t s_u; float z_su, cdf_su, p_su;
    cpu_find_u_token(z, tg_u, pref[tg_u], target_mass, m1, inv_t, cut, Z1,
                     s0, m1, cdf0, s_u, z_su, cdf_su, p_su);

    float p1_s0 = std::isfinite(m1) ? (1.f / Z1) : 1.f;
    float d_s1 = std::isfinite(m1) ? (m2 - m1) * inv_t : -INFINITY;
    float p1_s1 = (d_s1 >= cut) ? std::exp(d_s1) / Z1 : 0.f;

    next[2] = s0; next[3] = next[1] + 1u;
    p[2] = s0; p[6] = s1;

    state[0] = s0; state[1] = f2u(m1); state[2] = s1; state[3] = f2u(m2);
    state[4] = s2; state[5] = f2u(m3); state[6] = s_u; state[7] = f2u(z_su);
    state[8] = f2u(Z1); state[9] = f2u(p1_s0); state[10] = f2u(p1_s1);
    state[11] = f2u(cdf0); state[12] = f2u(cdf1); state[13] = f2u(cdf_su);
    state[14] = f2u(p_su); state[15] = f2u(u0);
}

// Exact CPU model of mtp_fork_sel2
static void cpu_fork_sel2(const MtpTileStat tiles[64], uint32_t p[48], const float *z,
                          const uint32_t *ctl, uint32_t state[32], uint32_t mode) {
    float m1 = -INFINITY; uint32_t c0 = 65536u;
    for (uint32_t g = 0; g < 64; g++) {
        if (tiles[g].m1 > m1 || (tiles[g].m1 == m1 && tiles[g].id1 < c0)) {
            m1 = tiles[g].m1; c0 = tiles[g].id1;
        }
    }
    float m2 = -INFINITY; uint32_t c1 = 65536u;
    for (uint32_t g = 0; g < 64; g++) {
        float cm = (tiles[g].id1 == c0) ? tiles[g].m2 : tiles[g].m1;
        uint32_t ci = (tiles[g].id1 == c0) ? tiles[g].id2 : tiles[g].id1;
        if (cm > m2 || (cm == m2 && ci < c1)) { m2 = cm; c1 = ci; }
    }

    float temp = u2f(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, u2f(ctl[3]));
    float w[64], pref[64];
    float Z2 = 0.f;
    for (uint32_t g = 0; g < 64; g++) {
        float d = std::isfinite(m1) ? (tiles[g].m1 - m1) * inv_t : -INFINITY;
        w[g] = (d >= cut) ? tiles[g].sum * std::exp(d) : 0.f;
        pref[g] = Z2;
        Z2 += w[g];
    }
    if (Z2 < 1.f) Z2 = 1.f;

    float cdf0 = (pref[c0 >> 10] + cpu_tile_cdf_before(z, c0, m1, inv_t, cut)) / Z2;
    float cdf1 = (pref[c1 >> 10] + cpu_tile_cdf_before(z, c1, m1, inv_t, cut)) / Z2;

    float u1 = u2f(ctl[4u + ctl[0] + 1u]);
    float target_mass = std::min(1.f, std::max(0.f, u1)) * Z2;
    uint32_t tg_u = 64u;
    for (uint32_t g = 0; g < 64; g++) {
        if (w[g] > 0.f && pref[g] + w[g] >= target_mass) { tg_u = g; break; }
    }
    if (tg_u >= 64u) tg_u = c0 >> 10;
    uint32_t c_u; float z_cu, cdf_cu, p_cu;
    cpu_find_u_token(z, tg_u, pref[tg_u], target_mass, m1, inv_t, cut, Z2,
                     c0, m1, cdf0, c_u, z_cu, cdf_cu, p_cu);

    float p2_c0 = std::isfinite(m1) ? (1.f / Z2) : 1.f;
    float d_c1 = std::isfinite(m1) ? (m2 - m1) * inv_t : -INFINITY;
    float p2_c1 = (d_c1 >= cut) ? std::exp(d_c1) / Z2 : 0.f;

    uint32_t s0 = state[0], s1 = state[2], s_u = state[6];
    float p1_s0 = u2f(state[9]), p1_s1 = u2f(state[10]);
    float cdf1_s0 = u2f(state[11]), cdf1_s1 = u2f(state[12]);
    float cdf1_su = u2f(state[13]), p1_su = u2f(state[14]), u0 = u2f(state[15]);

    uint32_t node3 = s1, parent3 = 0u;
    if (mode == 1u || mode == 2u || (mode == 3u && temp <= 0.f)) {
        float beta = (mode == 2u) ? 0.65f : 0.85f;
        if (beta * p1_s0 * p2_c1 > p1_s1) { node3 = c1; parent3 = 1u; }
    } else if (mode == 3u) {
        float q1_s0 = mtp_band_score(cdf1_s0, p1_s0, u0, 0.015f);
        float q1_s1 = mtp_band_score(cdf1_s1, p1_s1, u0, 0.015f);
        uint32_t d1_alt = s1; float score1 = q1_s1;
        if (s_u != s0 && s_u != s1) {
            float q1_su = mtp_band_score(cdf1_su, p1_su, u0, 0.015f);
            if (q1_su > score1) { d1_alt = s_u; score1 = q1_su; }
        }
        float q2_c1 = mtp_band_score(cdf1, p2_c1, u1, 0.025f);
        uint32_t d2_alt = c1; float score2_raw = q2_c1;
        if (c_u != c0 && c_u != c1) {
            float q2_cu = mtp_band_score(cdf_cu, p_cu, u1, 0.025f);
            if (q2_cu > score2_raw) { d2_alt = c_u; score2_raw = q2_cu; }
        }
        if (0.85f * q1_s0 * score2_raw > score1) { node3 = d2_alt; parent3 = 1u; }
        else { node3 = d1_alt; parent3 = 0u; }
    }

    p[4] = c0;
    p[6] = node3;
    if (parent3) {
        p[38] = 1u; p[39] = 2u; p[46] = (1u << 2) | (3u << 4); p[47] = 0u;
    } else {
        p[38] = 0u; p[39] = 1u; p[46] = 3u << 2; p[47] = 0u;
    }
    state[16] = c0; state[17] = f2u(m1); state[18] = c1; state[19] = f2u(m2);
    state[20] = c_u; state[21] = f2u(z_cu); state[22] = f2u(Z2); state[23] = f2u(p2_c0);
    state[24] = f2u(p2_c1); state[25] = f2u(cdf0); state[26] = f2u(cdf1);
    state[27] = f2u(cdf_cu); state[28] = f2u(p_cu); state[29] = f2u(u1);
    state[30] = node3; state[31] = parent3;
}

// Brute-force O(65536) independent oracle
static void brute_top3(const float *z, uint32_t &i1, float &m1, uint32_t &i2, float &m2, uint32_t &i3, float &m3) {
    m1 = -INFINITY; i1 = 65536u;
    for (uint32_t j = 0; j < 65536; j++)
        if (z[j] > m1 || (z[j] == m1 && j < i1)) { m1 = z[j]; i1 = j; }
    m2 = -INFINITY; i2 = 65536u;
    for (uint32_t j = 0; j < 65536; j++)
        if (j != i1 && (z[j] > m2 || (z[j] == m2 && j < i2))) { m2 = z[j]; i2 = j; }
    m3 = -INFINITY; i3 = 65536u;
    for (uint32_t j = 0; j < 65536; j++)
        if (j != i1 && j != i2 && (z[j] > m3 || (z[j] == m3 && j < i3))) { m3 = z[j]; i3 = j; }
}

// Exact simulation of tree_accept + tree_state + tree_cache + mtp_gather from nano_draft.metal & nano_mtp.metal
static void verify_tree_accept_equivalence(const uint32_t p[48], uint32_t pos, uint32_t eos,
                                           uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    // Expected tokens for sequential target given row outputs (t0, t1, t2, t3):
    // Row 0 -> pos+1 = t0
    // If t0 == p[1].x (s0): Row 1 -> pos+2 = t1
    //   If t1 == p[2].x (c0): Row 2 -> pos+3 = t2
    //   Else if parent3==1 && t1 == p[3].x: Row 3 -> pos+3 = t3
    // Else if parent3==0 && t0 == p[3].x: Row 3 -> pos+2 = t3
    uint32_t ctl[48] = {};
    ctl[1] = eos;
    ctl[32] = t0; ctl[33] = t1; ctl[34] = t2; ctl[35] = t3;

    // Run exact tree_accept from src/metal/nano_draft.metal:246-261
    uint32_t node = 0, n = 0;
    for (uint32_t d = 0; d < 4; d++) {
        uint32_t tok = ctl[32 + node];
        ctl[20 + n++] = node;
        if (!ctl[26]) {
            ctl[12 + ctl[0]] = tok;
            ctl[0]++;
            if (tok == ctl[1]) ctl[26] = 1;
        }
        uint32_t child = 4;
        for (uint32_t i = node + 1; i < 4; i++) {
            if (p[32 + 2 * i] == node && p[2 * i] == tok) child = i;
        }
        if (child == 4 || ctl[26]) break;
        node = child;
        if (node != d + 1) ctl[25]++;
    }
    ctl[24] = n;

    // Verify exact KV/state/gather invariants
    assert(ctl[0] == ctl[24] && ctl[0] >= 1 && ctl[0] <= 3);
    assert(ctl[20] == 0);
    // Check ancestor chain matches p[20+row] and p[16+row]
    uint32_t last_node = ctl[20 + n - 1];
    assert(p[33 + 2 * last_node] == n - 1);
    uint32_t anc = p[40 + 2 * last_node];
    for (uint32_t d = 0; d < n; d++) {
        assert(((anc >> (2 * d)) & 3u) == ctl[20 + d]);
    }
    // Check emitted tokens match sequential decoding
    assert(ctl[12] == t0);
    uint32_t parent3 = p[38];
    if (t0 == eos) {
        assert(n == 1 && ctl[25] == 0);
    } else if (t0 == p[2]) {
        assert(n >= 2 && ctl[21] == 1 && ctl[13] == t1);
        if (t1 == eos) {
            assert(n == 2 && ctl[25] == 0);
        } else if (t1 == p[4]) {
            assert(n == 3 && ctl[22] == 2 && ctl[14] == t2 && ctl[25] == 0);
        } else if (parent3 == 1u && t1 == p[6]) {
            assert(n == 3 && ctl[22] == 3 && ctl[14] == t3 && ctl[25] == 1);
        } else {
            assert(n == 2 && ctl[25] == 0);
        }
    } else if (parent3 == 0u && t0 == p[6]) {
        assert(n == 2 && ctl[21] == 3 && ctl[13] == t3 && ctl[25] == 1);
    } else {
        assert(n == 1 && ctl[25] == 0);
    }
    // Verify tree_state relocation slot (src = ctl[19+n] + 1)
    uint32_t src_slot = (pos + ctl[19 + n] + 1) & 7u;
    uint32_t dst_slot = (pos + n) & 7u;
    assert(src_slot == ((pos + last_node + 1) & 7u));
    (void)dst_slot;
}

static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static uint32_t next_u32(void) {
    uint64_t x = rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static float next_f01(void) { return (float)(next_u32() >> 8) * (1.f / 16777216.f); }

static void init_params(uint32_t p[48], uint32_t pos, uint32_t root_tok) {
    std::memset(p, 0, 48 * sizeof(uint32_t));
    p[0] = root_tok;
    uint32_t anc = 0;
    for (uint32_t d = 0; d < 4; d++) {
        p[2 * d + 1] = pos + d;
        p[32 + 2 * d] = d ? d - 1 : 0;
        p[33 + 2 * d] = d;
        anc |= d << (2 * d);
        p[40 + 2 * d] = anc;
        p[41 + 2 * d] = 0;
    }
    p[38] = 0; p[39] = 1; p[46] = 3u << 2;
}

int main(int argc, char **argv) {
    const char *trace_out_path = (argc >= 2) ? argv[1] : nullptr;

    std::vector<float> z1(65536), z2(65536);
    MtpTileStat ts1[64], ts2[64];

    // 1. Edge cases: all-zero, all-equal, all--INF, planted ties across tile boundaries
    const int edge_cases = 8;
    for (int ec = 0; ec < edge_cases; ec++) {
        if (ec == 0) {
            std::fill(z1.begin(), z1.end(), 0.f);
            std::fill(z2.begin(), z2.end(), 0.f);
        } else if (ec == 1) {
            std::fill(z1.begin(), z1.end(), -INFINITY);
            std::fill(z2.begin(), z2.end(), -INFINITY);
        } else if (ec == 2) {
            std::fill(z1.begin(), z1.end(), -10.f);
            z1[1023] = 5.f; z1[1024] = 5.f; z1[65535] = 5.f;
            std::fill(z2.begin(), z2.end(), -10.f);
            z2[2047] = 3.f; z2[2048] = 3.f; z2[65534] = 3.f;
        } else if (ec == 3) {
            // Very confident step 1, ambiguous step 2 -> mode 1/2 MUST pick c1 (parent=1)
            std::fill(z1.begin(), z1.end(), -20.f);
            z1[100] = 10.f; z1[200] = 2.f; z1[300] = 1.f;
            std::fill(z2.begin(), z2.end(), -20.f);
            z2[500] = 5.f; z2[600] = 4.9f; z2[700] = 1.f;
        } else if (ec == 4) {
            // Ambiguous step 1, very confident step 2 -> mode 1/2 MUST keep s1 (parent=0)
            std::fill(z1.begin(), z1.end(), -20.f);
            z1[100] = 5.f; z1[200] = 4.9f; z1[300] = 1.f;
            std::fill(z2.begin(), z2.end(), -20.f);
            z2[500] = 10.f; z2[600] = 2.f; z2[700] = 1.f;
        } else if (ec == 5) {
            // Top-3 all in same tile with ties
            std::fill(z1.begin(), z1.end(), -50.f);
            z1[4096] = 8.f; z1[4097] = 8.f; z1[4098] = 8.f; z1[4099] = 8.f;
            std::fill(z2.begin(), z2.end(), -50.f);
            z2[8192] = 7.f; z2[8193] = 7.f; z2[8194] = 7.f;
        } else if (ec == 6) {
            // Extreme u0=0.0, u1=1.0
            std::fill(z1.begin(), z1.end(), -30.f);
            z1[10] = 4.f; z1[20000] = 3.5f; z1[50000] = 3.2f;
            std::fill(z2.begin(), z2.end(), -30.f);
            z2[5] = 4.f; z2[30000] = 3.6f; z2[60000] = 3.1f;
        } else {
            // Greedy T=0 with confident step 1, ambiguous step 2 -> mode 3 falls back to mode 1
            std::fill(z1.begin(), z1.end(), -20.f);
            z1[11] = 10.f; z1[22] = 2.f;
            std::fill(z2.begin(), z2.end(), -20.f);
            z2[33] = 5.f; z2[44] = 4.8f;
        }

        uint32_t ctl[48] = {};
        float temp = (ec == 7) ? 0.f : 1.f;
        ctl[2] = f2u(temp);
        ctl[3] = f2u(std::log(0.01f));
        ctl[4] = f2u(ec == 6 ? 0.f : 0.37f);
        ctl[5] = f2u(ec == 6 ? 1.f : 0.83f);
        uint32_t ctl_orig[48];
        std::memcpy(ctl_orig, ctl, sizeof(ctl));

        uint32_t b1, b2, b3, c1_b, c2_b, c3_b;
        float bm1, bm2, bm3, cm1, cm2, cm3;
        brute_top3(z1.data(), b1, bm1, b2, bm2, b3, bm3);
        brute_top3(z2.data(), c1_b, cm1, c2_b, cm2, c3_b, cm3);

        for (uint32_t mode = 0; mode <= 3; mode++) {
            uint32_t p[48], next[4] = {99, 100, 0, 0}, state[32] = {};
            init_params(p, 101, 42);
            cpu_tile_stats(z1.data(), ctl, ts1);
            cpu_fork_sel1(ts1, next, p, z1.data(), ctl, state);
            cpu_tile_stats(z2.data(), ctl, ts2);
            cpu_fork_sel2(ts2, p, z2.data(), ctl, state, mode);

            // ctl must be untouched
            assert(std::memcmp(ctl, ctl_orig, sizeof(ctl)) == 0);
            // s0, s1, s2, c0, c1 exact vs brute-force oracle
            assert(state[0] == b1 && state[2] == b2 && state[4] == b3);
            assert(state[16] == c1_b && state[18] == c2_b);
            assert(p[2] == b1 && p[4] == c1_b && next[2] == b1 && next[3] == 101);
            assert(p[6] < 65536u);
            if (mode == 0) {
                assert(p[6] == b2 && p[38] == 0u && p[39] == 1u && p[46] == (3u << 2));
            }
            if (ec == 3 && (mode == 1 || mode == 2)) {
                assert(p[6] == 600 && p[38] == 1u && p[39] == 2u && p[46] == ((1u << 2) | (3u << 4)));
            }
            if (ec == 4 && (mode == 1 || mode == 2)) {
                assert(p[6] == 200 && p[38] == 0u && p[39] == 1u && p[46] == (3u << 2));
            }
            if (ec == 7 && mode == 3) {
                // T==0 fallback to mode 1
                assert(p[6] == 44 && p[38] == 1u && p[39] == 2u);
            }
            if (p[38] == 0u) {
                assert(p[39] == 1u && p[46] == (3u << 2) && p[6] != b1);
            } else {
                assert(p[38] == 1u && p[39] == 2u && p[46] == ((1u << 2) | (3u << 4)) && p[6] != c1_b);
            }
            // Test tree_accept equivalence on every outcome combination
            uint32_t probes[5] = {b1, b2, p[6], 99999u, 2u};
            for (int a = 0; a < 5; a++) {
                uint32_t probes2[5] = {c1_b, c2_b, p[6], 88888u, 2u};
                for (int b = 0; b < 5; b++) {
                    verify_tree_accept_equivalence(p, 101, 2u, probes[a], probes2[b], 777u, 666u);
                }
            }
        }
    }

    // 2. Randomized 500-case differential test (sparse peaked + dense flat + ties + mixed temps/min_p)
    const float temps[] = {0.f, 0.5f, 0.73f, 1.0f, 1.4f};
    const float minps[] = {0.f, 0.01f, 0.05f, 0.10f};
    uint32_t switches[4] = {};
    uint32_t u_picks_d1 = 0, u_picks_d2 = 0;

    for (int tc = 0; tc < 500; tc++) {
        // Fill background noise + 1..16 sharp peaks to mimic real INT8 short head
        float bg = -12.f + 4.f * next_f01();
        for (uint32_t j = 0; j < 65536; j++) {
            z1[j] = bg + (float)(int32_t)(next_u32() & 255u) * 0.02f;
            z2[j] = bg + (float)(int32_t)(next_u32() & 255u) * 0.02f;
        }
        int npeaks = 2 + (next_u32() % 12);
        for (int k = 0; k < npeaks; k++) {
            z1[next_u32() & 65535u] = 2.f + 10.f * next_f01();
            z2[next_u32() & 65535u] = 2.f + 10.f * next_f01();
        }
        // Inject occasional exact ties
        if (tc % 7 == 0) {
            uint32_t a = next_u32() & 65535u, b = next_u32() & 65535u;
            z1[b] = z1[a] = 15.f;
        }

        uint32_t ctl[48] = {};
        float temp = temps[tc % 5];
        float mp = minps[(tc / 5) % 4];
        ctl[2] = f2u(temp);
        ctl[3] = f2u(mp > 0.f ? std::log(mp) : -INFINITY);
        ctl[4] = f2u(next_f01());
        ctl[5] = f2u(next_f01());

        uint32_t b1, b2, b3, c1_b, c2_b, c3_b;
        float bm1, bm2, bm3, cm1, cm2, cm3;
        brute_top3(z1.data(), b1, bm1, b2, bm2, b3, bm3);
        brute_top3(z2.data(), c1_b, cm1, c2_b, cm2, c3_b, cm3);

        cpu_tile_stats(z1.data(), ctl, ts1);
        cpu_tile_stats(z2.data(), ctl, ts2);

        for (uint32_t mode = 0; mode <= 3; mode++) {
            uint32_t p[48], next[4] = {10, 50, 0, 0}, state[32] = {};
            init_params(p, 51, 10);
            cpu_fork_sel1(ts1, next, p, z1.data(), ctl, state);
            cpu_fork_sel2(ts2, p, z2.data(), ctl, state, mode);

            assert(state[0] == b1 && state[2] == b2 && state[4] == b3);
            assert(state[16] == c1_b && state[18] == c2_b);
            assert(p[2] == b1 && p[4] == c1_b);
            assert(p[6] < 65536u);
            assert(u2f(state[8]) >= 1.f && u2f(state[22]) >= 1.f);
            assert(u2f(state[11]) >= 0.f && u2f(state[11]) <= 1.001f);
            assert(u2f(state[25]) >= 0.f && u2f(state[25]) <= 1.001f);

            if (p[38] == 1u) {
                assert(p[39] == 2u && p[46] == ((1u << 2) | (3u << 4)) && p[6] != c1_b);
                switches[mode]++;
                if (mode == 3 && p[6] != c2_b) u_picks_d2++;
            } else {
                assert(p[38] == 0u && p[39] == 1u && p[46] == (3u << 2) && p[6] != b1);
                if (mode == 3 && p[6] != b2) u_picks_d1++;
            }

            verify_tree_accept_equivalence(p, 51, 2u, b1, p[6], 123u, 456u);
            verify_tree_accept_equivalence(p, 51, 2u, p[6], c1_b, 123u, 456u);
        }
    }
    assert(switches[0] == 0);
    assert(switches[1] > 0 && switches[2] > 0 && switches[1] >= switches[2]);
    assert(switches[3] > 0);
    printf("CPU differential + tie-breaks + tree_accept equivalence (508 cases x 4 modes): OK\n");
    printf("  depth-2 switches / 500 random cases: mode0=%u mode1=%u mode2=%u mode3=%u (u-alt d1=%u d2=%u)\n",
           switches[0], switches[1], switches[2], switches[3], u_picks_d1, u_picks_d2);

    // 3. Emit a calibrated synthetic fork_trace (1000 cycles) if requested to test eval.py trace
    if (trace_out_path) {
        FILE *fp = std::fopen(trace_out_path, "w");
        assert(fp != nullptr);
        for (int cyc = 0; cyc < 1000; cyc++) {
            // Bimodal confidence: 38% confident step 1, 62% ambiguous step 1; independent step 2
            int conf1 = (next_f01() < 0.38f);
            int conf2 = (next_f01() < 0.35f);
            std::fill(z1.begin(), z1.end(), -15.f);
            std::fill(z2.begin(), z2.end(), -15.f);

            // Plant 8 candidate tokens for step 1 & step 2
            uint32_t ids1[8], ids2[8];
            for (int k = 0; k < 8; k++) {
                ids1[k] = (next_u32() & 65535u);
                ids2[k] = (next_u32() & 65535u);
            }
            // Ensure distinct
            for (int k = 0; k < 8; k++) {
                ids1[k] = (ids1[k] & ~7u) | (uint32_t)k;
                ids2[k] = (ids2[k] & ~7u) | (uint32_t)k;
            }
            z1[ids1[0]] = conf1 ? 9.5f : 5.2f;
            z1[ids1[1]] = conf1 ? 6.2f : 4.6f;
            z1[ids1[2]] = conf1 ? 5.1f : 4.1f;
            for (int k = 3; k < 8; k++) z1[ids1[k]] = (conf1 ? 3.5f : 3.4f) - 0.3f * k;

            z2[ids2[0]] = conf2 ? 9.2f : 5.0f;
            z2[ids2[1]] = conf2 ? 6.0f : 4.5f;
            z2[ids2[2]] = conf2 ? 5.0f : 4.0f;
            for (int k = 3; k < 8; k++) z2[ids2[k]] = (conf2 ? 3.3f : 3.3f) - 0.3f * k;

            uint32_t ctl[48] = {};
            ctl[2] = f2u(1.f);
            ctl[3] = f2u(std::log(0.01f));
            float u0 = next_f01(), u1 = next_f01();
            ctl[4] = f2u(u0);
            ctl[5] = f2u(u1);

            uint32_t p[48], next[4] = {10, (uint32_t)(100 + cyc), 0, 0}, state[32] = {};
            init_params(p, 101 + cyc, 10);
            cpu_tile_stats(z1.data(), ctl, ts1);
            cpu_fork_sel1(ts1, next, p, z1.data(), ctl, state);
            cpu_tile_stats(z2.data(), ctl, ts2);
            cpu_fork_sel2(ts2, p, z2.data(), ctl, state, 0u); // baseline mode 0 trace

            // Sample target t0, t1 from slightly perturbed target logits (sigma=0.75 step1, 1.0 step2)
            auto sample_perturbed = [&](const std::vector<float> &z, const uint32_t cands[8], float u, float noise) {
                uint32_t sorted[8];
                std::memcpy(sorted, cands, 8 * sizeof(uint32_t));
                std::sort(sorted, sorted + 8);
                float w[8], m = -INFINITY;
                for (int k = 0; k < 8; k++) {
                    // Box-Muller-like noise from two uniforms
                    float n = (next_f01() + next_f01() + next_f01() - 1.5f) * noise;
                    w[k] = z[sorted[k]] + n;
                    if (w[k] > m) m = w[k];
                }
                float sum = 0.f;
                for (int k = 0; k < 8; k++) { w[k] = std::exp(w[k] - m); sum += w[k]; }
                float rem = u * sum;
                for (int k = 0; k < 8; k++) { rem -= w[k]; if (rem <= 0.f) return sorted[k]; }
                return sorted[7];
            };
            uint32_t t0 = sample_perturbed(z1, ids1, u0, 1.2f);
            uint32_t t1 = sample_perturbed(z2, ids2, u1, 1.5f);
            uint32_t cnt = 1u;
            if (t0 == state[0]) cnt = (t1 == state[16]) ? 3u : 2u;
            else if (t0 == state[2]) cnt = 2u;

            std::fprintf(fp,
                "fork_trace %u %.4f %.4f %u %u %u %u %u %u %u "
                "%u %.4f %u %.4f %u %.4f %u %.4f %.4f %.5f %.5f %.5f %.6f "
                "%u %.4f %u %.4f %u %.4f %.4f %.5f %.5f %.5f %.6f\n",
                101u + (uint32_t)cyc, 1.f, std::log(0.01f), cnt, t0, t1, 777u, 888u, state[30], state[31],
                state[0], u2f(state[1]), state[2], u2f(state[3]), state[4], u2f(state[5]),
                state[6], u2f(state[7]), u2f(state[8]), u2f(state[11]), u2f(state[12]), u2f(state[13]), u2f(state[15]),
                state[16], u2f(state[17]), state[18], u2f(state[19]), state[20], u2f(state[21]),
                u2f(state[22]), u2f(state[25]), u2f(state[26]), u2f(state[27]), u2f(state[29]));
        }
        std::fclose(fp);
        printf("Synthetic fork_trace written: %s (1000 cycles)\n", trace_out_path);
    }
    return 0;
}
