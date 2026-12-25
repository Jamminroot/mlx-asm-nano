// Exhaustive CPU differential, incremental high-ID collector, BF16 dot,
// tie-break, CDF mode 0..3, and tree_accept/state/cache/gather verifier
// for bench/nano_fork_high.{metal,inc} on top of cf606de.
#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
static inline float bf16_to_f32(uint16_t b) { return u2f((uint32_t)b << 16); }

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

// ---------- 1. Incremental high-ID collector (exact mirror of nano_fork_high.inc) ----------
struct HighCollector {
    unsigned cap = 0;
    unsigned count = 0;
    unsigned lastPos = UINT_MAX;
    uint32_t lastTok = 0;
    uint32_t sorted[256] = {};
    unsigned recency[256] = {};
    uint16_t seenGen[196608] = {};
    uint16_t gen = 0;
    uint32_t gpuBuf[257] = {};

    void reset(unsigned newCap) {
        cap = newCap;
        count = 0;
        lastPos = UINT_MAX;
        lastTok = 0;
        gpuBuf[0] = 0;
    }

    void publish() {
        gpuBuf[0] = count;
        if (count) std::memcpy(gpuBuf + 1, sorted, count * sizeof(uint32_t));
    }

    void update(const int *tokens, unsigned pos) {
        if (!cap) return;
        bool needRebuild = (lastPos == UINT_MAX || pos < lastPos ||
                            (uint32_t)tokens[lastPos] != lastTok);
        if (needRebuild) {
            if (++gen == 0) {
                std::memset(seenGen, 0, sizeof seenGen);
                gen = 1;
            }
            uint16_t g = gen;
            unsigned cnt = 0;
            for (unsigned k = pos + 1; k-- > 0;) {
                uint32_t id = (uint32_t)tokens[k];
                if (id < 65536u || id >= 262144u) continue;
                uint32_t hi = id - 65536u;
                if (seenGen[hi] == g) continue;
                seenGen[hi] = g;
                unsigned at = cnt;
                while (at > 0 && sorted[at - 1] > id) {
                    sorted[at] = sorted[at - 1];
                    recency[at] = recency[at - 1];
                    at--;
                }
                sorted[at] = id;
                recency[at] = k;
                if (++cnt == cap) break;
            }
            count = cnt;
            lastPos = pos;
            lastTok = (uint32_t)tokens[pos];
            publish();
            return;
        }
        if (pos == lastPos) return;
        bool dirty = false;
        for (unsigned k = lastPos + 1; k <= pos; k++) {
            uint32_t id = (uint32_t)tokens[k];
            if (id < 65536u || id >= 262144u) continue;
            unsigned lo = 0, hi = count;
            while (lo < hi) {
                unsigned mid = (lo + hi) >> 1;
                if (sorted[mid] < id) lo = mid + 1;
                else hi = mid;
            }
            if (lo < count && sorted[lo] == id) {
                recency[lo] = k;
                continue;
            }
            if (count < cap) {
                for (unsigned j = count; j > lo; j--) {
                    sorted[j] = sorted[j - 1];
                    recency[j] = recency[j - 1];
                }
                sorted[lo] = id;
                recency[lo] = k;
                count++;
                dirty = true;
            } else {
                unsigned ev = 0;
                for (unsigned j = 1; j < count; j++)
                    if (recency[j] < recency[ev]) ev = j;
                if (lo > ev) {
                    unsigned dst = lo - 1;
                    for (unsigned j = ev; j < dst; j++) {
                        sorted[j] = sorted[j + 1];
                        recency[j] = recency[j + 1];
                    }
                    sorted[dst] = id;
                    recency[dst] = k;
                } else {
                    for (unsigned j = ev; j > lo; j--) {
                        sorted[j] = sorted[j - 1];
                        recency[j] = recency[j - 1];
                    }
                    sorted[lo] = id;
                    recency[lo] = k;
                }
                dirty = true;
            }
        }
        lastPos = pos;
        lastTok = (uint32_t)tokens[pos];
        if (dirty) publish();
    }
};

// Brute-force backwards scan reference for collector verification
static std::vector<uint32_t> brute_collect_high(const int *tokens, unsigned pos, unsigned cap) {
    std::vector<uint32_t> out;
    if (!cap) return out;
    std::vector<uint8_t> seen(196608, 0);
    for (unsigned k = pos + 1; k-- > 0;) {
        uint32_t id = (uint32_t)tokens[k];
        if (id < 65536u || id >= 262144u) continue;
        if (seen[id - 65536u]) continue;
        seen[id - 65536u] = 1;
        out.push_back(id);
        if (out.size() == cap) break;
    }
    std::sort(out.begin(), out.end());
    return out;
}

// ---------- 2. Exact CPU model of mtp_tile_stats + mtp_high_scores + mtp_fork_high1/2 ----------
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

static void cpu_high_top3(const uint32_t *highIds, const float *highScores, uint32_t M,
                          float &hm1, uint32_t &hid1,
                          float &hm2, uint32_t &hid2,
                          float &hm3, uint32_t &hid3) {
    hm1 = -INFINITY; hid1 = 262144u;
    for (uint32_t k = 0; k < M; k++) {
        float v = highScores[k]; uint32_t id = highIds[1u + k];
        if (v > hm1 || (v == hm1 && id < hid1)) { hm1 = v; hid1 = id; }
    }
    hm2 = -INFINITY; hid2 = 262144u;
    for (uint32_t k = 0; k < M; k++) {
        uint32_t id = highIds[1u + k];
        if (id == hid1) continue;
        float v = highScores[k];
        if (v > hm2 || (v == hm2 && id < hid2)) { hm2 = v; hid2 = id; }
    }
    hm3 = -INFINITY; hid3 = 262144u;
    for (uint32_t k = 0; k < M; k++) {
        uint32_t id = highIds[1u + k];
        if (id == hid1 || id == hid2) continue;
        float v = highScores[k];
        if (v > hm3 || (v == hm3 && id < hid3)) { hm3 = v; hid3 = id; }
    }
}

static float cpu_tile_cdf_before(const float *z, uint32_t target_id, float g_m1, float inv_t, float cut) {
    uint32_t base = target_id & ~1023u;
    float acc = 0.f;
    if (std::isfinite(g_m1)) {
        for (uint32_t idx = base; idx < target_id; idx++) {
            float d = (z[idx] - g_m1) * inv_t;
            if (d >= cut) acc += std::exp(d);
        }
    }
    return acc;
}

static float cpu_high_cdf_before(const uint32_t *highIds, const float *highScores, uint32_t M,
                                 uint32_t target_id, float g_m1, float inv_t, float cut) {
    float acc = 0.f;
    if (std::isfinite(g_m1)) {
        for (uint32_t k = 0; k < M; k++) {
            if (highIds[1u + k] < target_id) {
                float d = (highScores[k] - g_m1) * inv_t;
                if (d >= cut) acc += std::exp(d);
            }
        }
    }
    return acc;
}

static void cpu_find_u_low(const float *z, uint32_t tg_u, float tile_pref, float target_mass,
                           float g_m1, float inv_t, float cut, float Z,
                           uint32_t fallback_id, float fallback_z, float fallback_cdf,
                           uint32_t &out_id, float &out_z, float &out_cdf, float &out_p) {
    float rem = std::max(0.f, target_mass - tile_pref);
    float running = tile_pref;
    uint32_t base = tg_u << 10;
    for (uint32_t chunk = 0; chunk < 32u; chunk++) {
        float ws[32], zs[32], csum = 0.f;
        for (uint32_t l = 0; l < 32u; l++) {
            uint32_t idx = base + chunk * 32u + l;
            zs[l] = z[idx];
            float d = (zs[l] - g_m1) * inv_t;
            ws[l] = (std::isfinite(g_m1) && d >= cut) ? std::exp(d) : 0.f;
            csum += ws[l];
        }
        if (rem <= csum && csum > 0.f) {
            float inc = 0.f; uint32_t hit_l = 32u;
            for (uint32_t l = 0; l < 32u; l++) {
                inc += ws[l];
                if (ws[l] > 0.f && inc >= rem) { hit_l = l; break; }
            }
            if (hit_l >= 32u) for (uint32_t l = 0; l < 32u; l++) if (ws[l] > 0.f) { hit_l = l; break; }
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
    out_id = fallback_id; out_z = fallback_z; out_cdf = fallback_cdf;
    out_p = std::isfinite(g_m1) ? std::exp((fallback_z - g_m1) * inv_t) / Z : 1.f;
}

static void cpu_find_u_high(const uint32_t *highIds, const float *highScores, uint32_t M,
                            float low_sum, float target_mass,
                            float g_m1, float inv_t, float cut, float Z,
                            uint32_t fallback_id, float fallback_z, float fallback_cdf,
                            uint32_t &out_id, float &out_z, float &out_cdf, float &out_p) {
    float rem = std::max(0.f, target_mass - low_sum);
    float running = low_sum;
    uint32_t chunks = (M + 31u) >> 5;
    for (uint32_t chunk = 0; chunk < chunks; chunk++) {
        float ws[32], zs[32], csum = 0.f;
        for (uint32_t l = 0; l < 32u; l++) {
            uint32_t k = chunk * 32u + l;
            bool valid = k < M;
            zs[l] = valid ? highScores[k] : -INFINITY;
            float d = (valid && std::isfinite(g_m1)) ? (zs[l] - g_m1) * inv_t : -INFINITY;
            ws[l] = (valid && d >= cut) ? std::exp(d) : 0.f;
            csum += ws[l];
        }
        if (rem <= csum && csum > 0.f) {
            float inc = 0.f; uint32_t hit_l = 32u;
            for (uint32_t l = 0; l < 32u; l++) {
                inc += ws[l];
                if (ws[l] > 0.f && inc >= rem) { hit_l = l; break; }
            }
            if (hit_l >= 32u) for (uint32_t l = 0; l < 32u; l++) if (ws[l] > 0.f) { hit_l = l; break; }
            if (hit_l < 32u) {
                float exc = 0.f;
                for (uint32_t l = 0; l < hit_l; l++) exc += ws[l];
                uint32_t hit_k = chunk * 32u + hit_l;
                out_id = highIds[1u + hit_k];
                out_z = zs[hit_l];
                out_cdf = (running + exc) / Z;
                out_p = ws[hit_l] / Z;
                return;
            }
        }
        rem -= csum;
        running += csum;
    }
    out_id = fallback_id; out_z = fallback_z; out_cdf = fallback_cdf;
    out_p = std::isfinite(g_m1) ? std::exp((fallback_z - g_m1) * inv_t) / Z : 1.f;
}

static void cpu_fork_high1(const MtpTileStat tiles[64], uint32_t next[4], uint32_t p[48],
                           const float *z, const uint32_t *ctl, uint32_t state[32],
                           const uint32_t *highIds, const float *highScores) {
    uint32_t M = highIds[0];
    float hm1, hm2, hm3; uint32_t hid1, hid2, hid3;
    cpu_high_top3(highIds, highScores, M, hm1, hid1, hm2, hid2, hm3, hid3);

    float lm1 = -INFINITY; uint32_t ls0 = 262144u;
    for (uint32_t g = 0; g < 64; g++)
        if (tiles[g].m1 > lm1 || (tiles[g].m1 == lm1 && tiles[g].id1 < ls0)) { lm1 = tiles[g].m1; ls0 = tiles[g].id1; }
    float m1 = (hid1 < 262144u && hm1 > lm1) ? hm1 : lm1;
    uint32_t s0 = (hid1 < 262144u && hm1 > lm1) ? hid1 : ls0;

    float lm2 = -INFINITY; uint32_t ls1 = 262144u;
    for (uint32_t g = 0; g < 64; g++) {
        float cm = (tiles[g].id1 == s0) ? tiles[g].m2 : tiles[g].m1;
        uint32_t ci = (tiles[g].id1 == s0) ? tiles[g].id2 : tiles[g].id1;
        if (cm > lm2 || (cm == lm2 && ci < ls1)) { lm2 = cm; ls1 = ci; }
    }
    float h2m = (s0 == hid1) ? hm2 : hm1;
    uint32_t h2i = (s0 == hid1) ? hid2 : hid1;
    float m2 = (h2i < 262144u && h2m > lm2) ? h2m : lm2;
    uint32_t s1 = (h2i < 262144u && h2m > lm2) ? h2i : ls1;

    float lm3 = -INFINITY; uint32_t ls2 = 262144u;
    for (uint32_t g = 0; g < 64; g++) {
        float cm; uint32_t ci;
        if (tiles[g].id1 == s0 || tiles[g].id1 == s1) {
            if (tiles[g].id2 == s0 || tiles[g].id2 == s1) { cm = tiles[g].m3; ci = tiles[g].id3; }
            else { cm = tiles[g].m2; ci = tiles[g].id2; }
        } else { cm = tiles[g].m1; ci = tiles[g].id1; }
        if (cm > lm3 || (cm == lm3 && ci < ls2)) { lm3 = cm; ls2 = ci; }
    }
    float h3m; uint32_t h3i;
    if (hid1 != s0 && hid1 != s1) { h3m = hm1; h3i = hid1; }
    else if (hid2 != s0 && hid2 != s1) { h3m = hm2; h3i = hid2; }
    else { h3m = hm3; h3i = hid3; }
    float m3 = (h3i < 262144u && h3m > lm3) ? h3m : lm3;
    uint32_t s2 = (h3i < 262144u && h3m > lm3) ? h3i : ls2;

    float temp = u2f(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, u2f(ctl[3]));
    float w[64], pref[64], low_sum = 0.f;
    for (uint32_t g = 0; g < 64; g++) {
        float d = std::isfinite(m1) ? (tiles[g].m1 - m1) * inv_t : -INFINITY;
        w[g] = (d >= cut) ? tiles[g].sum * std::exp(d) : 0.f;
        pref[g] = low_sum;
        low_sum += w[g];
    }
    float w_high = 0.f;
    if (std::isfinite(m1)) {
        for (uint32_t k = 0; k < M; k++) {
            float d = (highScores[k] - m1) * inv_t;
            if (d >= cut) w_high += std::exp(d);
        }
    }
    float Z1 = std::max(low_sum + w_high, 1.f);

    float cdf0 = (s0 < 65536u)
        ? (pref[s0 >> 10] + cpu_tile_cdf_before(z, s0, m1, inv_t, cut)) / Z1
        : (low_sum + cpu_high_cdf_before(highIds, highScores, M, s0, m1, inv_t, cut)) / Z1;
    float cdf1 = (s1 < 65536u)
        ? (pref[s1 >> 10] + cpu_tile_cdf_before(z, s1, m1, inv_t, cut)) / Z1
        : (low_sum + cpu_high_cdf_before(highIds, highScores, M, s1, m1, inv_t, cut)) / Z1;

    float u0 = u2f(ctl[4u + ctl[0]]);
    float target_mass = std::min(1.f, std::max(0.f, u0)) * Z1;
    uint32_t s_u; float z_su, cdf_su, p_su;
    if (target_mass > low_sum && w_high > 0.f) {
        cpu_find_u_high(highIds, highScores, M, low_sum, target_mass, m1, inv_t, cut, Z1,
                        s0, m1, cdf0, s_u, z_su, cdf_su, p_su);
    } else {
        uint32_t tg_u = 64u;
        for (uint32_t g = 0; g < 64; g++)
            if (w[g] > 0.f && pref[g] + w[g] >= target_mass) { tg_u = g; break; }
        if (tg_u >= 64u && w_high > 0.f) {
            cpu_find_u_high(highIds, highScores, M, low_sum, target_mass, m1, inv_t, cut, Z1,
                            s0, m1, cdf0, s_u, z_su, cdf_su, p_su);
        } else {
            if (tg_u >= 64u) tg_u = (s0 < 65536u) ? (s0 >> 10) : 0u;
            cpu_find_u_low(z, tg_u, pref[tg_u], target_mass, m1, inv_t, cut, Z1,
                           s0, m1, cdf0, s_u, z_su, cdf_su, p_su);
        }
    }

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

static void cpu_fork_high2(const MtpTileStat tiles[64], uint32_t p[48],
                           const float *z, const uint32_t *ctl, uint32_t state[32],
                           uint32_t mode, const uint32_t *highIds, const float *highScores) {
    uint32_t M = highIds[0];
    float hm1, hm2, hm3; uint32_t hid1, hid2, hid3;
    cpu_high_top3(highIds, highScores, M, hm1, hid1, hm2, hid2, hm3, hid3);

    float lm1 = -INFINITY; uint32_t lc0 = 262144u;
    for (uint32_t g = 0; g < 64; g++)
        if (tiles[g].m1 > lm1 || (tiles[g].m1 == lm1 && tiles[g].id1 < lc0)) { lm1 = tiles[g].m1; lc0 = tiles[g].id1; }
    float m1 = (hid1 < 262144u && hm1 > lm1) ? hm1 : lm1;
    uint32_t c0 = (hid1 < 262144u && hm1 > lm1) ? hid1 : lc0;

    float lm2 = -INFINITY; uint32_t lc1 = 262144u;
    for (uint32_t g = 0; g < 64; g++) {
        float cm = (tiles[g].id1 == c0) ? tiles[g].m2 : tiles[g].m1;
        uint32_t ci = (tiles[g].id1 == c0) ? tiles[g].id2 : tiles[g].id1;
        if (cm > lm2 || (cm == lm2 && ci < lc1)) { lm2 = cm; lc1 = ci; }
    }
    float h2m = (c0 == hid1) ? hm2 : hm1;
    uint32_t h2i = (c0 == hid1) ? hid2 : hid1;
    float m2 = (h2i < 262144u && h2m > lm2) ? h2m : lm2;
    uint32_t c1 = (h2i < 262144u && h2m > lm2) ? h2i : lc1;

    float temp = u2f(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, u2f(ctl[3]));
    float w[64], pref[64], low_sum = 0.f;
    for (uint32_t g = 0; g < 64; g++) {
        float d = std::isfinite(m1) ? (tiles[g].m1 - m1) * inv_t : -INFINITY;
        w[g] = (d >= cut) ? tiles[g].sum * std::exp(d) : 0.f;
        pref[g] = low_sum;
        low_sum += w[g];
    }
    float w_high = 0.f;
    if (std::isfinite(m1)) {
        for (uint32_t k = 0; k < M; k++) {
            float d = (highScores[k] - m1) * inv_t;
            if (d >= cut) w_high += std::exp(d);
        }
    }
    float Z2 = std::max(low_sum + w_high, 1.f);

    float cdf0 = (c0 < 65536u)
        ? (pref[c0 >> 10] + cpu_tile_cdf_before(z, c0, m1, inv_t, cut)) / Z2
        : (low_sum + cpu_high_cdf_before(highIds, highScores, M, c0, m1, inv_t, cut)) / Z2;
    float cdf1 = (c1 < 65536u)
        ? (pref[c1 >> 10] + cpu_tile_cdf_before(z, c1, m1, inv_t, cut)) / Z2
        : (low_sum + cpu_high_cdf_before(highIds, highScores, M, c1, m1, inv_t, cut)) / Z2;

    float u1 = u2f(ctl[4u + ctl[0] + 1u]);
    float target_mass = std::min(1.f, std::max(0.f, u1)) * Z2;
    uint32_t c_u; float z_cu, cdf_cu, p_cu;
    if (target_mass > low_sum && w_high > 0.f) {
        cpu_find_u_high(highIds, highScores, M, low_sum, target_mass, m1, inv_t, cut, Z2,
                        c0, m1, cdf0, c_u, z_cu, cdf_cu, p_cu);
    } else {
        uint32_t tg_u = 64u;
        for (uint32_t g = 0; g < 64; g++)
            if (w[g] > 0.f && pref[g] + w[g] >= target_mass) { tg_u = g; break; }
        if (tg_u >= 64u && w_high > 0.f) {
            cpu_find_u_high(highIds, highScores, M, low_sum, target_mass, m1, inv_t, cut, Z2,
                            c0, m1, cdf0, c_u, z_cu, cdf_cu, p_cu);
        } else {
            if (tg_u >= 64u) tg_u = (c0 < 65536u) ? (c0 >> 10) : 0u;
            cpu_find_u_low(z, tg_u, pref[tg_u], target_mass, m1, inv_t, cut, Z2,
                           c0, m1, cdf0, c_u, z_cu, cdf_cu, p_cu);
        }
    }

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

// Independent brute-force O(65536 + M) oracle over combined vocabulary
static void brute_combined_top3(const float *z, const uint32_t *highIds, const float *highScores, uint32_t M,
                                uint32_t &i1, float &m1, uint32_t &i2, float &m2, uint32_t &i3, float &m3) {
    auto eval = [&](uint32_t excl1, uint32_t excl2, uint32_t &best_i, float &best_m) {
        best_m = -INFINITY; best_i = 262144u;
        for (uint32_t j = 0; j < 65536u; j++) {
            if (j == excl1 || j == excl2) continue;
            if (z[j] > best_m || (z[j] == best_m && j < best_i)) { best_m = z[j]; best_i = j; }
        }
        for (uint32_t k = 0; k < M; k++) {
            uint32_t id = highIds[1u + k];
            if (id == excl1 || id == excl2) continue;
            float v = highScores[k];
            if (v > best_m || (v == best_m && id < best_i)) { best_m = v; best_i = id; }
        }
    };
    eval(262144u, 262144u, i1, m1);
    eval(i1, 262144u, i2, m2);
    eval(i1, i2, i3, m3);
}

static void verify_tree_accept_high(const uint32_t p[48], uint32_t pos, uint32_t eos,
                                    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    uint32_t ctl[48] = {};
    ctl[1] = eos;
    ctl[32] = t0; ctl[33] = t1; ctl[34] = t2; ctl[35] = t3;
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
        for (uint32_t i = node + 1; i < 4; i++)
            if (p[32 + 2 * i] == node && p[2 * i] == tok) child = i;
        if (child == 4 || ctl[26]) break;
        node = child;
        if (node != d + 1) ctl[25]++;
    }
    ctl[24] = n;
    assert(ctl[0] == ctl[24] && ctl[0] >= 1 && ctl[0] <= 3);
    assert(ctl[12] == t0);
    uint32_t last_node = ctl[20 + n - 1];
    assert(p[33 + 2 * last_node] == n - 1);
    uint32_t anc = p[40 + 2 * last_node];
    for (uint32_t d = 0; d < n; d++) assert(((anc >> (2 * d)) & 3u) == ctl[20 + d]);
    uint32_t parent3 = p[38];
    if (t0 == eos) assert(n == 1);
    else if (t0 == p[2]) {
        assert(n >= 2 && ctl[21] == 1 && ctl[13] == t1);
        if (t1 == eos) assert(n == 2);
        else if (t1 == p[4]) assert(n == 3 && ctl[22] == 2 && ctl[14] == t2 && ctl[25] == 0);
        else if (parent3 == 1u && t1 == p[6]) assert(n == 3 && ctl[22] == 3 && ctl[14] == t3 && ctl[25] == 1);
        else assert(n == 2);
    } else if (parent3 == 0u && t0 == p[6]) {
        assert(n == 2 && ctl[21] == 3 && ctl[13] == t3 && ctl[25] == 1);
    } else assert(n == 1);
    (void)pos;
}

static uint64_t rng = 0x517cc1b727220a95ULL;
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

extern "C" unsigned nano_recent(unsigned *,unsigned *,const int *,unsigned,unsigned,unsigned);
static void test_collector(void) {
    HighCollector hc;
    std::vector<int> tokens(4096);
    const unsigned caps[2] = {128, 256};

    for (unsigned ci = 0; ci < 2; ci++) {
        unsigned cap = caps[ci];
        hc.reset(cap);
        // Simulate 40 requests with prompt + incremental decode + eviction + prefix edit/truncation
        for (int req = 0; req < 40; req++) {
            unsigned ids[258]={}, age[257]={};
            ids[cap+1]=age[cap]=0xd00df00d;
            hc.reset(cap);
            unsigned prompt = 16 + (next_u32() % 600);
            unsigned pool_sz = (req % 3 == 0) ? (cap + 180) : (cap / 2 + 20);
            for (unsigned i = 0; i < prompt; i++) {
                if (next_u32() % 3 == 0) {
                    uint32_t r = next_u32() % pool_sz;
                    tokens[i] = (int)(65536u + (r == 0 ? 0u : r == 1 ? 196607u : (r * 373u) % 196608u));
                } else {
                    tokens[i] = (int)(next_u32() % 65536u);
                }
            }
            // Inject boundary tokens 65535 (low), 65536 (first high), 262143 (last high), and invalid -1 / 262144
            if (req == 0) {
                tokens[0] = 65535; tokens[1] = 65536; tokens[2] = 262143; tokens[3] = -1; tokens[4] = 262144;
            }
            unsigned pos = prompt - 1;
            hc.update(tokens.data(), pos);
            auto ref = brute_collect_high(tokens.data(), pos, cap);
            auto check=[&](unsigned begin,const std::vector<uint32_t>& expected){
                if(!begin) ids[0]=0;
                assert(nano_recent(ids,age,tokens.data(),begin,pos+1,cap)==expected.size());
                assert(ids[0]==expected.size() && ids[cap+1]==0xd00df00d && age[cap]==0xd00df00d);
                for(unsigned j=0;j<ids[0];j++) assert(ids[j+1]==expected[j]);
            };
            check(0,ref);
            assert(hc.gpuBuf[0] == ref.size());
            for (size_t j = 0; j < ref.size(); j++) assert(hc.gpuBuf[1 + j] == ref[j]);

            // Incremental growth in steps of 1..3 tokens (exact MTP decode pattern)
            for (int step = 0; step < 60 && pos + 4 < tokens.size(); step++) {
                unsigned adv = 1 + (next_u32() % 3);
                for (unsigned a = 1; a <= adv; a++) {
                    if (next_u32() % 2 == 0) {
                        uint32_t r = next_u32() % (pool_sz + 80);
                        tokens[pos + a] = (int)(65536u + (r * 521u) % 196608u);
                    } else {
                        tokens[pos + a] = (int)(next_u32() % 65536u);
                    }
                }
                pos += adv;
                hc.update(tokens.data(), pos);
                auto ref2 = brute_collect_high(tokens.data(), pos, cap);
                check(pos+1-adv,ref2);
                assert(hc.gpuBuf[0] == ref2.size());
                for (size_t j = 0; j < ref2.size(); j++) assert(hc.gpuBuf[1 + j] == ref2[j]);
                for (size_t j = 1; j < ref2.size(); j++) assert(hc.gpuBuf[1 + j - 1] < hc.gpuBuf[1 + j]);
            }

            // Simulate cache prefix edit (mutate tokens[pos] without resetting explicitly)
            tokens[pos] = (tokens[pos] == 200000) ? 200001 : 200000;
            hc.update(tokens.data(), pos);
            auto ref3 = brute_collect_high(tokens.data(), pos, cap);
            check(0,ref3);
            assert(hc.gpuBuf[0] == ref3.size());
            for (size_t j = 0; j < ref3.size(); j++) assert(hc.gpuBuf[1 + j] == ref3[j]);

            // Simulate truncation to shorter prefix
            pos = pos / 2;
            hc.update(tokens.data(), pos);
            auto ref4 = brute_collect_high(tokens.data(), pos, cap);
            check(0,ref4);
            assert(hc.gpuBuf[0] == ref4.size());
            for (size_t j = 0; j < ref4.size(); j++) assert(hc.gpuBuf[1 + j] == ref4[j]);
        }
    }
    printf("Context high-ID collector (cap=128 & 256, incremental + LRU eviction + edit + trunc): OK\n");
}

static void test_bf16_dot(void) {
    // Verify mtp_high_scores BF16 dot product against exact FP32 reference across M=1..256
    std::vector<uint16_t> rows_bf16(256 * 3072);
    std::vector<float> x(3072);
    for (size_t i = 0; i < x.size(); i++) x[i] = (next_f01() - 0.5f) * 2.f;
    for (size_t i = 0; i < rows_bf16.size(); i++) {
        float v = (next_f01() - 0.5f) * 0.2f;
        rows_bf16[i] = (uint16_t)(f2u(v) >> 16);
    }
    double max_rel = 0.0;
    for (uint32_t r = 0; r < 256; r++) {
        // Lane-striped SIMD order matching mtp_high_scores (32 lanes x 24 float4s)
        float lane[32] = {};
        for (uint32_t l = 0; l < 32; l++) {
            float s = 0.f;
            for (uint32_t j = l; j < 768; j += 32) {
                for (uint32_t c = 0; c < 4; c++)
                    s += bf16_to_f32(rows_bf16[r * 3072 + j * 4 + c]) * x[j * 4 + c];
            }
            lane[l] = s;
        }
        float gpu_sum = 0.f;
        for (uint32_t l = 0; l < 32; l++) gpu_sum += lane[l];
        double ref = 0.0, l1 = 0.0;
        for (uint32_t k = 0; k < 3072; k++) {
            double prod = (double)bf16_to_f32(rows_bf16[r * 3072 + k]) * (double)x[k];
            ref += prod;
            l1 += std::fabs(prod);
        }
        double err = std::fabs((double)gpu_sum - ref) / std::max(l1, 1e-6);
        if (err > max_rel) max_rel = err;
    }
    assert(max_rel < 1e-6);
    printf("BF16 high-ID dot parity (256 x 3072): OK (max err/L1 %.2e)\n", max_rel);
}

int main(void) {
    test_collector();
    test_bf16_dot();

    std::vector<float> z1(65536), z2(65536);
    MtpTileStat ts1[64], ts2[64];
    uint32_t highIds[257] = {};
    float h1[256] = {}, h2[256] = {};

    // 1. Targeted edge cases (including M=0 parity, low/high ties, high winning s0/s1/s2/s_u/c0/c1/c_u,
    //    all--INF, low_sum==0 + u0==0)
    for (int ec = 0; ec < 10; ec++) {
        std::fill(z1.begin(), z1.end(), -15.f);
        std::fill(z2.begin(), z2.end(), -15.f);
        std::memset(highIds, 0, sizeof highIds);
        std::fill(h1, h1 + 256, -15.f);
        std::fill(h2, h2 + 256, -15.f);

        uint32_t ctl[48] = {};
        float temp = (ec == 8) ? 0.f : 1.f;
        ctl[2] = f2u(temp);
        ctl[3] = f2u(std::log(0.01f));
        ctl[4] = f2u(0.5f);
        ctl[5] = f2u(0.5f);

        if (ec == 0) {
            // M = 0 (no high IDs)
            highIds[0] = 0;
            z1[100] = 6.f; z1[200] = 5.5f; z2[300] = 7.f; z2[400] = 6.2f;
        } else if (ec == 1) {
            // High-ID wins s0 and c0 cleanly
            highIds[0] = 3; highIds[1] = 65536; highIds[2] = 123456; highIds[3] = 262143;
            z1[50] = 4.f; h1[0] = 9.f; h1[1] = 8.f; h1[2] = 7.f;
            z2[60] = 3.f; h2[2] = 10.f; h2[1] = 9.5f; h2[0] = 2.f;
        } else if (ec == 2) {
            // Exact tie between low 65535 and high 65536 -> low 65535 MUST win s0, high 65536 gets s1
            highIds[0] = 2; highIds[1] = 65536; highIds[2] = 262143;
            z1[65535] = 8.f; h1[0] = 8.f; h1[1] = 8.f;
            z2[0] = 7.f; h2[0] = 7.f; h2[1] = 7.f;
        } else if (ec == 3) {
            // u0 crosses inside Tile 64 -> s_u MUST be exact real high-ID (>= 65536)
            highIds[0] = 4; highIds[1] = 70000; highIds[2] = 80000; highIds[3] = 90000; highIds[4] = 262143;
            z1[10] = 5.f; h1[0] = 4.5f; h1[1] = 4.5f; h1[2] = 4.5f; h1[3] = 4.5f;
            z2[20] = 5.f; h2[0] = 4.5f; h2[1] = 4.5f; h2[2] = 4.5f; h2[3] = 4.5f;
            ctl[4] = f2u(0.92f); ctl[5] = f2u(0.95f);
        } else if (ec == 4) {
            // low_sum == 0 (all low below cut), high has all mass, u0 == 0.0 -> s_u MUST be highIds[1]
            highIds[0] = 2; highIds[1] = 100000; highIds[2] = 200000;
            std::fill(z1.begin(), z1.end(), -50.f);
            std::fill(z2.begin(), z2.end(), -50.f);
            h1[0] = 10.f; h1[1] = 9.f;
            h2[0] = 10.f; h2[1] = 9.f;
            ctl[4] = f2u(0.f); ctl[5] = f2u(0.f);
        } else if (ec == 5) {
            // All -INFINITY everywhere with M=5
            highIds[0] = 5;
            for (uint32_t k = 0; k < 5; k++) highIds[1 + k] = 65536u + k * 1000u;
            std::fill(z1.begin(), z1.end(), -INFINITY);
            std::fill(z2.begin(), z2.end(), -INFINITY);
            std::fill(h1, h1 + 5, -INFINITY);
            std::fill(h2, h2 + 5, -INFINITY);
        } else if (ec == 6) {
            // Confident high-ID s0, ambiguous high-ID c1 -> mode 1/2/3 picks c1 (parent=1, id>=65536)
            highIds[0] = 3; highIds[1] = 77777; highIds[2] = 88888; highIds[3] = 99999;
            z1[100] = 2.f; h1[0] = 11.f;
            z2[200] = 5.f; h2[1] = 4.95f;
            ctl[4] = f2u(0.5f); ctl[5] = f2u(0.90f);
        } else if (ec == 7) {
            // M = 256 full cap, peak at last entry k=255 (id=262143)
            highIds[0] = 256;
            for (uint32_t k = 0; k < 256; k++) {
                highIds[1 + k] = 65536u + k * 768u;
                h1[k] = -5.f + 0.01f * k;
                h2[k] = -5.f + 0.01f * k;
            }
            highIds[256] = 262143u;
            h1[255] = 12.f; h2[255] = 11.f;
            ctl[4] = f2u(0.99f); ctl[5] = f2u(0.99f);
        } else if (ec == 8) {
            // Greedy T=0 with high-ID s0 and high-ID c1
            highIds[0] = 2; highIds[1] = 150000; highIds[2] = 250000;
            z1[5] = 1.f; h1[0] = 10.f;
            z2[6] = 6.f; h2[1] = 5.8f;
        } else {
            // M = 1 single high-ID winning s0, low winning s1 and s2
            highIds[0] = 1; highIds[1] = 65536u;
            z1[12] = 5.f; z1[34] = 4.f; h1[0] = 9.f;
            z2[56] = 5.f; z2[78] = 4.f; h2[0] = 2.f;
        }

        uint32_t ctl_orig[48];
        std::memcpy(ctl_orig, ctl, sizeof ctl);

        uint32_t b1, b2, b3, cb1, cb2, cb3;
        float bm1, bm2, bm3, cbm1, cbm2, cbm3;
        brute_combined_top3(z1.data(), highIds, h1, highIds[0], b1, bm1, b2, bm2, b3, bm3);
        brute_combined_top3(z2.data(), highIds, h2, highIds[0], cb1, cbm1, cb2, cbm2, cb3, cbm3);

        for (uint32_t mode = 0; mode <= 3; mode++) {
            uint32_t p[48], next[4] = {10, 200, 0, 0}, state[32] = {};
            init_params(p, 201, 10);
            cpu_tile_stats(z1.data(), ctl, ts1);
            cpu_fork_high1(ts1, next, p, z1.data(), ctl, state, highIds, h1);
            cpu_tile_stats(z2.data(), ctl, ts2);
            cpu_fork_high2(ts2, p, z2.data(), ctl, state, mode, highIds, h2);

            assert(std::memcmp(ctl, ctl_orig, sizeof ctl) == 0);
            assert(state[0] == b1 && state[2] == b2 && state[4] == b3);
            assert(state[16] == cb1 && state[18] == cb2);
            assert(p[2] == b1 && p[4] == cb1 && next[2] == b1 && next[3] == 201);
            assert(p[6] < 262144u);
            if (ec == 1) { assert(b1 == 65536u && b2 == 123456u && cb1 == 262143u && cb2 == 123456u); }
            if (ec == 2) { assert(b1 == 65535u && b2 == 65536u && b3 == 262143u); }
            if (ec == 3) { assert(state[6] >= 65536u && state[20] >= 65536u); }
            if (ec == 4) { assert(state[6] == 100000u && state[20] == 100000u); }
            if (ec == 6 && mode >= 1) { assert(p[6] == 88888u && p[38] == 1u && p[39] == 2u); }
            if (ec == 7) { assert(b1 == 262143u && cb1 == 262143u); }
            if (ec == 8 && mode == 3) { assert(p[6] == 250000u && p[38] == 1u); }

            if (p[38] == 0u) assert(p[39] == 1u && p[46] == (3u << 2) && p[6] != b1);
            else assert(p[38] == 1u && p[39] == 2u && p[46] == ((1u << 2) | (3u << 4)) && p[6] != cb1);

            verify_tree_accept_high(p, 201, 2u, b1, cb1, 777u, 888u);
            verify_tree_accept_high(p, 201, 2u, b1, p[6], 777u, 888u);
            verify_tree_accept_high(p, 201, 2u, p[6], cb1, 777u, 888u);
            verify_tree_accept_high(p, 201, 2u, 262143u, 65536u, 777u, 888u);
        }
    }

    // 2. Randomized 400-case differential test across M in {0, 1, 2, 17, 32, 64, 128, 256}
    const uint32_t ms[] = {0, 1, 2, 17, 32, 64, 128, 256};
    const float temps[] = {0.f, 0.5f, 0.73f, 1.0f, 1.4f};
    const float minps[] = {0.f, 0.01f, 0.05f, 0.10f};
    uint32_t hi_s0 = 0, hi_c0 = 0, hi_n3 = 0, hi_su = 0, hi_cu = 0;

    for (int tc = 0; tc < 400; tc++) {
        uint32_t M = ms[tc % 8];
        float bg = -12.f + 4.f * next_f01();
        for (uint32_t j = 0; j < 65536u; j++) {
            z1[j] = bg + (float)(next_u32() & 255u) * 0.02f;
            z2[j] = bg + (float)(next_u32() & 255u) * 0.02f;
        }
        for (int k = 0; k < 6; k++) {
            z1[next_u32() & 65535u] = 2.f + 9.f * next_f01();
            z2[next_u32() & 65535u] = 2.f + 9.f * next_f01();
        }

        // Generate M strictly ascending unique high-IDs in [65536, 262143]
        highIds[0] = M;
        std::vector<uint32_t> hlist;
        hlist.reserve(M);
        uint32_t cur = 65536u;
        for (uint32_t k = 0; k < M; k++) {
            uint32_t max_step = std::max(1u, (262144u - cur - (M - k)) / std::max(1u, M - k));
            cur += (k == 0 ? 0u : 1u) + (next_u32() % std::min(max_step, 1024u));
            if (cur >= 262144u) cur = 262144u - (M - k);
            hlist.push_back(cur);
            h1[k] = bg + (float)(next_u32() & 255u) * 0.02f;
            h2[k] = bg + (float)(next_u32() & 255u) * 0.02f;
        }
        for (uint32_t k = 0; k < M; k++) highIds[1u + k] = hlist[k];
        if (M > 0) {
            for (int k = 0; k < 3; k++) {
                h1[next_u32() % M] = 3.f + 9.5f * next_f01();
                h2[next_u32() % M] = 3.f + 9.5f * next_f01();
            }
        }

        uint32_t ctl[48] = {};
        float temp = temps[tc % 5];
        float mp = minps[(tc / 5) % 4];
        ctl[2] = f2u(temp);
        ctl[3] = f2u(mp > 0.f ? std::log(mp) : -INFINITY);
        ctl[4] = f2u(next_f01());
        ctl[5] = f2u(next_f01());

        uint32_t b1, b2, b3, cb1, cb2, cb3;
        float bm1, bm2, bm3, cbm1, cbm2, cbm3;
        brute_combined_top3(z1.data(), highIds, h1, M, b1, bm1, b2, bm2, b3, bm3);
        brute_combined_top3(z2.data(), highIds, h2, M, cb1, cbm1, cb2, cbm2, cb3, cbm3);

        cpu_tile_stats(z1.data(), ctl, ts1);
        cpu_tile_stats(z2.data(), ctl, ts2);

        for (uint32_t mode = 0; mode <= 3; mode++) {
            uint32_t p[48], next[4] = {10, 50, 0, 0}, state[32] = {};
            init_params(p, 51, 10);
            cpu_fork_high1(ts1, next, p, z1.data(), ctl, state, highIds, h1);
            cpu_fork_high2(ts2, p, z2.data(), ctl, state, mode, highIds, h2);

            assert(state[0] == b1 && state[2] == b2 && state[4] == b3);
            assert(state[16] == cb1 && state[18] == cb2);
            assert(p[2] == b1 && p[4] == cb1 && p[6] < 262144u);
            assert(u2f(state[8]) >= 1.f && u2f(state[22]) >= 1.f);
            assert(u2f(state[11]) >= 0.f && u2f(state[11]) <= 1.001f);
            assert(u2f(state[25]) >= 0.f && u2f(state[25]) <= 1.001f);
            // Verify s_u and c_u are either <65536 or an actual member of highIds[1..M]
            for (uint32_t uid : {state[6], state[20], p[2], p[4], p[6]}) {
                if (uid >= 65536u) {
                    assert(std::binary_search(hlist.begin(), hlist.end(), uid));
                }
            }
            if (p[38] == 0u) assert(p[39] == 1u && p[46] == (3u << 2) && p[6] != b1);
            else assert(p[38] == 1u && p[39] == 2u && p[46] == ((1u << 2) | (3u << 4)) && p[6] != cb1);

            if (mode == 3) {
                if (p[2] >= 65536u) hi_s0++;
                if (p[4] >= 65536u) hi_c0++;
                if (p[6] >= 65536u) hi_n3++;
                if (state[6] >= 65536u) hi_su++;
                if (state[20] >= 65536u) hi_cu++;
            }

            verify_tree_accept_high(p, 51, 2u, b1, p[6], 123u, 456u);
            verify_tree_accept_high(p, 51, 2u, p[6], cb1, 123u, 456u);
        }
    }
    assert(hi_s0 > 0 && hi_c0 > 0 && hi_n3 > 0 && hi_su > 0 && hi_cu > 0);
    printf("Combined short+high fork differential + CDF + tree_accept (410 cases x 4 modes): OK\n");
    printf("  mode3 high-ID selections / 400 random cases: s0=%u c0=%u node3=%u s_u=%u c_u=%u\n",
           hi_s0, hi_c0, hi_n3, hi_su, hi_cu);
    return 0;
}
