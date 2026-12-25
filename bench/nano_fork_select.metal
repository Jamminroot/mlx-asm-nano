// Alternative 3rd-node selector & per-cycle diagnostic stats for MTP 957 fork.
// Target logits, target sampler, and RNG (ctl) are strictly read-only.

struct MtpTileStat {
    float m1;
    uint id1;
    float m2;
    uint id2;
    float m3;
    uint id3;
    float sum;
    uint pad;
};

inline float mtp_eff_temp(float temp) {
    return max(temp, 0.85f);
}

inline float mtp_tail_cut(float temp, float logMinP) {
    return (temp > 0.f && isfinite(logMinP)) ? max(logMinP, -8.f) : -8.f;
}

inline float mtp_band_score(float cdf, float p, float u, float var) {
    float a = cdf - u;
    float b = a + p;
    float band = 0.5f * max(0.f, b * rsqrt(b * b + var) - a * rsqrt(a * a + var));
    return 0.85f * band + 0.15f * p;
}

// Drop-in replacement for tree_peaks on the 65536-entry INT8 short head.
// Computes exact tile top-1, top-2, top-3 (lowest-ID tie-break) and lower-tail-pruned
// tile softmax partition sum in a single pass with zero extra global memory reads.
kernel void mtp_tile_stats(R z, device const uint *ctl, device MtpTileStat *out, ID, LANE) {
    uint j = i * 4u;
    uint tg = i >> 8;
    uint g = (i & 255u) >> 5;
    float4 a = *((device const float4 *)z + i);

    threadgroup float mx[8];
    threadgroup uint ix[8];

    // Pass 1: tile top-1 (all 4 elements valid)
    float lm = max(max(a.x, a.y), max(a.z, a.w));
    float m1 = simd_max(lm);
    uint win = simd_min(a.x == m1 ? j : a.y == m1 ? j + 1u : a.z == m1 ? j + 2u : a.w == m1 ? j + 3u : 65536u);
    if (!l) { mx[g] = m1; ix[g] = win; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m1 = simd_max(l < 8 ? mx[l] : -INFINITY);
    uint id1 = simd_min(l < 8 && mx[l] == m1 ? ix[l] : 65536u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Tile partition sum relative to m1 (using effective temperature and min-p floor)
    float temp = as_type<float>(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, as_type<float>(ctl[3]));
    float ls = 0.f;
    if (isfinite(m1)) {
        float d0 = (a.x - m1) * inv_t; if (d0 >= cut) ls += exp(d0);
        float d1 = (a.y - m1) * inv_t; if (d1 >= cut) ls += exp(d1);
        float d2 = (a.z - m1) * inv_t; if (d2 >= cut) ls += exp(d2);
        float d3 = (a.w - m1) * inv_t; if (d3 >= cut) ls += exp(d3);
    }
    float s = simd_sum(ls);
    if (!l) mx[g] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tile_sum = simd_sum(l < 8 ? mx[l] : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mask id1 and find tile top-2
    bool v0 = (j + 0u) != id1, v1 = (j + 1u) != id1, v2 = (j + 2u) != id1, v3 = (j + 3u) != id1;
    float e0 = v0 ? a.x : -INFINITY, e1 = v1 ? a.y : -INFINITY;
    float e2 = v2 ? a.z : -INFINITY, e3 = v3 ? a.w : -INFINITY;
    float m2 = simd_max(max(max(e0, e1), max(e2, e3)));
    uint w2 = simd_min((v0 && a.x == m2) ? j :
                       (v1 && a.y == m2) ? j + 1u :
                       (v2 && a.z == m2) ? j + 2u :
                       (v3 && a.w == m2) ? j + 3u : 65536u);
    if (!l) { mx[g] = m2; ix[g] = w2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m2 = simd_max(l < 8 ? mx[l] : -INFINITY);
    uint id2 = simd_min(l < 8 && mx[l] == m2 ? ix[l] : 65536u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mask id2 and find tile top-3
    v0 = v0 && (j + 0u) != id2; v1 = v1 && (j + 1u) != id2;
    v2 = v2 && (j + 2u) != id2; v3 = v3 && (j + 3u) != id2;
    e0 = v0 ? a.x : -INFINITY; e1 = v1 ? a.y : -INFINITY;
    e2 = v2 ? a.z : -INFINITY; e3 = v3 ? a.w : -INFINITY;
    float m3 = simd_max(max(max(e0, e1), max(e2, e3)));
    uint w3 = simd_min((v0 && a.x == m3) ? j :
                       (v1 && a.y == m3) ? j + 1u :
                       (v2 && a.z == m3) ? j + 2u :
                       (v3 && a.w == m3) ? j + 3u : 65536u);
    if (!l) { mx[g] = m3; ix[g] = w3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m3 = simd_max(l < 8 ? mx[l] : -INFINITY);
    uint id3 = simd_min(l < 8 && mx[l] == m3 ? ix[l] : 65536u);

    if (!(i & 255u)) {
        out[tg] = MtpTileStat{m1, id1, m2, id2, m3, id3, tile_sum, 0u};
    }
}

// Helper: compute exact mass strictly preceding target_id inside its 1024-token tile.
inline float mtp_tile_cdf_before(R z, uint target_id, float g_m1, float inv_t, float cut, ushort l) {
    uint base = target_id & ~1023u;
    float acc = 0.f;
    for (uint off = l; off < 1024u; off += 32u) {
        uint idx = base + off;
        if (idx < target_id) {
            float d = (z[idx] - g_m1) * inv_t;
            if (d >= cut) acc += exp(d);
        }
    }
    return simd_sum(acc);
}

// Helper: locate the exact token in tile tg_u crossing target_mass (rem >= 0).
inline void mtp_find_u_token(R z, uint tg_u, float tile_pref, float target_mass,
                             float g_m1, float inv_t, float cut, float Z,
                             uint fallback_id, float fallback_z, float fallback_cdf,
                             ushort l, thread uint &out_id, thread float &out_z,
                             thread float &out_cdf, thread float &out_p) {
    float rem = max(0.f, target_mass - tile_pref);
    float running = tile_pref;
    uint base = tg_u << 10;
    for (uint chunk = 0; chunk < 32u; chunk++) {
        uint idx = base + chunk * 32u + l;
        float zv = z[idx];
        float d = (zv - g_m1) * inv_t;
        float w = (isfinite(g_m1) && d >= cut) ? exp(d) : 0.f;
        float csum = simd_sum(w);
        if (rem <= csum && csum > 0.f) {
            float inc = simd_prefix_inclusive_sum(w);
            uint hit_l = simd_min((w > 0.f && inc >= rem) ? uint(l) : 32u);
            if (hit_l >= 32u) hit_l = simd_min(w > 0.f ? uint(l) : 32u);
            if (hit_l < 32u) {
                float hit_z = simd_shuffle(zv, ushort(hit_l));
                float hit_w = simd_shuffle(w, ushort(hit_l));
                float hit_exc = simd_shuffle(inc - w, ushort(hit_l));
                out_id = base + chunk * 32u + hit_l;
                out_z = hit_z;
                out_cdf = (running + hit_exc) / Z;
                out_p = hit_w / Z;
                return;
            }
        }
        rem -= csum;
        running += csum;
    }
    out_id = fallback_id;
    out_z = fallback_z;
    out_cdf = fallback_cdf;
    out_p = isfinite(g_m1) ? exp((fallback_z - g_m1) * inv_t) / Z : 1.f;
}

// Pass 1 (root -> depth 1): picks s0, computes s1/s2/s_u/CDF/Z1, updates next[1],
// p[1].x = s0, p[3].x = s1, and writes Pass-1 state[0..15].
kernel void mtp_fork_sel1(device const MtpTileStat *tiles, device uint2 *next,
                          device uint2 *p, R z, device const uint *ctl,
                          device uint *state, LANE) {
    MtpTileStat ta = tiles[l];
    MtpTileStat tb = tiles[l + 32u];

    // Global top-1 (s0)
    float m1 = simd_max(max(ta.m1, tb.m1));
    uint s0 = simd_min(ta.m1 == m1 ? ta.id1 : tb.m1 == m1 ? tb.id1 : 65536u);

    // Global top-2 (s1 != s0)
    float a2m = (ta.id1 == s0) ? ta.m2 : ta.m1;
    uint  a2i = (ta.id1 == s0) ? ta.id2 : ta.id1;
    float b2m = (tb.id1 == s0) ? tb.m2 : tb.m1;
    uint  b2i = (tb.id1 == s0) ? tb.id2 : tb.id1;
    float m2 = simd_max(max(a2m, b2m));
    uint s1 = simd_min(a2m == m2 ? a2i : b2m == m2 ? b2i : 65536u);

    // Global top-3 (s2 != s0, != s1)
    float a3m; uint a3i;
    if (ta.id1 == s0 || ta.id1 == s1) {
        if (ta.id2 == s0 || ta.id2 == s1) { a3m = ta.m3; a3i = ta.id3; }
        else { a3m = ta.m2; a3i = ta.id2; }
    } else { a3m = ta.m1; a3i = ta.id1; }
    float b3m; uint b3i;
    if (tb.id1 == s0 || tb.id1 == s1) {
        if (tb.id2 == s0 || tb.id2 == s1) { b3m = tb.m3; b3i = tb.id3; }
        else { b3m = tb.m2; b3i = tb.id2; }
    } else { b3m = tb.m1; b3i = tb.id1; }
    float m3 = simd_max(max(a3m, b3m));
    uint s2 = simd_min(a3m == m3 ? a3i : b3m == m3 ? b3i : 65536u);

    // Global partition sum Z1 and tile-level CDF prefix sums
    float temp = as_type<float>(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, as_type<float>(ctl[3]));
    float da = isfinite(m1) ? (ta.m1 - m1) * inv_t : -INFINITY;
    float db = isfinite(m1) ? (tb.m1 - m1) * inv_t : -INFINITY;
    float wa = (da >= cut) ? ta.sum * exp(da) : 0.f;
    float wb = (db >= cut) ? tb.sum * exp(db) : 0.f;
    float sum_lo = simd_sum(wa);
    float sum_hi = simd_sum(wb);
    float Z1 = max(sum_lo + sum_hi, 1.f);
    float pref_a = simd_prefix_exclusive_sum(wa);
    float pref_b = sum_lo + simd_prefix_exclusive_sum(wb);

    // Exact CDF start of s0 and s1
    uint tg0 = s0 >> 10;
    float pa0 = simd_shuffle(pref_a, ushort(tg0 & 31u));
    float pb0 = simd_shuffle(pref_b, ushort(tg0 & 31u));
    float tp0 = (tg0 < 32u) ? pa0 : pb0;
    float cdf0 = (tp0 + mtp_tile_cdf_before(z, s0, m1, inv_t, cut, l)) / Z1;

    uint tg1 = s1 >> 10;
    float pa1 = simd_shuffle(pref_a, ushort(tg1 & 31u));
    float pb1 = simd_shuffle(pref_b, ushort(tg1 & 31u));
    float tp1 = (tg1 < 32u) ? pa1 : pb1;
    float cdf1 = (tp1 + mtp_tile_cdf_before(z, s1, m1, inv_t, cut, l)) / Z1;

    // Exact u0-crossing token s_u (depth 0 draw -> ctl[4 + ctl[0]])
    float u0 = as_type<float>(ctl[4u + ctl[0]]);
    float target_mass = clamp(u0, 0.f, 1.f) * Z1;
    uint cand_a = (wa > 0.f && pref_a + wa >= target_mass) ? uint(l) : 64u;
    uint cand_b = (wb > 0.f && pref_b + wb >= target_mass) ? (uint(l) + 32u) : 64u;
    uint tg_u = simd_min(min(cand_a, cand_b));
    if (tg_u >= 64u) tg_u = tg0;
    float pau = simd_shuffle(pref_a, ushort(tg_u & 31u));
    float pbu = simd_shuffle(pref_b, ushort(tg_u & 31u));
    float tp_u = (tg_u < 32u) ? pau : pbu;

    uint s_u; float z_su, cdf_su, p_su;
    mtp_find_u_token(z, tg_u, tp_u, target_mass, m1, inv_t, cut, Z1, s0, m1, cdf0, l,
                     s_u, z_su, cdf_su, p_su);

    if (!l) {
        float p1_s0 = isfinite(m1) ? (1.f / Z1) : 1.f;
        float d_s1 = isfinite(m1) ? (m2 - m1) * inv_t : -INFINITY;
        float p1_s1 = (d_s1 >= cut) ? exp(d_s1) / Z1 : 0.f;

        next[1] = uint2(s0, next[0].y + 1u);
        p[1].x = s0;
        p[3].x = s1;

        state[0]  = s0;
        state[1]  = as_type<uint>(m1);
        state[2]  = s1;
        state[3]  = as_type<uint>(m2);
        state[4]  = s2;
        state[5]  = as_type<uint>(m3);
        state[6]  = s_u;
        state[7]  = as_type<uint>(z_su);
        state[8]  = as_type<uint>(Z1);
        state[9]  = as_type<uint>(p1_s0);
        state[10] = as_type<uint>(p1_s1);
        state[11] = as_type<uint>(cdf0);
        state[12] = as_type<uint>(cdf1);
        state[13] = as_type<uint>(cdf_su);
        state[14] = as_type<uint>(p_su);
        state[15] = as_type<uint>(u0);
    }
}

// Pass 2 (s0 -> depth 2): picks c0, computes c1/c_u/CDF/Z2, selects Node 3 (p[3],
// p[19], p[23]) per cfg[0], and writes Pass-2 state[16..31].
// Modes in cfg[0]:
//   0: baseline 957 (always s1, parent=0, depth=1)
//   1: calibrated prob c1 vs s1 (beta = 0.85) [recommended]
//   2: strict prob c1 vs s1 (beta = 0.65)
//   3: draw-conditioned CDF-band {s1, s_u} vs {c1, c_u} at T > 0 (falls back to mode 1 at T <= 0)
kernel void mtp_fork_sel2(device const MtpTileStat *tiles, device uint2 *p, R z,
                          device const uint *ctl, device uint *state,
                          constant uint *cfg, LANE) {
    MtpTileStat ta = tiles[l];
    MtpTileStat tb = tiles[l + 32u];

    // Global top-1 (c0) and top-2 (c1 != c0)
    float m1 = simd_max(max(ta.m1, tb.m1));
    uint c0 = simd_min(ta.m1 == m1 ? ta.id1 : tb.m1 == m1 ? tb.id1 : 65536u);

    float a2m = (ta.id1 == c0) ? ta.m2 : ta.m1;
    uint  a2i = (ta.id1 == c0) ? ta.id2 : ta.id1;
    float b2m = (tb.id1 == c0) ? tb.m2 : tb.m1;
    uint  b2i = (tb.id1 == c0) ? tb.id2 : tb.id1;
    float m2 = simd_max(max(a2m, b2m));
    uint c1 = simd_min(a2m == m2 ? a2i : b2m == m2 ? b2i : 65536u);

    // Global partition sum Z2 and tile-level CDF prefix sums
    float temp = as_type<float>(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, as_type<float>(ctl[3]));
    float da = isfinite(m1) ? (ta.m1 - m1) * inv_t : -INFINITY;
    float db = isfinite(m1) ? (tb.m1 - m1) * inv_t : -INFINITY;
    float wa = (da >= cut) ? ta.sum * exp(da) : 0.f;
    float wb = (db >= cut) ? tb.sum * exp(db) : 0.f;
    float sum_lo = simd_sum(wa);
    float sum_hi = simd_sum(wb);
    float Z2 = max(sum_lo + sum_hi, 1.f);
    float pref_a = simd_prefix_exclusive_sum(wa);
    float pref_b = sum_lo + simd_prefix_exclusive_sum(wb);

    uint tg0 = c0 >> 10;
    float pa0 = simd_shuffle(pref_a, ushort(tg0 & 31u));
    float pb0 = simd_shuffle(pref_b, ushort(tg0 & 31u));
    float tp0 = (tg0 < 32u) ? pa0 : pb0;
    float cdf0 = (tp0 + mtp_tile_cdf_before(z, c0, m1, inv_t, cut, l)) / Z2;

    uint tg1 = c1 >> 10;
    float pa1 = simd_shuffle(pref_a, ushort(tg1 & 31u));
    float pb1 = simd_shuffle(pref_b, ushort(tg1 & 31u));
    float tp1 = (tg1 < 32u) ? pa1 : pb1;
    float cdf1 = (tp1 + mtp_tile_cdf_before(z, c1, m1, inv_t, cut, l)) / Z2;

    // Exact u1-crossing token c_u (depth 1 draw -> ctl[4 + ctl[0] + 1])
    float u1 = as_type<float>(ctl[4u + ctl[0] + 1u]);
    float target_mass = clamp(u1, 0.f, 1.f) * Z2;
    uint cand_a = (wa > 0.f && pref_a + wa >= target_mass) ? uint(l) : 64u;
    uint cand_b = (wb > 0.f && pref_b + wb >= target_mass) ? (uint(l) + 32u) : 64u;
    uint tg_u = simd_min(min(cand_a, cand_b));
    if (tg_u >= 64u) tg_u = tg0;
    float pau = simd_shuffle(pref_a, ushort(tg_u & 31u));
    float pbu = simd_shuffle(pref_b, ushort(tg_u & 31u));
    float tp_u = (tg_u < 32u) ? pau : pbu;

    uint c_u; float z_cu, cdf_cu, p_cu;
    mtp_find_u_token(z, tg_u, tp_u, target_mass, m1, inv_t, cut, Z2, c0, m1, cdf0, l,
                     c_u, z_cu, cdf_cu, p_cu);

    if (!l) {
        float p2_c0 = isfinite(m1) ? (1.f / Z2) : 1.f;
        float d_c1 = isfinite(m1) ? (m2 - m1) * inv_t : -INFINITY;
        float p2_c1 = (d_c1 >= cut) ? exp(d_c1) / Z2 : 0.f;

        uint s0 = state[0];
        uint s1 = state[2];
        uint s_u = state[6];
        float p1_s0 = as_type<float>(state[9]);
        float p1_s1 = as_type<float>(state[10]);
        float cdf1_s0 = as_type<float>(state[11]);
        float cdf1_s1 = as_type<float>(state[12]);
        float cdf1_su = as_type<float>(state[13]);
        float p1_su = as_type<float>(state[14]);
        float u0 = as_type<float>(state[15]);

        uint mode = cfg[0];
        uint node3 = s1;
        uint parent3 = 0u;

        if (mode == 1u || mode == 2u || (mode == 3u && temp <= 0.f)) {
            float beta = (mode == 2u) ? 0.65f : 0.85f;
            if (beta * p1_s0 * p2_c1 > p1_s1) {
                node3 = c1;
                parent3 = 1u;
            }
        } else if (mode == 3u) {
            // Draw-conditioned CDF-band selection (target & RNG untouched)
            float q1_s0 = mtp_band_score(cdf1_s0, p1_s0, u0, 0.015f);
            float q1_s1 = mtp_band_score(cdf1_s1, p1_s1, u0, 0.015f);
            uint d1_alt = s1;
            float score1 = q1_s1;
            if (s_u != s0 && s_u != s1) {
                float q1_su = mtp_band_score(cdf1_su, p1_su, u0, 0.015f);
                if (q1_su > score1) { d1_alt = s_u; score1 = q1_su; }
            }

            float q2_c1 = mtp_band_score(cdf1, p2_c1, u1, 0.025f);
            uint d2_alt = c1;
            float score2_raw = q2_c1;
            if (c_u != c0 && c_u != c1) {
                float q2_cu = mtp_band_score(cdf_cu, p_cu, u1, 0.025f);
                if (q2_cu > score2_raw) { d2_alt = c_u; score2_raw = q2_cu; }
            }

            if (0.85f * q1_s0 * score2_raw > score1) {
                node3 = d2_alt;
                parent3 = 1u;
            } else {
                node3 = d1_alt;
                parent3 = 0u;
            }
        }

        // Write node 2 (c0) and node 3 + its exact tree topology
        p[2].x = c0;
        p[3].x = node3;
        if (parent3) {
            p[19] = uint2(1u, 2u);
            p[23] = uint2((1u << 2) | (3u << 4), 0u);
        } else {
            p[19] = uint2(0u, 1u);
            p[23] = uint2(3u << 2, 0u);
        }

        state[16] = c0;
        state[17] = as_type<uint>(m1);
        state[18] = c1;
        state[19] = as_type<uint>(m2);
        state[20] = c_u;
        state[21] = as_type<uint>(z_cu);
        state[22] = as_type<uint>(Z2);
        state[23] = as_type<uint>(p2_c0);
        state[24] = as_type<uint>(p2_c1);
        state[25] = as_type<uint>(cdf0);
        state[26] = as_type<uint>(cdf1);
        state[27] = as_type<uint>(cdf_cu);
        state[28] = as_type<uint>(p_cu);
        state[29] = as_type<uint>(u1);
        state[30] = node3;
        state[31] = parent3;
    }
}
