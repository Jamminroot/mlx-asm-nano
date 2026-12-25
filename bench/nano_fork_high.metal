// Context high-ID (>= 65536, up to 128/256 unique) mixing for MTP fork short head.
// Reuses MtpTileStat and CDF/band helpers from bench/nano_fork_select.metal (cf606de).
// Target logits, target sampler, and RNG (ctl) are strictly read-only.
//
// Buffer convention for highIds (257 uints):
//   highIds[0]      = M (0 <= M <= 256, number of active context high-IDs)
//   highIds[1..M]   = strictly ascending Tekken IDs in [65536, 262143]

// Exact BF16 dot product for the M <= 256 context high-ID rows of output.
// Dispatched only when M > 0 with threads = ((M + 3) & ~3u) * 32, group = 128.
kernel void mtp_high_scores(device const ushort4 *w, device const float4 *x,
                            device const uint *highIds, F highScores, ID, LANE) {
    uint row = i >> 5;
    uint M = highIds[0];
    if (row >= M) return;
    uint id = highIds[1u + row];
    float sum = 0.f;
    for (uint j = l; j < 768u; j += 32u)
        sum += dot(as_type<float4>(uint4(w[id * 768u + j]) << 16), x[j]);
    sum = simd_sum(sum);
    if (!l) highScores[row] = sum;
}

// Helper: exact top-1, top-2, top-3 over highScores[0..M-1] with real Tekken IDs
// highIds[1..M] (>= 65536, strictly ascending) and lowest-ID tie-breaking.
inline void mtp_high_top3(device const uint *highIds, R highScores, uint M, ushort l,
                          thread float &hm1, thread uint &hid1,
                          thread float &hm2, thread uint &hid2,
                          thread float &hm3, thread uint &hid3) {
    // Pass 1: top-1
    float lm1 = -INFINITY;
    uint li1 = 262144u;
    for (uint k = l; k < M; k += 32u) {
        float v = highScores[k];
        uint id = highIds[1u + k];
        if (v > lm1 || (v == lm1 && id < li1)) { lm1 = v; li1 = id; }
    }
    hm1 = simd_max(lm1);
    hid1 = simd_min((li1 < 262144u && lm1 == hm1) ? li1 : 262144u);

    // Pass 2: top-2 (!= hid1)
    float lm2 = -INFINITY;
    uint li2 = 262144u;
    for (uint k = l; k < M; k += 32u) {
        uint id = highIds[1u + k];
        if (id == hid1) continue;
        float v = highScores[k];
        if (v > lm2 || (v == lm2 && id < li2)) { lm2 = v; li2 = id; }
    }
    hm2 = simd_max(lm2);
    hid2 = simd_min((li2 < 262144u && lm2 == hm2) ? li2 : 262144u);

    // Pass 3: top-3 (!= hid1, != hid2)
    float lm3 = -INFINITY;
    uint li3 = 262144u;
    for (uint k = l; k < M; k += 32u) {
        uint id = highIds[1u + k];
        if (id == hid1 || id == hid2) continue;
        float v = highScores[k];
        if (v > lm3 || (v == lm3 && id < li3)) { lm3 = v; li3 = id; }
    }
    hm3 = simd_max(lm3);
    hid3 = simd_min((li3 < 262144u && lm3 == hm3) ? li3 : 262144u);
}

// Helper: exact mass strictly preceding target_id inside highIds[1..M] (target_id >= 65536).
inline float mtp_high_cdf_before(device const uint *highIds, R highScores, uint M,
                                 uint target_id, float g_m1, float inv_t, float cut, ushort l) {
    float acc = 0.f;
    if (isfinite(g_m1)) {
        for (uint k = l; k < M; k += 32u) {
            if (highIds[1u + k] < target_id) {
                float d = (highScores[k] - g_m1) * inv_t;
                if (d >= cut) acc += exp(d);
            }
        }
    }
    return simd_sum(acc);
}

// Helper: locate the exact high-ID token in highIds[1..M] crossing target_mass (> low_sum).
inline void mtp_high_find_u(device const uint *highIds, R highScores, uint M,
                            float low_sum, float target_mass,
                            float g_m1, float inv_t, float cut, float Z,
                            uint fallback_id, float fallback_z, float fallback_cdf,
                            ushort l, thread uint &out_id, thread float &out_z,
                            thread float &out_cdf, thread float &out_p) {
    float rem = max(0.f, target_mass - low_sum);
    float running = low_sum;
    uint chunks = (M + 31u) >> 5;
    for (uint chunk = 0u; chunk < chunks; chunk++) {
        uint k = chunk * 32u + l;
        bool valid = k < M;
        float zv = valid ? highScores[k] : -INFINITY;
        float d = (valid && isfinite(g_m1)) ? (zv - g_m1) * inv_t : -INFINITY;
        float w = (valid && d >= cut) ? exp(d) : 0.f;
        float csum = simd_sum(w);
        if (rem <= csum && csum > 0.f) {
            float inc = simd_prefix_inclusive_sum(w);
            uint hit_l = simd_min((w > 0.f && inc >= rem) ? uint(l) : 32u);
            if (hit_l >= 32u) hit_l = simd_min(w > 0.f ? uint(l) : 32u);
            if (hit_l < 32u) {
                uint hit_k = chunk * 32u + hit_l;
                float hit_z = simd_shuffle(zv, ushort(hit_l));
                float hit_w = simd_shuffle(w, ushort(hit_l));
                float hit_exc = simd_shuffle(inc - w, ushort(hit_l));
                out_id = highIds[1u + hit_k];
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

// Pass 1 (root -> depth 1) with context high-IDs merged as virtual Tile 64.
// Exact 8 buffer bindings (fits Step.args[8]).
kernel void mtp_fork_high1(device const MtpTileStat *tiles, device uint2 *next,
                           device uint2 *p, R z, device const uint *ctl,
                           device uint *state, device const uint *highIds,
                           R highScores, LANE) {
    MtpTileStat ta = tiles[l];
    MtpTileStat tb = tiles[l + 32u];
    uint M = highIds[0];

    // Tile-64 top-3 over context high-IDs (>= 65536)
    float hm1, hm2, hm3;
    uint hid1, hid2, hid3;
    mtp_high_top3(highIds, highScores, M, l, hm1, hid1, hm2, hid2, hm3, hid3);

    // Low top-1 across tiles[0..63]
    float lm1 = simd_max(max(ta.m1, tb.m1));
    uint ls0 = simd_min(ta.m1 == lm1 ? ta.id1 : tb.m1 == lm1 ? tb.id1 : 262144u);

    // Global top-1 (s0): low IDs < 65536 always win ties against high IDs >= 65536
    float m1 = (hid1 < 262144u && hm1 > lm1) ? hm1 : lm1;
    uint s0  = (hid1 < 262144u && hm1 > lm1) ? hid1 : ls0;

    // Global top-2 (s1 != s0)
    float a2m = (ta.id1 == s0) ? ta.m2 : ta.m1;
    uint  a2i = (ta.id1 == s0) ? ta.id2 : ta.id1;
    float b2m = (tb.id1 == s0) ? tb.m2 : tb.m1;
    uint  b2i = (tb.id1 == s0) ? tb.id2 : tb.id1;
    float lm2 = simd_max(max(a2m, b2m));
    uint ls1  = simd_min(a2m == lm2 ? a2i : b2m == lm2 ? b2i : 262144u);
    float h2m = (s0 == hid1) ? hm2 : hm1;
    uint  h2i = (s0 == hid1) ? hid2 : hid1;
    float m2  = (h2i < 262144u && h2m > lm2) ? h2m : lm2;
    uint  s1  = (h2i < 262144u && h2m > lm2) ? h2i : ls1;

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
    float lm3 = simd_max(max(a3m, b3m));
    uint ls2  = simd_min(a3m == lm3 ? a3i : b3m == lm3 ? b3i : 262144u);
    float h3m; uint h3i;
    if (hid1 != s0 && hid1 != s1) { h3m = hm1; h3i = hid1; }
    else if (hid2 != s0 && hid2 != s1) { h3m = hm2; h3i = hid2; }
    else { h3m = hm3; h3i = hid3; }
    float m3 = (h3i < 262144u && h3m > lm3) ? h3m : lm3;
    uint  s2 = (h3i < 262144u && h3m > lm3) ? h3i : ls2;

    // Global partition sum Z1 = low_sum + w_high (in exact ascending Tekken ID order)
    float temp = as_type<float>(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, as_type<float>(ctl[3]));
    float da = isfinite(m1) ? (ta.m1 - m1) * inv_t : -INFINITY;
    float db = isfinite(m1) ? (tb.m1 - m1) * inv_t : -INFINITY;
    float wa = (da >= cut) ? ta.sum * exp(da) : 0.f;
    float wb = (db >= cut) ? tb.sum * exp(db) : 0.f;
    float sum_lo = simd_sum(wa);
    float sum_hi = simd_sum(wb);
    float low_sum = sum_lo + sum_hi;

    float h_acc = 0.f;
    if (isfinite(m1)) {
        for (uint k = l; k < M; k += 32u) {
            float d = (highScores[k] - m1) * inv_t;
            if (d >= cut) h_acc += exp(d);
        }
    }
    float w_high = simd_sum(h_acc);
    float Z1 = max(low_sum + w_high, 1.f);
    float pref_a = simd_prefix_exclusive_sum(wa);
    float pref_b = sum_lo + simd_prefix_exclusive_sum(wb);

    // Exact CDF start of s0 (handles both < 65536 and >= 65536 uniformly)
    float cdf0;
    if (s0 < 65536u) {
        uint tg0 = s0 >> 10;
        float pa0 = simd_shuffle(pref_a, ushort(tg0 & 31u));
        float pb0 = simd_shuffle(pref_b, ushort(tg0 & 31u));
        float tp0 = (tg0 < 32u) ? pa0 : pb0;
        cdf0 = (tp0 + mtp_tile_cdf_before(z, s0, m1, inv_t, cut, l)) / Z1;
    } else {
        cdf0 = (low_sum + mtp_high_cdf_before(highIds, highScores, M, s0, m1, inv_t, cut, l)) / Z1;
    }

    // Exact CDF start of s1
    float cdf1;
    if (s1 < 65536u) {
        uint tg1 = s1 >> 10;
        float pa1 = simd_shuffle(pref_a, ushort(tg1 & 31u));
        float pb1 = simd_shuffle(pref_b, ushort(tg1 & 31u));
        float tp1 = (tg1 < 32u) ? pa1 : pb1;
        cdf1 = (tp1 + mtp_tile_cdf_before(z, s1, m1, inv_t, cut, l)) / Z1;
    } else {
        cdf1 = (low_sum + mtp_high_cdf_before(highIds, highScores, M, s1, m1, inv_t, cut, l)) / Z1;
    }

    // Exact u0-crossing token s_u across low tiles [0..63] and Tile 64 [highIds]
    float u0 = as_type<float>(ctl[4u + ctl[0]]);
    float target_mass = clamp(u0, 0.f, 1.f) * Z1;
    uint s_u; float z_su, cdf_su, p_su;
    if (target_mass > low_sum && w_high > 0.f) {
        mtp_high_find_u(highIds, highScores, M, low_sum, target_mass,
                        m1, inv_t, cut, Z1, s0, m1, cdf0, l,
                        s_u, z_su, cdf_su, p_su);
    } else {
        uint cand_a = (wa > 0.f && pref_a + wa >= target_mass) ? uint(l) : 64u;
        uint cand_b = (wb > 0.f && pref_b + wb >= target_mass) ? (uint(l) + 32u) : 64u;
        uint tg_u = simd_min(min(cand_a, cand_b));
        if (tg_u >= 64u && w_high > 0.f) {
            mtp_high_find_u(highIds, highScores, M, low_sum, target_mass,
                            m1, inv_t, cut, Z1, s0, m1, cdf0, l,
                            s_u, z_su, cdf_su, p_su);
        } else {
            if (tg_u >= 64u) tg_u = (s0 < 65536u) ? (s0 >> 10) : 0u;
            float pau = simd_shuffle(pref_a, ushort(tg_u & 31u));
            float pbu = simd_shuffle(pref_b, ushort(tg_u & 31u));
            float tp_u = (tg_u < 32u) ? pau : pbu;
            mtp_find_u_token(z, tg_u, tp_u, target_mass, m1, inv_t, cut, Z1, s0, m1, cdf0, l,
                             s_u, z_su, cdf_su, p_su);
        }
    }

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

// Pass 2 (s0 -> depth 2) with context high-IDs merged as virtual Tile 64.
// Uses identical CDF mode 0..3 selection logic as cf606de mtp_fork_sel2.
// Exact 8 buffer bindings (fits Step.args[8]).
kernel void mtp_fork_high2(device const MtpTileStat *tiles, device uint2 *p, R z,
                           device const uint *ctl, device uint *state,
                           constant uint *cfg, device const uint *highIds,
                           R highScores, LANE) {
    MtpTileStat ta = tiles[l];
    MtpTileStat tb = tiles[l + 32u];
    uint M = highIds[0];

    float hm1, hm2, hm3;
    uint hid1, hid2, hid3;
    mtp_high_top3(highIds, highScores, M, l, hm1, hid1, hm2, hid2, hm3, hid3);

    // Global top-1 (c0)
    float lm1 = simd_max(max(ta.m1, tb.m1));
    uint lc0 = simd_min(ta.m1 == lm1 ? ta.id1 : tb.m1 == lm1 ? tb.id1 : 262144u);
    float m1 = (hid1 < 262144u && hm1 > lm1) ? hm1 : lm1;
    uint c0  = (hid1 < 262144u && hm1 > lm1) ? hid1 : lc0;

    // Global top-2 (c1 != c0)
    float a2m = (ta.id1 == c0) ? ta.m2 : ta.m1;
    uint  a2i = (ta.id1 == c0) ? ta.id2 : ta.id1;
    float b2m = (tb.id1 == c0) ? tb.m2 : tb.m1;
    uint  b2i = (tb.id1 == c0) ? tb.id2 : tb.id1;
    float lm2 = simd_max(max(a2m, b2m));
    uint lc1  = simd_min(a2m == lm2 ? a2i : b2m == lm2 ? b2i : 262144u);
    float h2m = (c0 == hid1) ? hm2 : hm1;
    uint  h2i = (c0 == hid1) ? hid2 : hid1;
    float m2  = (h2i < 262144u && h2m > lm2) ? h2m : lm2;
    uint  c1  = (h2i < 262144u && h2m > lm2) ? h2i : lc1;

    // Global partition sum Z2 = low_sum + w_high
    float temp = as_type<float>(ctl[2]);
    float inv_t = 1.f / mtp_eff_temp(temp);
    float cut = mtp_tail_cut(temp, as_type<float>(ctl[3]));
    float da = isfinite(m1) ? (ta.m1 - m1) * inv_t : -INFINITY;
    float db = isfinite(m1) ? (tb.m1 - m1) * inv_t : -INFINITY;
    float wa = (da >= cut) ? ta.sum * exp(da) : 0.f;
    float wb = (db >= cut) ? tb.sum * exp(db) : 0.f;
    float sum_lo = simd_sum(wa);
    float sum_hi = simd_sum(wb);
    float low_sum = sum_lo + sum_hi;

    float h_acc = 0.f;
    if (isfinite(m1)) {
        for (uint k = l; k < M; k += 32u) {
            float d = (highScores[k] - m1) * inv_t;
            if (d >= cut) h_acc += exp(d);
        }
    }
    float w_high = simd_sum(h_acc);
    float Z2 = max(low_sum + w_high, 1.f);
    float pref_a = simd_prefix_exclusive_sum(wa);
    float pref_b = sum_lo + simd_prefix_exclusive_sum(wb);

    float cdf0;
    if (c0 < 65536u) {
        uint tg0 = c0 >> 10;
        float pa0 = simd_shuffle(pref_a, ushort(tg0 & 31u));
        float pb0 = simd_shuffle(pref_b, ushort(tg0 & 31u));
        float tp0 = (tg0 < 32u) ? pa0 : pb0;
        cdf0 = (tp0 + mtp_tile_cdf_before(z, c0, m1, inv_t, cut, l)) / Z2;
    } else {
        cdf0 = (low_sum + mtp_high_cdf_before(highIds, highScores, M, c0, m1, inv_t, cut, l)) / Z2;
    }

    float cdf1;
    if (c1 < 65536u) {
        uint tg1 = c1 >> 10;
        float pa1 = simd_shuffle(pref_a, ushort(tg1 & 31u));
        float pb1 = simd_shuffle(pref_b, ushort(tg1 & 31u));
        float tp1 = (tg1 < 32u) ? pa1 : pb1;
        cdf1 = (tp1 + mtp_tile_cdf_before(z, c1, m1, inv_t, cut, l)) / Z2;
    } else {
        cdf1 = (low_sum + mtp_high_cdf_before(highIds, highScores, M, c1, m1, inv_t, cut, l)) / Z2;
    }

    // Exact u1-crossing token c_u across low tiles [0..63] and Tile 64 [highIds]
    float u1 = as_type<float>(ctl[4u + ctl[0] + 1u]);
    float target_mass = clamp(u1, 0.f, 1.f) * Z2;
    uint c_u; float z_cu, cdf_cu, p_cu;
    if (target_mass > low_sum && w_high > 0.f) {
        mtp_high_find_u(highIds, highScores, M, low_sum, target_mass,
                        m1, inv_t, cut, Z2, c0, m1, cdf0, l,
                        c_u, z_cu, cdf_cu, p_cu);
    } else {
        uint cand_a = (wa > 0.f && pref_a + wa >= target_mass) ? uint(l) : 64u;
        uint cand_b = (wb > 0.f && pref_b + wb >= target_mass) ? (uint(l) + 32u) : 64u;
        uint tg_u = simd_min(min(cand_a, cand_b));
        if (tg_u >= 64u && w_high > 0.f) {
            mtp_high_find_u(highIds, highScores, M, low_sum, target_mass,
                            m1, inv_t, cut, Z2, c0, m1, cdf0, l,
                            c_u, z_cu, cdf_cu, p_cu);
        } else {
            if (tg_u >= 64u) tg_u = (c0 < 65536u) ? (c0 >> 10) : 0u;
            float pau = simd_shuffle(pref_a, ushort(tg_u & 31u));
            float pbu = simd_shuffle(pref_b, ushort(tg_u & 31u));
            float tp_u = (tg_u < 32u) ? pau : pbu;
            mtp_find_u_token(z, tg_u, tp_u, target_mass, m1, inv_t, cut, Z2, c0, m1, cdf0, l,
                             c_u, z_cu, cdf_cu, p_cu);
        }
    }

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
