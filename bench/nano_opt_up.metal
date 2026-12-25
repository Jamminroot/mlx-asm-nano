// Optimized bit-exact MXFP4 expert up projections for M5 Max (AGXG17X).
// Append after src/metal/nano.metal (reuses byte_lo, byte_hi, word_dot, Picks,
// ID, LANE, F, FOR_UNROLL). Preserves the exact FMA chain and 0,1,4,2,5,3,6,7
// block reduction order of byte_up_single / byte_up_group, plus identical
// simd_sum and tanh activation.
//
// Modes (NANO_OPT_UP=1..4 or -DNANO_OPT_UP_COMPARE experiment=0..4):
//   1: opt_up_r8_{single,group}    NR=8  (threads/2), direct packed_uchar4,
//                                  2x x reuse, 0-array streamed simd_sum,
//                                  8-lane parallel tanh, coalesced 32B y store
//   2: opt_up_r16_{single,group}   NR=16 (threads/4), direct packed_uchar4,
//                                  4x x reuse, 0-array streamed simd_sum,
//                                  16-lane parallel tanh, coalesced 64B y store
//   3: opt_up_coop8_{single,group} NR=8  (threads/2), 32-lane coalesced 128-bit
//                                  uint4 row-pair loader (816B = 51 uint4 ->
//                                  2 loads per 2 rows) into per-SIMD TG SRAM
//                                  (3.3 KB/TG, simdgroup_barrier only)
//   4: opt_up_coop8_single + opt_up_pair8_group
//                                  NR=8  (threads/2), cooperative uint4 loader
//                                  + low-register pair-sharing of duplicate
//                                  experts in grouped decode (x1 in shared TG
//                                  SRAM, 1 float4 decoded on-the-fly)

inline float opt_up_scale(uchar e) {
    // Bit-exact with e8m0_to_fp32(e) * 16384.f across all 256 uchar values:
    // e=0 -> 2^-127 * 2^14 = 2^-113 = 14<<23; e>=241 -> +inf = 255<<23.
    return as_type<float>(min(uint(e) + 14u, 255u) << 23);
}

inline float opt_up_dot1(uint4 bits, uchar e, thread const float4 *x) {
#pragma METAL fp math_mode(safe)
    float scale = opt_up_scale(e);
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

inline void opt_up_dot2(uint4 bits, uchar e, thread const float4 *x0,
                        threadgroup const float4 *x1,
                        thread float &out0, thread float &out1) {
#pragma METAL fp math_mode(safe)
    float scale = opt_up_scale(e);
    float4 w = byte_lo(bits.x);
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

// Extract the 17-byte MXFP4 block for lane l < 24 from a 408-byte (102-uint)
// row staged in threadgroup memory. Since 17 == 1 (mod 4), byte residue r = l & 3.
inline void opt_up_unpack_tg(threadgroup const uint *words, ushort l,
                             thread uint4 &bits, thread uchar &e) {
    uint wi = (uint(l) * 17u) >> 2;
    uint u0 = words[wi];
    uint u1 = words[wi + 1u];
    uint u2 = words[wi + 2u];
    uint u3 = words[wi + 3u];
    uint u4 = words[wi + 4u];
    uint r = l & 3u;
    e = uchar((u0 >> (r * 8u)) & 0xffu);
    uint s1 = ((r + 1u) & 3u) * 8u; // 8, 16, 24, 0
    uint lsh = s1 ? (32u - s1) : 0u;
    uint4 lo = (r == 3u) ? uint4(u1, u2, u3, u4) : uint4(u0, u1, u2, u3);
    uint4 hi = uint4(u1, u2, u3, u4);
    bits = s1 ? ((lo >> s1) | (hi << lsh)) : lo;
}

// Direct packed_uchar4 loads with NR-row x reuse, zero-array streaming simd_sum,
// SIMD-parallel tanh, and coalesced NR-wide output store.
template<uint NR>
inline void opt_up_direct(device const uchar *w, device const float4 *x, F y,
                          device const Picks *p, uint e, uint row, ushort l) {
    device const uchar *wrow = w + ulong(p[e / 10u].ids[e % 10u]) * 1671168ul + ulong(row) * 408ul;
    float4 in[8];
    if (l < 24) {
        device const float4 *xp = x + (e / 10u) * 192u + l * 8u;
        FOR_UNROLL(uint j = 0; j < 8; j++) in[j] = xp[j];
    }
    float my_v = 0.0f;
    FOR_UNROLL(uint r = 0; r < NR; r++) {
        float s = 0.0f;
        if (l < 24) {
            device const uchar *blk = wrow + r * 408u + l * 17u;
            device const packed_uchar4 *q = (device const packed_uchar4 *)(blk + 1);
            uint4 bits = uint4(as_type<uint>(uchar4(q[0])), as_type<uint>(uchar4(q[1])),
                               as_type<uint>(uchar4(q[2])), as_type<uint>(uchar4(q[3])));
            s = opt_up_dot1(bits, blk[0], in);
        }
        float v = simd_sum(s);
        if (l == r) my_v = v;
    }
    if (l < NR) {
        my_v = max(0.f, tanh(my_v * .0625f) * 16.f);
        y[e * 4096u + row + l] = my_v * my_v;
    }
}

// Cooperative 32-lane 128-bit coalesced row-pair loader into per-SIMD TG SRAM.
// Every row pair is 816 bytes = 51 aligned uint4s (GGUF alignment is 32B,
// expert stride 1,671,168B % 16 == 0, pair stride 816B % 16 == 0).
template<uint NR>
inline void opt_up_coop(device const uchar *w, device const float4 *x, F y,
                        device const Picks *p, uint e, uint row, ushort l,
                        threadgroup uint4 *sg_buf) {
    device const uchar *wrow = w + ulong(p[e / 10u].ids[e % 10u]) * 1671168ul + ulong(row) * 408ul;
    float4 in[8];
    if (l < 24) {
        device const float4 *xp = x + (e / 10u) * 192u + l * 8u;
        FOR_UNROLL(uint j = 0; j < 8; j++) in[j] = xp[j];
    }
    threadgroup const uint *words = (threadgroup const uint *)sg_buf;
    float my_v = 0.0f;
    FOR_UNROLL(uint r = 0; r < NR; r += 2) {
        device const uint4 *wp = (device const uint4 *)(wrow + r * 408u);
        sg_buf[l] = wp[l];
        if (l < 19) sg_buf[32u + l] = wp[32u + l];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL(uint t = 0; t < 2; t++) {
            float s = 0.0f;
            if (l < 24) {
                uint4 bits;
                uchar sc;
                opt_up_unpack_tg(words + t * 102u, l, bits, sc);
                s = opt_up_dot1(bits, sc, in);
            }
            float v = simd_sum(s);
            if (l == r + t) my_v = v;
        }
        if (r + 2u < NR) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (l < NR) {
        my_v = max(0.f, tanh(my_v * .0625f) * 16.f);
        y[e * 4096u + row + l] = my_v * my_v;
    }
}

// Mode 1: NR=8 direct (threads = routes * 4096 * 4, group = 128)
kernel void opt_up_r8_single(device const uchar *w, device const float4 *x, F y,
                             device const Picks *p, ID, LANE) {
    uint row = (i / 32u) * 8u;
    opt_up_direct<8>(w, x, y, p, row / 4096u, row % 4096u, l);
}
kernel void opt_up_r8_group(device const uchar *w, device const float4 *x, F y,
                            device const Picks *p, device const uint *order, ID, LANE) {
    uint row = (i / 32u) * 8u;
    opt_up_direct<8>(w, x, y, p, order[row / 4096u], row % 4096u, l);
}

// Mode 2: NR=16 direct (threads = routes * 4096 * 2, group = 128)
kernel void opt_up_r16_single(device const uchar *w, device const float4 *x, F y,
                              device const Picks *p, ID, LANE) {
    uint row = (i / 32u) * 16u;
    opt_up_direct<16>(w, x, y, p, row / 4096u, row % 4096u, l);
}
kernel void opt_up_r16_group(device const uchar *w, device const float4 *x, F y,
                             device const Picks *p, device const uint *order, ID, LANE) {
    uint row = (i / 32u) * 16u;
    opt_up_direct<16>(w, x, y, p, order[row / 4096u], row % 4096u, l);
}

// Mode 3: NR=8 cooperative uint4 row-pair loader (threads = routes * 4096 * 4, group = 128)
kernel void opt_up_coop8_single(device const uchar *w, device const float4 *x, F y,
                                device const Picks *p, ID,
                                ushort sg [[simdgroup_index_in_threadgroup]], LANE) {
    threadgroup uint4 tg_rows[4][52];
    uint row = (i / 32u) * 8u;
    opt_up_coop<8>(w, x, y, p, row / 4096u, row % 4096u, l, tg_rows[sg]);
}
kernel void opt_up_coop8_group(device const uchar *w, device const float4 *x, F y,
                               device const Picks *p, device const uint *order, ID,
                               ushort sg [[simdgroup_index_in_threadgroup]], LANE) {
    threadgroup uint4 tg_rows[4][52];
    uint row = (i / 32u) * 8u;
    opt_up_coop<8>(w, x, y, p, order[row / 4096u], row % 4096u, l, tg_rows[sg]);
}

// Mode 4 (grouped): NR=8 cooperative uint4 loader + low-register pair sharing.
// Every 128-thread TG owns 32 rows of one route slot (4096 % 32 == 0), so slot,
// before, paired, and expert are uniform across the whole threadgroup.
kernel void opt_up_pair8_group(device const uchar *w, device const float4 *x, F y,
                               device const Picks *p, device const uint *order,
                               ID, uint size [[threads_per_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]], LANE) {
    threadgroup uint4 tg_rows[4][52];
    threadgroup float4 tg_x1[192];
    uint row_global = (i / 32u) * 8u;
    uint slot = row_global / 4096u;
    uint row = row_global % 4096u;
    uint routes = size / 16384u; // 4096 * 32 / 8 = 16384 threads per route
    uint e0 = order[slot];
    uint expert = p[e0 / 10u].ids[e0 % 10u];

    uint before = 0;
    while (before < slot) {
        uint ep = order[slot - 1u - before];
        if (p[ep / 10u].ids[ep % 10u] != expert) break;
        before++;
    }
    if (before & 1u) return;

    bool paired = false;
    uint e1 = 0;
    if (slot + 1u < routes) {
        uint en = order[slot + 1u];
        if (p[en / 10u].ids[en % 10u] == expert) {
            paired = true;
            e1 = en;
        }
    }

    if (!paired) {
        opt_up_coop<8>(w, x, y, p, e0, row, l, tg_rows[sg]);
        return;
    }

    // Load second route's activation once per 128-thread TG into shared SRAM (3 KB).
    device const float4 *x1_src = x + (e1 / 10u) * 192u;
    tg_x1[tid] = x1_src[tid];
    if (tid < 64u) tg_x1[128u + tid] = x1_src[128u + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar *wrow = w + ulong(expert) * 1671168ul + ulong(row) * 408ul;
    float4 in0[8];
    if (l < 24) {
        device const float4 *x0_src = x + (e0 / 10u) * 192u + l * 8u;
        FOR_UNROLL(uint j = 0; j < 8; j++) in0[j] = x0_src[j];
    }
    threadgroup uint4 *sg_buf = tg_rows[sg];
    threadgroup const uint *words = (threadgroup const uint *)sg_buf;
    float my_v0 = 0.0f, my_v1 = 0.0f;

    FOR_UNROLL(uint r = 0; r < 8; r += 2) {
        device const uint4 *wp = (device const uint4 *)(wrow + r * 408u);
        sg_buf[l] = wp[l];
        if (l < 19) sg_buf[32u + l] = wp[32u + l];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL(uint t = 0; t < 2; t++) {
            float s0 = 0.0f, s1 = 0.0f;
            if (l < 24) {
                uint4 bits;
                uchar sc;
                opt_up_unpack_tg(words + t * 102u, l, bits, sc);
                opt_up_dot2(bits, sc, in0, tg_x1 + l * 8u, s0, s1);
            }
            float v0 = simd_sum(s0);
            float v1 = simd_sum(s1);
            if (l == r + t) { my_v0 = v0; my_v1 = v1; }
        }
        if (r + 2u < 8u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (l < 8) {
        my_v0 = max(0.f, tanh(my_v0 * .0625f) * 16.f);
        my_v1 = max(0.f, tanh(my_v1 * .0625f) * 16.f);
        y[e0 * 4096u + row + l] = my_v0 * my_v0;
        y[e1 * 4096u + row + l] = my_v1 * my_v1;
    }
}
