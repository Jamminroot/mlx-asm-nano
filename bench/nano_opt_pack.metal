// Bit-exact optimized MXFP4 down-weight transposer (sp_tile_pack replacement)
// for M5 Max startup (28 x 855.6 MB read + 855.6 MB write = 47.9 GB total).
// Append after src/metal/nano_sparse.metal (uses block_mxfp4, FOR_UNROLL, ID).
//
// Modes (NANO_OPT_PACK=1..4):
//   1: sp_pack_swar    (128x8, group=256, 10.0 KB TG SRAM -> 3x occupancy)
//                      packed_uchar4 loads (20 vs 68), SWAR 2-for-1 nibble pack,
//                      bank-conflict-free half-tile reused for scales/lo/hi,
//                      4 coalesced 128-bit uint4 stores (8x fewer stores).
//   2: sp_pack_coop8   (128x8, group=256, 25.25 KB TG SRAM)
//                      100% coalesced aligned 64-bit uint2 row-contiguous loader
//                      (4 passes x 32 rows, 8.5 loads/thread), SWAR pack,
//                      bank-conflict-free tile, 4 coalesced uint4 stores.
//   3: sp_pack_coop4   (128x4, group=128, 12.6 KB TG SRAM -> 2x occupancy)
//                      100% coalesced aligned 32-bit uint row-contiguous loader
//                      (4 passes x 32 rows), SWAR pack, bank-conflict-free tile,
//                      4 coalesced uint4 stores.
//   4: sp_pack_direct  (128x8, group=256, 0 B TG SRAM, 0 barriers -> max occ)
//                      1 SIMD group per MX block, 32 lanes = 32 row quads,
//                      packed_uchar4 loads + SWAR pack, direct coalesced stores.

inline void sp_swar4(uint a0, uint a1, uint a2, uint a3,
                     thread uint &lo02, thread uint &lo13,
                     thread uint &hi02, thread uint &hi13) {
    lo02 = (a0 & 0x000f000fu) | ((a1 & 0x000f000fu) << 4)
         | ((a2 & 0x000f000fu) << 8) | ((a3 & 0x000f000fu) << 12);
    uint b0 = a0 >> 8, b1 = a1 >> 8, b2 = a2 >> 8, b3 = a3 >> 8;
    lo13 = (b0 & 0x000f000fu) | ((b1 & 0x000f000fu) << 4)
         | ((b2 & 0x000f000fu) << 8) | ((b3 & 0x000f000fu) << 12);
    uint c0 = a0 >> 4, c1 = a1 >> 4, c2 = a2 >> 4, c3 = a3 >> 4;
    hi02 = (c0 & 0x000f000fu) | ((c1 & 0x000f000fu) << 4)
         | ((c2 & 0x000f000fu) << 8) | ((c3 & 0x000f000fu) << 12);
    uint d0 = a0 >> 12, d1 = a1 >> 12, d2 = a2 >> 12, d3 = a3 >> 12;
    hi13 = (d0 & 0x000f000fu) | ((d1 & 0x000f000fu) << 4)
         | ((d2 & 0x000f000fu) << 8) | ((d3 & 0x000f000fu) << 12);
}

inline uint sp_load_u32(device const uchar *p) {
    device const packed_uchar4 *q = (device const packed_uchar4 *)p;
    return as_type<uint>(uchar4(q[0]));
}

inline uint sp_tg_u32(threadgroup const uint *rw, uint bo) {
    uint wi = bo >> 2;
    uint sh = (bo & 3u) * 8u;
    if (!sh) return rw[wi];
    return (rw[wi] >> sh) | (rw[wi + 1u] << (32u - sh));
}

inline uchar sp_tg_u8(threadgroup const uint *rw, uint bo) {
    return uchar((rw[bo >> 2] >> ((bo & 3u) * 8u)) & 0xffu);
}

// Mode 1: 10 KB half-tile SRAM (reused for scales -> lo -> hi), zero bank conflicts,
// 16-byte-aligned uint4 coalesced output stores. Same threads = blocks/4, group = 256.
kernel void sp_pack_swar(device const block_mxfp4 *w, device ushort *q,
                         device uchar4 *ex, ID) {
    // 16 channels x 8 blocks x 40 ushorts (stride 80B = 20 banks -> all 8 blocks distinct!)
    threadgroup uint4 tile_u4[16 * 40];
    threadgroup ushort *tile = (threadgroup ushort *)tile_u4;
    threadgroup uchar4 *scales = (threadgroup uchar4 *)tile_u4;

    uint group = i / 256u, t = i % 256u, chunk = group % 16u, rows = group / 16u;
    uint b = t % 8u, r = t / 8u;
    uint at = (rows * 128u + 4u * r) * 128u + chunk * 8u + b;

    device const uchar *p0 = (device const uchar *)(w + at);
    device const uchar *p1 = (device const uchar *)(w + at + 128u);
    device const uchar *p2 = (device const uchar *)(w + at + 256u);
    device const uchar *p3 = (device const uchar *)(w + at + 384u);

    scales[b * 32u + r] = uchar4(p0[0], p1[0], p2[0], p3[0]);
    uint4 a0, a1, a2, a3;
    a0.x = sp_load_u32(p0 + 1);  a0.y = sp_load_u32(p0 + 5);
    a0.z = sp_load_u32(p0 + 9);  a0.w = sp_load_u32(p0 + 13);
    a1.x = sp_load_u32(p1 + 1);  a1.y = sp_load_u32(p1 + 5);
    a1.z = sp_load_u32(p1 + 9);  a1.w = sp_load_u32(p1 + 13);
    a2.x = sp_load_u32(p2 + 1);  a2.y = sp_load_u32(p2 + 5);
    a2.z = sp_load_u32(p2 + 9);  a2.w = sp_load_u32(p2 + 13);
    a3.x = sp_load_u32(p3 + 1);  a3.y = sp_load_u32(p3 + 5);
    a3.z = sp_load_u32(p3 + 9);  a3.w = sp_load_u32(p3 + 13);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b_out = t / 32u, lane = t % 32u, range = rows % 6u;
    uint mx = (rows / 6u) * 128u + chunk * 8u + b_out;
    ex[mx * 192u + range * 32u + lane] = scales[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot = b * 40u + r;
    uint q4 = lane & 3u, j_lo = lane >> 2;
    device uint4 *q_u4 = (device uint4 *)(q + (mx * 6u + range) * 1024u);

    // Phase 1: low nibbles (j = 0..15)
    FOR_UNROLL(uint g = 0; g < 4; g++) {
        uint v0 = a0[g], v1 = a1[g], v2 = a2[g], v3 = a3[g];
        uint lo02 = (v0 & 0x000f000fu) | ((v1 & 0x000f000fu) << 4)
                  | ((v2 & 0x000f000fu) << 8) | ((v3 & 0x000f000fu) << 12);
        uint x0 = v0 >> 8, x1 = v1 >> 8, x2 = v2 >> 8, x3 = v3 >> 8;
        uint lo13 = (x0 & 0x000f000fu) | ((x1 & 0x000f000fu) << 4)
                  | ((x2 & 0x000f000fu) << 8) | ((x3 & 0x000f000fu) << 12);
        tile[(4u * g + 0u) * 320u + slot] = ushort(lo02);
        tile[(4u * g + 1u) * 320u + slot] = ushort(lo13);
        tile[(4u * g + 2u) * 320u + slot] = ushort(lo02 >> 16);
        tile[(4u * g + 3u) * 320u + slot] = ushort(lo13 >> 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_u4[lane]       = tile_u4[j_lo * 40u + b_out * 5u + q4];
    q_u4[32u + lane] = tile_u4[(8u + j_lo) * 40u + b_out * 5u + q4];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: high nibbles (j = 16..31)
    FOR_UNROLL(uint g = 0; g < 4; g++) {
        uint v0 = a0[g] >> 4, v1 = a1[g] >> 4, v2 = a2[g] >> 4, v3 = a3[g] >> 4;
        uint hi02 = (v0 & 0x000f000fu) | ((v1 & 0x000f000fu) << 4)
                  | ((v2 & 0x000f000fu) << 8) | ((v3 & 0x000f000fu) << 12);
        uint x0 = v0 >> 8, x1 = v1 >> 8, x2 = v2 >> 8, x3 = v3 >> 8;
        uint hi13 = (x0 & 0x000f000fu) | ((x1 & 0x000f000fu) << 4)
                  | ((x2 & 0x000f000fu) << 8) | ((x3 & 0x000f000fu) << 12);
        tile[(4u * g + 0u) * 320u + slot] = ushort(hi02);
        tile[(4u * g + 1u) * 320u + slot] = ushort(hi13);
        tile[(4u * g + 2u) * 320u + slot] = ushort(hi02 >> 16);
        tile[(4u * g + 3u) * 320u + slot] = ushort(hi13 >> 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_u4[64u + lane] = tile_u4[j_lo * 40u + b_out * 5u + q4];
    q_u4[96u + lane] = tile_u4[(8u + j_lo) * 40u + b_out * 5u + q4];
}

// Mode 2: 100% coalesced aligned 64-bit uint2 row-contiguous input loader
// (4 passes x 32 rows into 4.35 KB raw buffer), SWAR pack, bank-conflict-free
// tile, 4 coalesced uint4 stores. Same threads = blocks/4, group = 256.
kernel void sp_pack_coop8(device const block_mxfp4 *w, device ushort *q,
                          device uchar4 *ex, ID) {
    threadgroup uint2 raw[32][17];   // 32 rows x 136 B = 4,352 B
    threadgroup uint4 tile_u4[32 * 40]; // 20,480 B (zero bank conflicts)
    threadgroup uchar4 scales[256];  // 1,024 B
    threadgroup ushort *tile = (threadgroup ushort *)tile_u4;

    uint group = i / 256u, t = i % 256u, chunk = group % 16u, rows = group / 16u;
    // Row stride = 128*17 = 2176 B = 272 uint2s; chunk stride = 8*17 = 136 B = 17 uint2s.
    device const uint2 *w_tile = (device const uint2 *)w + ulong(rows * 128u) * 272ul + chunk * 17u;

    uint rr = t >> 4, cc = t & 15u;          // 16 rows x 16 uint2s (128B cache-line burst!)
    uint ub = t >> 5, uq = (t >> 2) & 7u, ug = t & 3u; // 8 blocks x 8 quads x 4 groups = 256
    uint bo = ub * 17u + 1u + ug * 4u;

    FOR_UNROLL(uint pass = 0; pass < 4; pass++) {
        uint rbase = pass * 32u;
        raw[rr][cc]       = w_tile[(rbase + rr) * 272u + cc];
        raw[16u + rr][cc] = w_tile[(rbase + 16u + rr) * 272u + cc];
        if (t < 32u) raw[t][16u] = w_tile[(rbase + t) * 272u + 16u];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const uint *rw0 = (threadgroup const uint *)(raw[uq * 4u + 0u]);
        threadgroup const uint *rw1 = (threadgroup const uint *)(raw[uq * 4u + 1u]);
        threadgroup const uint *rw2 = (threadgroup const uint *)(raw[uq * 4u + 2u]);
        threadgroup const uint *rw3 = (threadgroup const uint *)(raw[uq * 4u + 3u]);

        uint r_out = pass * 8u + uq;
        if (!ug) {
            uint ebo = ub * 17u;
            scales[ub * 32u + r_out] = uchar4(sp_tg_u8(rw0, ebo), sp_tg_u8(rw1, ebo),
                                              sp_tg_u8(rw2, ebo), sp_tg_u8(rw3, ebo));
        }
        uint lo02, lo13, hi02, hi13;
        sp_swar4(sp_tg_u32(rw0, bo), sp_tg_u32(rw1, bo),
                 sp_tg_u32(rw2, bo), sp_tg_u32(rw3, bo),
                 lo02, lo13, hi02, hi13);
        uint slot = ub * 40u + r_out;
        tile[(4u * ug + 0u) * 320u + slot] = ushort(lo02);
        tile[(4u * ug + 1u) * 320u + slot] = ushort(lo13);
        tile[(4u * ug + 2u) * 320u + slot] = ushort(lo02 >> 16);
        tile[(4u * ug + 3u) * 320u + slot] = ushort(lo13 >> 16);
        tile[(16u + 4u * ug + 0u) * 320u + slot] = ushort(hi02);
        tile[(16u + 4u * ug + 1u) * 320u + slot] = ushort(hi13);
        tile[(16u + 4u * ug + 2u) * 320u + slot] = ushort(hi02 >> 16);
        tile[(16u + 4u * ug + 3u) * 320u + slot] = ushort(hi13 >> 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint b_out = t / 32u, lane = t % 32u, range = rows % 6u;
    uint mx = (rows / 6u) * 128u + chunk * 8u + b_out;
    ex[mx * 192u + range * 32u + lane] = scales[t];

    uint q4 = lane & 3u, j_lo = lane >> 2;
    device uint4 *q_u4 = (device uint4 *)(q + (mx * 6u + range) * 1024u);
    FOR_UNROLL(uint k = 0; k < 4; k++) {
        q_u4[k * 32u + lane] = tile_u4[(k * 8u + j_lo) * 40u + b_out * 5u + q4];
    }
}

// Mode 3: 12.6 KB TG SRAM (2x occupancy!) + 100% coalesced aligned 32-bit uint
// row-contiguous loader (128 rows x 4 MX blocks), SWAR pack, bank-conflict-free
// tile, 4 coalesced uint4 stores. Same threads = blocks/4, group = 128!
kernel void sp_pack_coop4(device const block_mxfp4 *w, device ushort *q,
                          device uchar4 *ex, ID) {
    threadgroup uint raw[32][17];    // 32 rows x 68 B = 2,176 B
    threadgroup uint4 tile_u4[32 * 20]; // 10,240 B (4 blocks x 5 uint4 = 20 uint4/ch)
    threadgroup uchar4 scales[128];  // 512 B; total = 12,928 B (< 16 KB!)
    threadgroup ushort *tile = (threadgroup ushort *)tile_u4;

    uint group = i / 128u, t = i % 128u, chunk4 = group % 32u, rows = group / 32u;
    // Row stride = 2176 B = 544 uints; chunk4 stride = 4*17 = 68 B = 17 uints.
    device const uint *w_tile = (device const uint *)w + ulong(rows * 128u) * 544ul + chunk4 * 17u;

    uint rr = t >> 4, cc = t & 15u;          // 8 rows x 16 uints (64B contiguous per row)
    uint ub = t >> 5, uq = (t >> 2) & 7u, ug = t & 3u; // 4 blocks x 8 quads x 4 groups = 128
    uint bo = ub * 17u + 1u + ug * 4u;

    FOR_UNROLL(uint pass = 0; pass < 4; pass++) {
        uint rbase = pass * 32u;
        raw[rr][cc]       = w_tile[(rbase + rr) * 544u + cc];
        raw[8u + rr][cc]  = w_tile[(rbase + 8u + rr) * 544u + cc];
        raw[16u + rr][cc] = w_tile[(rbase + 16u + rr) * 544u + cc];
        raw[24u + rr][cc] = w_tile[(rbase + 24u + rr) * 544u + cc];
        if (t < 32u) raw[t][16u] = w_tile[(rbase + t) * 544u + 16u];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const uint *rw0 = raw[uq * 4u + 0u];
        threadgroup const uint *rw1 = raw[uq * 4u + 1u];
        threadgroup const uint *rw2 = raw[uq * 4u + 2u];
        threadgroup const uint *rw3 = raw[uq * 4u + 3u];

        uint r_out = pass * 8u + uq;
        if (!ug) {
            uint ebo = ub * 17u;
            scales[ub * 32u + r_out] = uchar4(sp_tg_u8(rw0, ebo), sp_tg_u8(rw1, ebo),
                                              sp_tg_u8(rw2, ebo), sp_tg_u8(rw3, ebo));
        }
        uint lo02, lo13, hi02, hi13;
        sp_swar4(sp_tg_u32(rw0, bo), sp_tg_u32(rw1, bo),
                 sp_tg_u32(rw2, bo), sp_tg_u32(rw3, bo),
                 lo02, lo13, hi02, hi13);
        uint slot = ub * 40u + r_out;
        tile[(4u * ug + 0u) * 160u + slot] = ushort(lo02);
        tile[(4u * ug + 1u) * 160u + slot] = ushort(lo13);
        tile[(4u * ug + 2u) * 160u + slot] = ushort(lo02 >> 16);
        tile[(4u * ug + 3u) * 160u + slot] = ushort(lo13 >> 16);
        tile[(16u + 4u * ug + 0u) * 160u + slot] = ushort(hi02);
        tile[(16u + 4u * ug + 1u) * 160u + slot] = ushort(hi13);
        tile[(16u + 4u * ug + 2u) * 160u + slot] = ushort(hi02 >> 16);
        tile[(16u + 4u * ug + 3u) * 160u + slot] = ushort(hi13 >> 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint b_out = t / 32u, lane = t % 32u, range = rows % 6u;
    uint mx = (rows / 6u) * 128u + chunk4 * 4u + b_out;
    ex[mx * 192u + range * 32u + lane] = scales[t];

    uint q4 = lane & 3u, j_lo = lane >> 2;
    device uint4 *q_u4 = (device uint4 *)(q + (mx * 6u + range) * 1024u);
    FOR_UNROLL(uint k = 0; k < 4; k++) {
        q_u4[k * 32u + lane] = tile_u4[(k * 8u + j_lo) * 20u + b_out * 5u + q4];
    }
}

// Mode 4: ZERO threadgroup memory, ZERO barriers, maximum occupancy.
// Each SIMD group owns 1 MX block x 128 rows (32 lanes = 32 row quads).
// Same threads = blocks/4, group = 256.
kernel void sp_pack_direct(device const block_mxfp4 *w, device ushort *q,
                           device uchar4 *ex, ID) {
    uint group = i / 256u, t = i % 256u, chunk = group % 16u, rows = group / 16u;
    uint b = t / 32u, r = t % 32u;
    uint at = (rows * 128u + 4u * r) * 128u + chunk * 8u + b;
    uint mx = (rows / 6u) * 128u + chunk * 8u + b;
    uint range = rows % 6u;

    device const uchar *p0 = (device const uchar *)(w + at);
    device const uchar *p1 = (device const uchar *)(w + at + 128u);
    device const uchar *p2 = (device const uchar *)(w + at + 256u);
    device const uchar *p3 = (device const uchar *)(w + at + 384u);

    ex[mx * 192u + range * 32u + r] = uchar4(p0[0], p1[0], p2[0], p3[0]);
    device ushort *qdst = q + (mx * 6u + range) * 1024u + r;

    FOR_UNROLL(uint g = 0; g < 4; g++) {
        uint off = 1u + g * 4u;
        uint lo02, lo13, hi02, hi13;
        sp_swar4(sp_load_u32(p0 + off), sp_load_u32(p1 + off),
                 sp_load_u32(p2 + off), sp_load_u32(p3 + off),
                 lo02, lo13, hi02, hi13);
        qdst[(4u * g + 0u) * 32u] = ushort(lo02);
        qdst[(4u * g + 1u) * 32u] = ushort(lo13);
        qdst[(4u * g + 2u) * 32u] = ushort(lo02 >> 16);
        qdst[(4u * g + 3u) * 32u] = ushort(lo13 >> 16);
        qdst[(16u + 4u * g + 0u) * 32u] = ushort(hi02);
        qdst[(16u + 4u * g + 1u) * 32u] = ushort(hi13);
        qdst[(16u + 4u * g + 2u) * 32u] = ushort(hi02 >> 16);
        qdst[(16u + 4u * g + 3u) * 32u] = ushort(hi13 >> 16);
    }
}
