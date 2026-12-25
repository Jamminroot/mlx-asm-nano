// CPU-only bit-exact simulator & verifier for bench/nano_opt_pack.metal.
// Executes reference sp_tile_pack and all 4 optimized Metal kernels
// (sp_pack_swar, sp_pack_coop8, sp_pack_coop4, sp_pack_direct) thread-by-thread
// with exact threadgroup SRAM staging, SWAR packing, alignment checks, and
// 128-bit uint4 output stores. Zero GPU calls.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct BlockMXFP4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(BlockMXFP4) == 17, "MXFP4 block size");

struct Uchar4 { uint8_t x, y, z, w; };
struct Uint2  { uint32_t x, y; };
struct Uint4  { uint32_t x, y, z, w; };

static inline uint32_t load_u32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
static inline uint32_t tg_u32(const uint32_t *rw, uint32_t bo) {
    uint32_t wi = bo >> 2;
    uint32_t sh = (bo & 3u) * 8u;
    if (!sh) return rw[wi];
    return (rw[wi] >> sh) | (rw[wi + 1u] << (32u - sh));
}
static inline uint8_t tg_u8(const uint32_t *rw, uint32_t bo) {
    return uint8_t((rw[bo >> 2] >> ((bo & 3u) * 8u)) & 0xffu);
}
static inline void sp_swar4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                            uint32_t &lo02, uint32_t &lo13,
                            uint32_t &hi02, uint32_t &hi13) {
    lo02 = (a0 & 0x000f000fu) | ((a1 & 0x000f000fu) << 4)
         | ((a2 & 0x000f000fu) << 8) | ((a3 & 0x000f000fu) << 12);
    uint32_t b0 = a0 >> 8, b1 = a1 >> 8, b2 = a2 >> 8, b3 = a3 >> 8;
    lo13 = (b0 & 0x000f000fu) | ((b1 & 0x000f000fu) << 4)
         | ((b2 & 0x000f000fu) << 8) | ((b3 & 0x000f000fu) << 12);
    uint32_t c0 = a0 >> 4, c1 = a1 >> 4, c2 = a2 >> 4, c3 = a3 >> 4;
    hi02 = (c0 & 0x000f000fu) | ((c1 & 0x000f000fu) << 4)
         | ((c2 & 0x000f000fu) << 8) | ((c3 & 0x000f000fu) << 12);
    uint32_t d0 = a0 >> 12, d1 = a1 >> 12, d2 = a2 >> 12, d3 = a3 >> 12;
    hi13 = (d0 & 0x000f000fu) | ((d1 & 0x000f000fu) << 4)
         | ((d2 & 0x000f000fu) << 8) | ((d3 & 0x000f000fu) << 12);
}

// Reference: exact sp_tile_pack from src/metal/nano_sparse.metal:10-30
static void sim_ref(const BlockMXFP4 *w, uint16_t *q, Uchar4 *ex, uint32_t experts) {
    uint32_t groups = experts * 96u;
    for (uint32_t group = 0; group < groups; group++) {
        uint16_t tile[32 * 256];
        Uchar4 scales[256];
        uint32_t chunk = group % 16u, rows = group / 16u;
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b = t % 8u, r = t / 8u, slot = b * 32u + r;
            uint32_t at = (rows * 128u + 4u * r) * 128u + chunk * 8u + b;
            scales[slot] = {w[at].e, w[at + 128].e, w[at + 256].e, w[at + 384].e};
            for (uint32_t j = 0; j < 16u; j++) {
                uint32_t a0 = w[at].qs[j], a1 = w[at + 128].qs[j], a2 = w[at + 256].qs[j], a3 = w[at + 384].qs[j];
                tile[j * 256u + slot] = uint16_t((a0 & 15u) | ((a1 & 15u) << 4) | ((a2 & 15u) << 8) | ((a3 & 15u) << 12));
                tile[(j + 16u) * 256u + slot] = uint16_t((a0 >> 4) | ((a1 >> 4) << 4) | ((a2 >> 4) << 8) | ((a3 >> 4) << 12));
            }
        }
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t mx = (rows / 6u) * 128u + chunk * 8u + t / 32u;
            uint32_t lane = t % 32u, range = rows % 6u;
            ex[mx * 192u + range * 32u + lane] = scales[t];
            uint32_t base = (mx * 6u + range) * 1024u + lane;
            for (uint32_t j = 0; j < 32u; j++) q[base + j * 32u] = tile[j * 256u + t];
        }
    }
}

// Mode 1: sp_pack_swar
static void sim_swar(const BlockMXFP4 *w, uint16_t *q, Uchar4 *ex, uint32_t experts, bool mutate = false) {
    uint32_t groups = experts * 96u;
    for (uint32_t group = 0; group < groups; group++) {
        alignas(16) Uint4 tile_u4[16 * 40];
        uint16_t *tile = reinterpret_cast<uint16_t *>(tile_u4);
        Uchar4 *scales = reinterpret_cast<Uchar4 *>(tile_u4);
        uint32_t chunk = group % 16u, rows = group / 16u;
        uint32_t a0s[256][4], a1s[256][4], a2s[256][4], a3s[256][4];
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b = t % 8u, r = t / 8u;
            uint32_t at = (rows * 128u + 4u * r) * 128u + chunk * 8u + b;
            const uint8_t *p0 = reinterpret_cast<const uint8_t *>(w + at);
            const uint8_t *p1 = reinterpret_cast<const uint8_t *>(w + at + 128u);
            const uint8_t *p2 = reinterpret_cast<const uint8_t *>(w + at + 256u);
            const uint8_t *p3 = reinterpret_cast<const uint8_t *>(w + at + 384u);
            scales[b * 32u + r] = {p0[0], p1[0], p2[0], p3[0]};
            for (uint32_t g = 0; g < 4; g++) {
                a0s[t][g] = load_u32(p0 + 1 + g * 4);
                a1s[t][g] = load_u32(p1 + 1 + g * 4);
                a2s[t][g] = load_u32(p2 + 1 + g * 4);
                a3s[t][g] = load_u32(p3 + 1 + g * 4);
            }
        }
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b_out = t / 32u, lane = t % 32u, range = rows % 6u;
            uint32_t mx = (rows / 6u) * 128u + chunk * 8u + b_out;
            ex[mx * 192u + range * 32u + lane] = scales[t];
        }
        // Phase 1: low nibbles
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b = t % 8u, r = t / 8u, slot = b * 40u + r;
            for (uint32_t g = 0; g < 4; g++) {
                uint32_t lo02, lo13, hi02, hi13;
                sp_swar4(a0s[t][g], a1s[t][g], a2s[t][g], a3s[t][g], lo02, lo13, hi02, hi13);
                if (mutate && group == 0 && t == 0 && g == 0) lo02 ^= 1u;
                tile[(4u * g + 0u) * 320u + slot] = uint16_t(lo02);
                tile[(4u * g + 1u) * 320u + slot] = uint16_t(lo13);
                tile[(4u * g + 2u) * 320u + slot] = uint16_t(lo02 >> 16);
                tile[(4u * g + 3u) * 320u + slot] = uint16_t(lo13 >> 16);
            }
        }
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b_out = t / 32u, lane = t % 32u, range = rows % 6u;
            uint32_t mx = (rows / 6u) * 128u + chunk * 8u + b_out;
            uint32_t q4 = lane & 3u, j_lo = lane >> 2;
            Uint4 *q_u4 = reinterpret_cast<Uint4 *>(q + (mx * 6u + range) * 1024u);
            q_u4[lane]       = tile_u4[j_lo * 40u + b_out * 5u + q4];
            q_u4[32u + lane] = tile_u4[(8u + j_lo) * 40u + b_out * 5u + q4];
        }
        // Phase 2: high nibbles
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b = t % 8u, r = t / 8u, slot = b * 40u + r;
            for (uint32_t g = 0; g < 4; g++) {
                uint32_t lo02, lo13, hi02, hi13;
                sp_swar4(a0s[t][g], a1s[t][g], a2s[t][g], a3s[t][g], lo02, lo13, hi02, hi13);
                tile[(4u * g + 0u) * 320u + slot] = uint16_t(hi02);
                tile[(4u * g + 1u) * 320u + slot] = uint16_t(hi13);
                tile[(4u * g + 2u) * 320u + slot] = uint16_t(hi02 >> 16);
                tile[(4u * g + 3u) * 320u + slot] = uint16_t(hi13 >> 16);
            }
        }
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b_out = t / 32u, lane = t % 32u, range = rows % 6u;
            uint32_t mx = (rows / 6u) * 128u + chunk * 8u + b_out;
            uint32_t q4 = lane & 3u, j_lo = lane >> 2;
            Uint4 *q_u4 = reinterpret_cast<Uint4 *>(q + (mx * 6u + range) * 1024u);
            q_u4[64u + lane] = tile_u4[j_lo * 40u + b_out * 5u + q4];
            q_u4[96u + lane] = tile_u4[(8u + j_lo) * 40u + b_out * 5u + q4];
        }
    }
}

// Mode 2: sp_pack_coop8
static void sim_coop8(const BlockMXFP4 *w, uint16_t *q, Uchar4 *ex, uint32_t experts) {
    uint32_t groups = experts * 96u;
    const Uint2 *w_u2 = reinterpret_cast<const Uint2 *>(w);
    for (uint32_t group = 0; group < groups; group++) {
        Uint2 raw[32][17];
        alignas(16) Uint4 tile_u4[32 * 40];
        Uchar4 scales[256];
        uint16_t *tile = reinterpret_cast<uint16_t *>(tile_u4);
        uint32_t chunk = group % 16u, rows = group / 16u;
        const Uint2 *w_tile = w_u2 + uint64_t(rows * 128u) * 272ull + chunk * 17u;
        for (uint32_t pass = 0; pass < 4u; pass++) {
            uint32_t rbase = pass * 32u;
            for (uint32_t t = 0; t < 256u; t++) {
                uint32_t rr = t >> 4, cc = t & 15u;
                raw[rr][cc]       = w_tile[(rbase + rr) * 272u + cc];
                raw[16u + rr][cc] = w_tile[(rbase + 16u + rr) * 272u + cc];
                if (t < 32u) raw[t][16u] = w_tile[(rbase + t) * 272u + 16u];
            }
            for (uint32_t t = 0; t < 256u; t++) {
                uint32_t ub = t >> 5, uq = (t >> 2) & 7u, ug = t & 3u;
                uint32_t bo = ub * 17u + 1u + ug * 4u;
                const uint32_t *rw0 = reinterpret_cast<const uint32_t *>(raw[uq * 4u + 0u]);
                const uint32_t *rw1 = reinterpret_cast<const uint32_t *>(raw[uq * 4u + 1u]);
                const uint32_t *rw2 = reinterpret_cast<const uint32_t *>(raw[uq * 4u + 2u]);
                const uint32_t *rw3 = reinterpret_cast<const uint32_t *>(raw[uq * 4u + 3u]);
                uint32_t r_out = pass * 8u + uq;
                if (!ug) {
                    uint32_t ebo = ub * 17u;
                    scales[ub * 32u + r_out] = {tg_u8(rw0, ebo), tg_u8(rw1, ebo), tg_u8(rw2, ebo), tg_u8(rw3, ebo)};
                }
                uint32_t lo02, lo13, hi02, hi13;
                sp_swar4(tg_u32(rw0, bo), tg_u32(rw1, bo), tg_u32(rw2, bo), tg_u32(rw3, bo), lo02, lo13, hi02, hi13);
                uint32_t slot = ub * 40u + r_out;
                tile[(4u * ug + 0u) * 320u + slot] = uint16_t(lo02);
                tile[(4u * ug + 1u) * 320u + slot] = uint16_t(lo13);
                tile[(4u * ug + 2u) * 320u + slot] = uint16_t(lo02 >> 16);
                tile[(4u * ug + 3u) * 320u + slot] = uint16_t(lo13 >> 16);
                tile[(16u + 4u * ug + 0u) * 320u + slot] = uint16_t(hi02);
                tile[(16u + 4u * ug + 1u) * 320u + slot] = uint16_t(hi13);
                tile[(16u + 4u * ug + 2u) * 320u + slot] = uint16_t(hi02 >> 16);
                tile[(16u + 4u * ug + 3u) * 320u + slot] = uint16_t(hi13 >> 16);
            }
        }
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b_out = t / 32u, lane = t % 32u, range = rows % 6u;
            uint32_t mx = (rows / 6u) * 128u + chunk * 8u + b_out;
            ex[mx * 192u + range * 32u + lane] = scales[t];
            uint32_t q4 = lane & 3u, j_lo = lane >> 2;
            Uint4 *q_u4 = reinterpret_cast<Uint4 *>(q + (mx * 6u + range) * 1024u);
            for (uint32_t k = 0; k < 4u; k++) q_u4[k * 32u + lane] = tile_u4[(k * 8u + j_lo) * 40u + b_out * 5u + q4];
        }
    }
}

// Mode 3: sp_pack_coop4 (group = 128)
static void sim_coop4(const BlockMXFP4 *w, uint16_t *q, Uchar4 *ex, uint32_t experts) {
    uint32_t groups = experts * 192u;
    const uint32_t *w_u = reinterpret_cast<const uint32_t *>(w);
    for (uint32_t group = 0; group < groups; group++) {
        uint32_t raw[32][17];
        alignas(16) Uint4 tile_u4[32 * 20];
        Uchar4 scales[128];
        uint16_t *tile = reinterpret_cast<uint16_t *>(tile_u4);
        uint32_t chunk4 = group % 32u, rows = group / 32u;
        const uint32_t *w_tile = w_u + uint64_t(rows * 128u) * 544ull + chunk4 * 17u;
        for (uint32_t pass = 0; pass < 4u; pass++) {
            uint32_t rbase = pass * 32u;
            for (uint32_t t = 0; t < 128u; t++) {
                uint32_t rr = t >> 4, cc = t & 15u;
                raw[rr][cc]       = w_tile[(rbase + rr) * 544u + cc];
                raw[8u + rr][cc]  = w_tile[(rbase + 8u + rr) * 544u + cc];
                raw[16u + rr][cc] = w_tile[(rbase + 16u + rr) * 544u + cc];
                raw[24u + rr][cc] = w_tile[(rbase + 24u + rr) * 544u + cc];
                if (t < 32u) raw[t][16u] = w_tile[(rbase + t) * 544u + 16u];
            }
            for (uint32_t t = 0; t < 128u; t++) {
                uint32_t ub = t >> 5, uq = (t >> 2) & 7u, ug = t & 3u;
                uint32_t bo = ub * 17u + 1u + ug * 4u;
                const uint32_t *rw0 = raw[uq * 4u + 0u];
                const uint32_t *rw1 = raw[uq * 4u + 1u];
                const uint32_t *rw2 = raw[uq * 4u + 2u];
                const uint32_t *rw3 = raw[uq * 4u + 3u];
                uint32_t r_out = pass * 8u + uq;
                if (!ug) {
                    uint32_t ebo = ub * 17u;
                    scales[ub * 32u + r_out] = {tg_u8(rw0, ebo), tg_u8(rw1, ebo), tg_u8(rw2, ebo), tg_u8(rw3, ebo)};
                }
                uint32_t lo02, lo13, hi02, hi13;
                sp_swar4(tg_u32(rw0, bo), tg_u32(rw1, bo), tg_u32(rw2, bo), tg_u32(rw3, bo), lo02, lo13, hi02, hi13);
                uint32_t slot = ub * 40u + r_out;
                tile[(4u * ug + 0u) * 160u + slot] = uint16_t(lo02);
                tile[(4u * ug + 1u) * 160u + slot] = uint16_t(lo13);
                tile[(4u * ug + 2u) * 160u + slot] = uint16_t(lo02 >> 16);
                tile[(4u * ug + 3u) * 160u + slot] = uint16_t(lo13 >> 16);
                tile[(16u + 4u * ug + 0u) * 160u + slot] = uint16_t(hi02);
                tile[(16u + 4u * ug + 1u) * 160u + slot] = uint16_t(hi13);
                tile[(16u + 4u * ug + 2u) * 160u + slot] = uint16_t(hi02 >> 16);
                tile[(16u + 4u * ug + 3u) * 160u + slot] = uint16_t(hi13 >> 16);
            }
        }
        for (uint32_t t = 0; t < 128u; t++) {
            uint32_t b_out = t / 32u, lane = t % 32u, range = rows % 6u;
            uint32_t mx = (rows / 6u) * 128u + chunk4 * 4u + b_out;
            ex[mx * 192u + range * 32u + lane] = scales[t];
            uint32_t q4 = lane & 3u, j_lo = lane >> 2;
            Uint4 *q_u4 = reinterpret_cast<Uint4 *>(q + (mx * 6u + range) * 1024u);
            for (uint32_t k = 0; k < 4u; k++) q_u4[k * 32u + lane] = tile_u4[(k * 8u + j_lo) * 20u + b_out * 5u + q4];
        }
    }
}

// Mode 4: sp_pack_direct
static void sim_direct(const BlockMXFP4 *w, uint16_t *q, Uchar4 *ex, uint32_t experts) {
    uint32_t groups = experts * 96u;
    for (uint32_t group = 0; group < groups; group++) {
        uint32_t chunk = group % 16u, rows = group / 16u;
        for (uint32_t t = 0; t < 256u; t++) {
            uint32_t b = t / 32u, r = t % 32u;
            uint32_t at = (rows * 128u + 4u * r) * 128u + chunk * 8u + b;
            uint32_t mx = (rows / 6u) * 128u + chunk * 8u + b;
            uint32_t range = rows % 6u;
            const uint8_t *p0 = reinterpret_cast<const uint8_t *>(w + at);
            const uint8_t *p1 = reinterpret_cast<const uint8_t *>(w + at + 128u);
            const uint8_t *p2 = reinterpret_cast<const uint8_t *>(w + at + 256u);
            const uint8_t *p3 = reinterpret_cast<const uint8_t *>(w + at + 384u);
            ex[mx * 192u + range * 32u + r] = {p0[0], p1[0], p2[0], p3[0]};
            uint16_t *qdst = q + (mx * 6u + range) * 1024u + r;
            for (uint32_t g = 0; g < 4; g++) {
                uint32_t off = 1u + g * 4u, lo02, lo13, hi02, hi13;
                sp_swar4(load_u32(p0 + off), load_u32(p1 + off), load_u32(p2 + off), load_u32(p3 + off),
                         lo02, lo13, hi02, hi13);
                qdst[(4u * g + 0u) * 32u] = uint16_t(lo02);
                qdst[(4u * g + 1u) * 32u] = uint16_t(lo13);
                qdst[(4u * g + 2u) * 32u] = uint16_t(lo02 >> 16);
                qdst[(4u * g + 3u) * 32u] = uint16_t(lo13 >> 16);
                qdst[(16u + 4u * g + 0u) * 32u] = uint16_t(hi02);
                qdst[(16u + 4u * g + 1u) * 32u] = uint16_t(hi13);
                qdst[(16u + 4u * g + 2u) * 32u] = uint16_t(hi02 >> 16);
                qdst[(16u + 4u * g + 3u) * 32u] = uint16_t(hi13 >> 16);
            }
        }
    }
}

int main() {
    // 1. Verify bank-conflict-free stride-40 ushort layout (stride 80B = 20 banks)
    uint32_t seen[32] = {};
    for (uint32_t b = 0; b < 8; b++) {
        for (uint32_t r2 = 0; r2 < 2; r2++) {
            uint32_t bank = ((b * 40u + r2 * 2u) * 2u / 4u) % 32u;
            if (seen[bank]++) { std::fprintf(stderr, "bank conflict at b=%u r2=%u\n", b, r2); return 1; }
        }
    }

    // 2. Differential check across E = {1, 4, 7} experts with all 256 byte values + edge patterns
    uint64_t rng = 0x5041434b2026ULL;
    auto next32 = [&]() {
        uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return uint32_t(z ^ (z >> 31));
    };

    const uint32_t counts[] = {1, 4, 7};
    uint64_t total_q_bytes = 0, total_ex_bytes = 0;
    for (uint32_t E : counts) {
        size_t nblk = size_t(E) * 768u * 128u;
        size_t nq   = size_t(E) * 128u * 6u * 1024u;
        size_t nex  = size_t(E) * 128u * 192u;
        // Ensure 16-byte alignment matching Metal buf() / GGUF
        std::vector<uint8_t> raw_w(nblk * 17u + 32u);
        uintptr_t base = (reinterpret_cast<uintptr_t>(raw_w.data()) + 31u) & ~uintptr_t(31u);
        uint8_t *wb = reinterpret_cast<uint8_t *>(base);
        for (size_t i = 0; i < nblk * 17u; i++) wb[i] = uint8_t(next32() >> 24);
        // Embed deterministic edge blocks (all-0, all-FF, 0..255 ramp)
        std::memset(wb, 0x00, 2176);
        std::memset(wb + 2176, 0xff, 2176);
        for (size_t i = 0; i < 2176; i++) wb[4352 + i] = uint8_t(i & 0xffu);
        const BlockMXFP4 *w = reinterpret_cast<const BlockMXFP4 *>(wb);

        std::vector<uint16_t> rq(nq), q1(nq), q2(nq), q3(nq), q4(nq);
        std::vector<Uchar4>   re(nex), e1(nex), e2(nex), e3(nex), e4(nex);
        // Poison outputs to detect any unwritten hole
        std::memset(q1.data(), 0xa5, nq * 2); std::memset(e1.data(), 0xa5, nex * 4);
        std::memset(q2.data(), 0xa5, nq * 2); std::memset(e2.data(), 0xa5, nex * 4);
        std::memset(q3.data(), 0xa5, nq * 2); std::memset(e3.data(), 0xa5, nex * 4);
        std::memset(q4.data(), 0xa5, nq * 2); std::memset(e4.data(), 0xa5, nex * 4);

        sim_ref(w, rq.data(), re.data(), E);
        sim_swar(w, q1.data(), e1.data(), E);
        sim_coop8(w, q2.data(), e2.data(), E);
        sim_coop4(w, q3.data(), e3.data(), E);
        sim_direct(w, q4.data(), e4.data(), E);

        const char *names[4] = {"sp_pack_swar", "sp_pack_coop8", "sp_pack_coop4", "sp_pack_direct"};
        const uint16_t *qs[4] = {q1.data(), q2.data(), q3.data(), q4.data()};
        const Uchar4   *es[4] = {e1.data(), e2.data(), e3.data(), e4.data()};
        for (int m = 0; m < 4; m++) {
            if (std::memcmp(rq.data(), qs[m], nq * 2) != 0) {
                std::fprintf(stderr, "Q MISMATCH E=%u %s\n", E, names[m]);
                return 1;
            }
            if (std::memcmp(re.data(), es[m], nex * 4) != 0) {
                std::fprintf(stderr, "EX MISMATCH E=%u %s\n", E, names[m]);
                return 1;
            }
        }
        total_q_bytes += 4ull * nq * 2ull;
        total_ex_bytes += 4ull * nex * 4ull;

        // Negative control on E=1
        if (E == 1) {
            sim_swar(w, q1.data(), e1.data(), E, true);
            if (std::memcmp(rq.data(), q1.data(), nq * 2) == 0) {
                std::fprintf(stderr, "negative control failed\n");
                return 1;
            }
        }
    }

    std::printf("bank-conflict check (stride-40 ushort = 80B): 16/16 distinct banks (0 conflicts)\n");
    std::printf("sp_tile_pack CPU differential: 4 modes x E={1,4,7}, %llu B q + %llu B ex bit-exact, 0 diffs\n",
                (unsigned long long)total_q_bytes, (unsigned long long)total_ex_bytes);
    std::printf("negative control (1-bit nibble flip): caught\n");
    return 0;
}
