#include "../asm_macros.h"

// Page-aligned, period-96 adaptive BF16 packing miss estimator for Apple Silicon
// (16 KiB vm_page_size). Reduces pages sampled when choosing dense storage.
//
// Each sampled step reads 32 consecutive 128-weight tiles (8 KiB) strictly inside
// ONE 16 KiB OS page at an exact tile boundary:
//   t_addr = ((first_p + pi) << 14) | ((uintptr_t)w & 255)
//   t_addr + 8192 <= ((first_p + pi + 1) << 14) <= end_addr
//
// Strata are visited as 3 matrix thirds x 10 slots (idx = third*10 + slot,
// slot += 3 mod 10 per triplet), with each page pi adjusted inside its stratum
// so (pi % 3) == third. Because 16 KiB = 64 tiles and 64 = -32 (mod 96), every
// triplet of 3 pages (96 tiles) covers all three 32-tile thirds of mod-96 row
// periods (lcm of k/128 for k in {768, 1536, 3072, 4096, 6144, 12288}) AND all
// three spatial thirds of the matrix with zero phase bias.
//
// Modes (nano_opt_misses_run):
//   0: exact original 1024-tile stratified estimator
//   1: balanced adaptive period-96 (checkpoints k = 3, 6, 12, 24, 30 pages) [default]
//   2: aggressive adaptive (adds k = 1 page early exit for extreme rates)
//
// For small matrices (< 90 full 16 KiB pages, e.g. checkPack() tiles=1024),
// falls back to the exact original 1024-tile stratified loop.
//
// Pure leaf function: touches only caller-saved x0..x17 and v0..v7, v16..v23.

// unsigned nano_opt_misses(const void *w, unsigned tiles)
FUNC_START(nano_opt_misses)
    mov     w2, #1
    // fall through to nano_opt_misses_run
FUNC_END(nano_opt_misses)

// unsigned nano_opt_misses_run(const void *w, unsigned tiles, unsigned mode)
FUNC_START(nano_opt_misses_run)
    cbz     w1, Lopt_zero
    cbz     w2, Lopt_fallback

    // Full 16 KiB pages strictly inside [w, w + (uint64_t)tiles * 256)
    mov     w14, #16383
    add     x6, x0, x14             // x6  = w + 16383
    lsr     x6, x6, #14             // x6  = first_p
    mov     w1, w1                  // zero-extend tiles into x1
    add     x15, x0, x1, lsl #8     // x15 = end_addr
    lsr     x15, x15, #14           // x15 = end_p
    cmp     x15, x6
    b.ls    Lopt_fallback
    sub     x15, x15, x6            // x15 = n_full_p
    cmp     x15, #90
    b.lo    Lopt_fallback

    // step = n_full_p / 30 (>= 3)
    mov     x14, #30
    udiv    x7, x15, x14            // x7  = step
    and     x8, x0, #255            // x8  = (uintptr_t)w & 255
    mov     w9, #0                  // w9  = third (0, 1, 2) and wanted (pi % 3)
    mov     w10, #5                 // w10 = slot (0..9, advances +3 mod 10 per triplet)
    mov     w11, #0                 // w11 = pages scanned so far (k = 1..30)
    mov     w4, #0                  // w4  = miss count
    mov     w12, w2                 // w12 = mode (1 or 2)

Lopt_page:
    // idx = third * 10 + slot (0..29); lo = idx * step
    add     w14, w9, w9, lsl #2
    add     w14, w10, w14, lsl #1
    mul     x14, x14, x7

    // Adjust pi in [lo, lo + 2] so (pi % 3) == third (ASLR-invariant)
    mov     x15, #3
    udiv    x16, x14, x15
    msub    x16, x16, x15, x14      // x16 = lo % 3 in {0, 1, 2}
    subs    w16, w9, w16            // w16 = third - cur in {-2..2}
    add     w17, w16, #3
    csel    w16, w17, w16, lt       // w16 = delta in {0, 1, 2}
    add     x14, x14, x16           // x14 = pi (< 30 * step <= n_full_p)

    // Exact tile-aligned pointer strictly inside 16 KiB page (first_p + pi)
    add     x5, x6, x14
    lsl     x5, x5, #14
    orr     x5, x5, x8

    // Scan 32 consecutive tiles (16 pairs, 8 KiB) strictly inside this page
    mov     w13, #16
Lopt_pair:
    movi    v4.16b, #255
    movi    v5.16b, #0
    movi    v20.16b, #255
    movi    v21.16b, #0

    .rept 4
    ldp     q0, q1, [x5], #32
    ldp     q2, q3, [x5], #32
    shrn    v0.8b, v0.8h, #7
    shrn2   v0.16b, v1.8h, #7
    shrn    v2.8b, v2.8h, #7
    shrn2   v2.16b, v3.8h, #7
    umin    v6.16b, v0.16b, v2.16b
    umax    v7.16b, v0.16b, v2.16b
    umin    v4.16b, v4.16b, v6.16b
    umax    v5.16b, v5.16b, v7.16b
    .endr
    uminv   b4, v4.16b
    umaxv   b5, v5.16b

    .rept 4
    ldp     q16, q17, [x5], #32
    ldp     q18, q19, [x5], #32
    shrn    v16.8b, v16.8h, #7
    shrn2   v16.16b, v17.8h, #7
    shrn    v18.8b, v18.8h, #7
    shrn2   v18.16b, v19.8h, #7
    umin    v22.16b, v16.16b, v18.16b
    umax    v23.16b, v16.16b, v18.16b
    umin    v20.16b, v20.16b, v22.16b
    umax    v21.16b, v21.16b, v23.16b
    .endr
    uminv   b20, v20.16b
    umaxv   b21, v21.16b

    umov    w14, v4.b[0]
    umov    w15, v5.b[0]
    umov    w16, v20.b[0]
    umov    w17, v21.b[0]
    sub     w15, w15, w14
    cmp     w15, #15
    cinc    w4, w4, hi
    sub     w17, w17, w16
    cmp     w17, #15
    cinc    w4, w4, hi

    subs    w13, w13, #1
    b.ne    Lopt_pair

    // Advance third = (third + 1) % 3; on wrap, slot = (slot + 3) % 10
    add     w9, w9, #1
    cmp     w9, #3
    b.lo    Lopt_chk
    mov     w9, #0
    add     w10, w10, #3
    cmp     w10, #10
    sub     w14, w10, #10
    csel    w10, w14, w10, hs

Lopt_chk:
    add     w11, w11, #1

    // k == 1 (only when mode == 2): m <= 1 or m >= 15 -> m * 32
    cmp     w11, #1
    b.ne    Lopt_chk3
    cmp     w12, #2
    b.ne    Lopt_page
    cmp     w4, #1
    b.ls    Lopt_ret_k1
    cmp     w4, #15
    b.lo    Lopt_page
Lopt_ret_k1:
    lsl     w0, w4, #5
    ret

Lopt_chk3:
    // k == 3 (96 tiles): m <= 13 or m >= 35 -> (m * 32) / 3
    cmp     w11, #3
    b.ne    Lopt_chk6
    cmp     w4, #13
    b.ls    Lopt_ret_k3
    cmp     w4, #35
    b.lo    Lopt_page
Lopt_ret_k3:
    lsl     w0, w4, #5
    mov     w14, #3
    udiv    w0, w0, w14
    ret

Lopt_chk6:
    // k == 6 (192 tiles): m <= 32 or m >= 64 -> (m * 16) / 3
    cmp     w11, #6
    b.ne    Lopt_chk12
    cmp     w4, #32
    b.ls    Lopt_ret_k6
    cmp     w4, #64
    b.lo    Lopt_page
Lopt_ret_k6:
    lsl     w0, w4, #4
    mov     w14, #3
    udiv    w0, w0, w14
    ret

Lopt_chk12:
    // k == 12 (384 tiles): m <= 74 or m >= 118 -> (m * 8) / 3
    cmp     w11, #12
    b.ne    Lopt_chk24
    cmp     w4, #74
    b.ls    Lopt_ret_k12
    cmp     w4, #118
    b.lo    Lopt_page
Lopt_ret_k12:
    lsl     w0, w4, #3
    mov     w14, #3
    udiv    w0, w0, w14
    ret

Lopt_chk24:
    // k == 24 (768 tiles): m <= 162 or m >= 222 -> (m * 4) / 3
    cmp     w11, #24
    b.ne    Lopt_chk30
    cmp     w4, #162
    b.ls    Lopt_ret_k24
    cmp     w4, #222
    b.lo    Lopt_page
Lopt_ret_k24:
    lsl     w0, w4, #2
    mov     w14, #3
    udiv    w0, w0, w14
    ret

Lopt_chk30:
    cmp     w11, #30
    b.lo    Lopt_page
    // k == 30 (960 tiles): (m * 16) / 15
    lsl     w0, w4, #4
    mov     w14, #15
    udiv    w0, w0, w14
    ret

Lopt_zero:
    mov     w0, #0
    ret

// Exact original 1024-tile stratified loop (mode == 0 or n_full_p < 90)
Lopt_fallback:
    mov     w2, #0
    mov     w4, #0
    mov     w8, #633
Lopt_fb_tile:
    mul     w3, w2, w8
    bfi     w3, w2, #10, #22
    umull   x5, w3, w1
    lsr     x5, x5, #20
    add     x5, x0, x5, lsl #8
    movi    v4.16b, #255
    movi    v5.16b, #0
    .rept 4
    ldp     q0, q1, [x5], #32
    ldp     q2, q3, [x5], #32
    shrn    v0.8b, v0.8h, #7
    shrn2   v0.16b, v1.8h, #7
    shrn    v2.8b, v2.8h, #7
    shrn2   v2.16b, v3.8h, #7
    umin    v6.16b, v0.16b, v2.16b
    umax    v7.16b, v0.16b, v2.16b
    umin    v4.16b, v4.16b, v6.16b
    umax    v5.16b, v5.16b, v7.16b
    .endr
    uminv   b4, v4.16b
    umaxv   b5, v5.16b
    umov    w6, v4.b[0]
    umov    w7, v5.b[0]
    sub     w7, w7, w6
    cmp     w7, #15
    cinc    w4, w4, hi
    add     w2, w2, #1
    cmp     w2, #1024
    b.lo    Lopt_fb_tile
    mov     w0, w4
    ret
FUNC_END(nano_opt_misses_run)
