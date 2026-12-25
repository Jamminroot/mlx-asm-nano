#include "../asm_macros.h"
#include "nano_prefix.inc"
#include "nano_misses.inc"
#ifdef NANO_MTP_BENCH
#include "nano_recent.inc"
#endif
.zerofill __DATA,__bss,_nano_opt_misses_cfg,4,2
.globl _nano_opt_misses_cfg

// unsigned nano_pack_misses(const uint16_t *w, unsigned tiles)
// Stratified sample of 1024 128-weight tiles. Only the choice of storage
// depends on this estimate. The pack kernel still checks every tile.
FUNC_START(nano_pack_misses)
    adrp    x9, _nano_opt_misses_cfg@PAGE
    ldr     w2, [x9, _nano_opt_misses_cfg@PAGEOFF]
    cbnz    w2, _nano_opt_misses_run
    mov     w2, #0
    mov     w4, #0
    mov     w8, #633
Lmiss_tile:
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
    b.lo    Lmiss_tile
    mov     w0, w4
    ret
FUNC_END(nano_pack_misses)

// int nano_router_pack(const uint32_t *src, uint16_t *dst)
// Exactly one 512x3072 FP32 router. Keep high halves iff every discarded
// bit was zero, including on the first/last lanes and signed zeros.
FUNC_START(nano_router_pack)
    mov     w2, #0x18000
    movi    v4.16b, #0
    movi    v5.16b, #0
Lrouter_pack:
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    uzp2    v6.8h, v0.8h, v1.8h
    uzp2    v7.8h, v2.8h, v3.8h
    uzp1    v0.8h, v0.8h, v1.8h
    uzp1    v2.8h, v2.8h, v3.8h
    orr     v4.16b, v4.16b, v0.16b
    orr     v5.16b, v5.16b, v2.16b
    stp     q6, q7, [x1], #32
    subs    w2, w2, #1
    b.ne    Lrouter_pack
    orr     v4.16b, v4.16b, v5.16b
    umaxv   h4, v4.8h
    fmov    w0, s4
    cmp     w0, #0
    cset    w0, eq
    ret
FUNC_END(nano_router_pack)

// void nano_draw(uint64_t *states, uint32_t *ctl, unsigned width, float radius)
// states[0] belongs to the caller. Store each possible continuation, never
// advance the live seed past the accepted prefix. width is 1, 4 or 8.
FUNC_START(nano_draw)
    movz    x3, #0x7f2d
    movk    x3, #0x4c95, lsl #16
    movk    x3, #0xf42d, lsl #32
    movk    x3, #0x5851, lsl #48
    movz    x4, #0x814f
    movk    x4, #0xf767, lsl #16
    movk    x4, #0x7b7e, lsl #32
    movk    x4, #0x1405, lsl #48
    ldr     x5, [x0], #8
    add     x6, x1, #16
    cmp     w2, #1
    b.ne    Ldraw_vec
    madd    x5, x5, x3, x4
    str     x5, [x0]
    lsr     x5, x5, #32
    ucvtf   s1, w5, #32
    str     s1, [x6]
    ret
Ldraw_vec:
    // Width of the proposal uncertainty band shrinks near CDF endpoints.
    // ctl[40+i] = radius^2 * (1/4 + 3*u*(1-u)), independent of sampling.
    fmul    s0, s0, s0
    dup     v0.4s, v0.s[0]
    fmov    v3.4s, #1.0
    fmov    v4.4s, #3.0
    add     x7, x1, #160
Ldraw_four:
    madd    x8, x5, x3, x4
    madd    x9, x8, x3, x4
    madd    x10, x9, x3, x4
    madd    x5, x10, x3, x4
    stp     x8, x9, [x0], #16
    stp     x10, x5, [x0], #16
    ldp     q1, q2, [x0, #-32]
    uzp2    v1.4s, v1.4s, v2.4s
    ucvtf   v1.4s, v1.4s, #32
    str     q1, [x6], #16
    fsub    v2.4s, v3.4s, v1.4s
    fmul    v2.4s, v2.4s, v1.4s
    fmov    v5.4s, #0.25
    fmla    v5.4s, v2.4s, v4.4s
    fmul    v5.4s, v5.4s, v0.4s
    str     q5, [x7], #16
    subs    w2, w2, #4
    b.ne    Ldraw_four
    ret
FUNC_END(nano_draw)

// Initialise the full shared tree control block and produce all possible
// seed prefixes. Integer args: states, ctl, width, EOS, linear width.
// FP args: proposal radius, temperature, log(min_p).
FUNC_START(nano_init_draw)
    movi    v3.16b, #0
    stp     wzr, w3, [x1]
    stp     s1, s2, [x1, #8]
    stp     q3, q3, [x1, #16]
    stp     q3, q3, [x1, #48]
    stp     q3, q3, [x1, #80]
    stp     q3, q3, [x1, #112]
    stp     q3, q3, [x1, #144]
    str     q3, [x1, #176]
    str     w4, [x1, #120]
    b       _nano_draw
FUNC_END(nano_init_draw)

// unsigned nano_masked(z, masks, list, best, peak, temp, logMinP)
// Read the 8192 SIMD ballots of head_mask. Sparse words cover 32 IDs
// each. Traverse set bits in ID order so ties and the CDF are unchanged.
FUNC_START(nano_masked)
    fmov    s5, s1
    mov     w5, #0xff800000
    fmov    s1, w5
    mov     w5, #0
    mov     w6, #0
    mov     x7, x2
Lmask_next:
    ldp     q2, q3, [x1], #32
    orr     v4.16b, v2.16b, v3.16b
    umaxv   s4, v4.4s
    fmov    w8, s4
    cbnz    w8, Lmask_words
    add     w5, w5, #256
Lmask_check:
    cmp     w5, #64, lsl #12
    b.lo    Lmask_next
    str     w6, [x3]
    str     s1, [x4]
    // Match the original sampler's single rounding at the min-p boundary.
    fmadd   s0, s0, s5, s1
    mov     x8, x2
    // Preserve the logits base in x9 while w0 becomes the count.
    b       Lmask_filter
Lmask_words:
    sub     x9, x1, #32
Lmask_word:
    ldr     w8, [x9], #4
    cbz     w8, Lmask_advance
Lmask_bit:
    rbit    w10, w8
    clz     w10, w10
    add     w10, w10, w5
    ldr     s2, [x0, w10, uxtw #2]
    str     w10, [x7], #4
    fcmp    s2, s1
    csel    w6, w10, w6, gt
    fmax    s1, s1, s2
    sub     w11, w8, #1
    ands    w8, w8, w11
    b.ne    Lmask_bit
Lmask_advance:
    add     w5, w5, #32
    cmp     x9, x1
    b.lo    Lmask_word
    b       Lmask_check
Lmask_filter:
    mov     x9, x0
    mov     w0, #0
    cmp     x8, x7
    b.hs    Lmask_done
Lmask_keep:
    ldr     w10, [x8], #4
    ldr     s2, [x9, w10, uxtw #2]
    str     w10, [x2, w0, uxtw #2]
    fcmp    s2, s0
    cinc    w0, w0, ge
    cmp     x8, x7
    b.lo    Lmask_keep
Lmask_done:
    ret
FUNC_END(nano_masked)

// unsigned nano_window(uint32_t window[2], unsigned cycles, unsigned hits,
//                      unsigned threshold_eighths)
// Preserve a partial window across copy proposals. Count both cycles in
// queued mode and reset only after the whole batch is accounted for.
FUNC_START(nano_window)
    ldp     w4, w5, [x0]
    add     w4, w4, w1
    add     w5, w5, w2
    cmp     w4, #16
    b.hs    Lwindow_decide
    stp     w4, w5, [x0]
    mov     w0, #1
    ret
Lwindow_decide:
    mul     w4, w4, w3
    stp     wzr, wzr, [x0]
    cmp     w4, w5, lsl #3
    cset    w0, ls
    ret
FUNC_END(nano_window)

// int nano_credit(int balance, unsigned emitted, unsigned cycles, unsigned cost)
// Fixed point in sixteenths of a token. Cap the surplus at eight tokens:
// a good prefix cannot subsidize a permanently bad continuation.
FUNC_START(nano_credit)
    add     w0, w0, w1, lsl #4
    msub    w0, w2, w3, w0
    mov     w4, #128
    cmp     w0, w4
    csel    w0, w0, w4, lt
    ret
FUNC_END(nano_credit)

// unsigned nano_probe(const float *peak_mass, float threshold,
//                     unsigned observations, unsigned consecutive_misses)
// Compare the sum over 16 ordinary draws to 16 * threshold. The selected
// token and the target distribution remain untouched. Retry after 32,
// 64, 128 or 256 ordinary draws, with a new decision every 16 tokens.
FUNC_START(nano_probe)
    mov     w3, #3
    cmp     w2, w3
    csel    w2, w2, w3, lo
    mov     w3, #32
    lsl     w3, w3, w2
    cmp     w1, w3
    b.lo    Lprobe_wait
    tst     w1, #15
    b.ne    Lprobe_wait
    ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    fadd    v1.4s, v1.4s, v2.4s
    fadd    v3.4s, v3.4s, v4.4s
    fadd    v1.4s, v1.4s, v3.4s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    fmov    s2, #16.0
    fmul    s0, s0, s2
    fcmp    s1, s0
    cset    w0, ge
    ret
Lprobe_wait:
    mov     w0, #0
    ret
FUNC_END(nano_probe)

// float nano_peak(const float *z). Exactly one 262144-element target row.
FUNC_START(nano_peak)
    mov     w1, #16384
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    sub     w1, w1, #1
Lpeak_loop:
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32
    fmax    v0.4s, v0.4s, v4.4s
    fmax    v1.4s, v1.4s, v5.4s
    fmax    v2.4s, v2.4s, v6.4s
    fmax    v3.4s, v3.4s, v7.4s
    subs    w1, w1, #1
    b.ne    Lpeak_loop
    fmax    v0.4s, v0.4s, v1.4s
    fmax    v2.4s, v2.4s, v3.4s
    fmax    v0.4s, v0.4s, v2.4s
    fmaxv   s0, v0.4s
    ret
FUNC_END(nano_peak)

// unsigned nano_candidates(const float *z, unsigned *out, float cutoff)
// Screen sixteen token IDs at a time. Retain ascending IDs and inclusive
// ties, including the unfiltered case cutoff = -inf.
FUNC_START(nano_candidates)
    mov     w2, #0
    mov     x3, x1
Lcandidates_loop:
    ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    fmax    v1.4s, v1.4s, v2.4s
    fmax    v3.4s, v3.4s, v4.4s
    fmax    v1.4s, v1.4s, v3.4s
    fmaxv   s1, v1.4s
    fcmp    s1, s0
    b.ge    Lcandidates_emit
    add     w2, w2, #16
    add     x0, x0, #64
Lcandidates_continue:
    cmp     w2, #0x40, lsl #12
    b.lo    Lcandidates_loop
    sub     x0, x1, x3
    lsr     x0, x0, #2
    ret
Lcandidates_emit:
    ldr     s1, [x0], #4
    fcmp    s1, s0
    b.lt    Lcandidates_next
    str     w2, [x1], #4
Lcandidates_next:
    add     w2, w2, #1
    tst     w2, #15
    b.ne    Lcandidates_emit
    b       Lcandidates_continue
FUNC_END(nano_candidates)

// One maximum per 64 complete probabilities. These disjoint witnesses
// give a lower bound on the kth largest value, including repeated keys.
// void nano_block_max(const float *p, float *out, unsigned blocks)
FUNC_START(nano_block_max)
    cbz     w2, Lblock_max_done
Lblock_max:
    ldp     q0, q1, [x0], #32
    ldp     q2, q3, [x0], #32
    .rept 3
    ldp     q4, q5, [x0], #32
    ldp     q6, q7, [x0], #32
    umax    v0.4s, v0.4s, v4.4s
    umax    v1.4s, v1.4s, v5.4s
    umax    v2.4s, v2.4s, v6.4s
    umax    v3.4s, v3.4s, v7.4s
    .endr
    umax    v0.4s, v0.4s, v1.4s
    umax    v2.4s, v2.4s, v3.4s
    umax    v0.4s, v0.4s, v2.4s
    umaxv   s0, v0.4s
    str     s0, [x1], #4
    subs    w2, w2, #1
    b.ne    Lblock_max
Lblock_max_done:
    ret
FUNC_END(nano_block_max)

// unsigned nano_above(p, out, n, k, lower). Copy all values strictly
// above lower, padding to k with lower. No IDs move: ties are resolved
// later on the original candidate pool. Positive float bits sort as uint.
FUNC_START(nano_above)
    fmov    w4, s0
    mov     x5, x1
    cmp     w2, #16
    b.lo    Labove_tail
Labove_block:
    ldp     q1, q2, [x0]
    ldp     q3, q4, [x0, #32]
    umax    v1.4s, v1.4s, v2.4s
    umax    v3.4s, v3.4s, v4.4s
    umax    v1.4s, v1.4s, v3.4s
    umaxv   s1, v1.4s
    fmov    w6, s1
    cmp     w6, w4
    b.hi    Labove_emit
    add     x0, x0, #64
Labove_next:
    sub     w2, w2, #16
    cmp     w2, #16
    b.hs    Labove_block
Labove_tail:
    cbz     w2, Labove_pad
    mov     w7, w2
    mov     w2, #16
    b       Labove_copy
Labove_emit:
    mov     w7, #16
Labove_copy:
    ldr     w6, [x0], #4
    cmp     w6, w4
    str     w6, [x1]
    cinc    x8, xzr, hi
    add     x1, x1, x8, lsl #2
    subs    w7, w7, #1
    b.ne    Labove_copy
    b       Labove_next
Labove_pad:
    sub     x0, x1, x5
    lsr     x0, x0, #2
    cmp     w0, w3
    b.hs    Labove_done
Labove_fill:
    str     w4, [x1], #4
    add     w0, w0, #1
    cmp     w0, w3
    b.lo    Labove_fill
Labove_done:
    ret
FUNC_END(nano_above)

// void nano_penalty(float *z, const int *ids, unsigned n, float penalty,
//                   unsigned *seen)
// Penalize each distinct ID once. seen is a zeroed bitset of 8192 words,
// zeroed again on return by revisiting only the words that were touched.
FUNC_START(nano_penalty)
    cbz     w2, Lpenalty_done
    mov     w5, #1
    mov     x4, #0
Lpenalty_loop:
    ldr     w6, [x1, x4, lsl #2]
    lsr     w7, w6, #5
    lsl     w8, w5, w6
    ldr     w9, [x3, x7, lsl #2]
    tst     w9, w8
    b.ne    Lpenalty_next
    orr     w9, w9, w8
    str     w9, [x3, x7, lsl #2]
    ldr     s1, [x0, x6, lsl #2]
    fdiv    s2, s1, s0
    fmul    s3, s1, s0
    fcmp    s1, #0.0
    fcsel   s1, s2, s3, gt
    str     s1, [x0, x6, lsl #2]
Lpenalty_next:
    add     x4, x4, #1
    cmp     w4, w2
    b.lo    Lpenalty_loop
Lpenalty_clear:
    ldr     w6, [x1], #4
    lsr     w7, w6, #5
    str     wzr, [x3, x7, lsl #2]
    subs    w2, w2, #1
    b.ne    Lpenalty_clear
Lpenalty_done:
    ret
FUNC_END(nano_penalty)

// unsigned nano_first(const float *z, float value)
// Lowest ID holding value in one 262144-element row, or 262144.
FUNC_START(nano_first)
    dup     v0.4s, v0.s[0]
    mov     w1, #0
Lfirst_loop:
    ldp     q1, q2, [x0], #32
    ldp     q3, q4, [x0], #32
    fcmeq   v1.4s, v1.4s, v0.4s
    fcmeq   v2.4s, v2.4s, v0.4s
    fcmeq   v3.4s, v3.4s, v0.4s
    fcmeq   v4.4s, v4.4s, v0.4s
    uzp1    v1.8h, v1.8h, v2.8h
    uzp1    v3.8h, v3.8h, v4.8h
    uzp1    v1.16b, v1.16b, v3.16b
    shrn    v1.8b, v1.8h, #4
    fmov    x2, d1
    cbnz    x2, Lfirst_hit
    add     w1, w1, #16
    cmp     w1, #0x40, lsl #12
    b.lo    Lfirst_loop
    mov     w0, w1
    ret
Lfirst_hit:
    rbit    x2, x2
    clz     x2, x2
    add     w0, w1, w2, lsr #2
    ret
FUNC_END(nano_first)

// void nano_sort(const float *p, float *tmp, float *out, unsigned n)
// Descending radix sort of values in [+0, 1]. Their bit patterns fit in
// 30 bits and order like the floats, hence three passes of ten bits.
.macro SORT_PASS from, to, table, shift
    mov     x9, #0
1:  ldr     w10, [\from, x9, lsl #2]
    ubfx    w11, w10, #\shift, #10
    ldr     w12, [\table, x11, lsl #2]
    str     w10, [\to, x12, lsl #2]
    add     w12, w12, #1
    str     w12, [\table, x11, lsl #2]
    add     x9, x9, #1
    cmp     w9, w3
    b.lo    1b
.endm
FUNC_START(nano_sort)
    cbz     w3, Lsort_done
    sub     sp, sp, #3, lsl #12
    mov     x4, sp
    add     x5, x4, #1, lsl #12
    add     x6, x5, #1, lsl #12
    movi    v0.4s, #0
    mov     x9, x4
    mov     w10, #192
Lsort_zero:
    stp     q0, q0, [x9], #32
    stp     q0, q0, [x9], #32
    subs    w10, w10, #1
    b.ne    Lsort_zero
    mov     x9, #0
Lsort_count:
    ldr     w10, [x0, x9, lsl #2]
    ubfx    w11, w10, #0, #10
    ubfx    w12, w10, #10, #10
    ubfx    w13, w10, #20, #10
    ldr     w14, [x4, x11, lsl #2]
    ldr     w15, [x5, x12, lsl #2]
    ldr     w16, [x6, x13, lsl #2]
    add     w14, w14, #1
    add     w15, w15, #1
    add     w16, w16, #1
    str     w14, [x4, x11, lsl #2]
    str     w15, [x5, x12, lsl #2]
    str     w16, [x6, x13, lsl #2]
    add     x9, x9, #1
    cmp     w9, w3
    b.lo    Lsort_count
    // Bin offsets run from the largest digit down.
    mov     x9, #1023
    mov     w14, #0
    mov     w15, #0
    mov     w16, #0
Lsort_offsets:
    ldr     w11, [x4, x9, lsl #2]
    ldr     w12, [x5, x9, lsl #2]
    ldr     w13, [x6, x9, lsl #2]
    str     w14, [x4, x9, lsl #2]
    str     w15, [x5, x9, lsl #2]
    str     w16, [x6, x9, lsl #2]
    add     w14, w14, w11
    add     w15, w15, w12
    add     w16, w16, w13
    subs    x9, x9, #1
    b.pl    Lsort_offsets
    SORT_PASS x0, x2, x4, 0
    SORT_PASS x2, x1, x5, 10
    SORT_PASS x1, x2, x6, 20
    add     sp, sp, #3, lsl #12
Lsort_done:
    ret
FUNC_END(nano_sort)

// unsigned nano_choose(const float *p, unsigned n, float top, uint64_t *rng,
//                      float *mass)
// Sequential float sums in the given order, nucleus cut when top < 1, one
// RNG step, then inverse CDF. mass receives the sum before the cut.
// Returns the chosen index or 0xffffffff if rounding exhausts the pool.
FUNC_START(nano_choose)
    movi    d1, #0
    mov     w5, #0
    cbz     w1, Lchoose_total
Lchoose_sum:
    ldr     s2, [x0, w5, uxtw #2]
    fadd    s1, s1, s2
    add     w5, w5, #1
    cmp     w5, w1
    b.lo    Lchoose_sum
Lchoose_total:
    str     s1, [x3]
    fmov    s3, #1.0
    fcmp    s0, s3
    b.pl    Lchoose_draw
    cbz     w1, Lchoose_draw
    fmul    s3, s1, s0
    movi    d1, #0
    mov     w5, #0
Lchoose_cut:
    ldr     s2, [x0, w5, uxtw #2]
    fadd    s1, s1, s2
    add     w5, w5, #1
    fcmp    s1, s3
    b.ge    Lchoose_nucleus
    cmp     w5, w1
    b.lo    Lchoose_cut
Lchoose_nucleus:
    mov     w1, w5
Lchoose_draw:
    movz    x6, #0x7f2d
    movk    x6, #0x4c95, lsl #16
    movk    x6, #0xf42d, lsl #32
    movk    x6, #0x5851, lsl #48
    movz    x7, #0x814f
    movk    x7, #0xf767, lsl #16
    movk    x7, #0x7b7e, lsl #32
    movk    x7, #0x1405, lsl #48
    ldr     x4, [x2]
    madd    x4, x4, x6, x7
    str     x4, [x2]
    // Scale in double precision and round once, like the scalar C code.
    lsr     x4, x4, #32
    ucvtf   d2, x4, #32
    fcvt    d1, s1
    fmul    d2, d2, d1
    fcvt    s2, d2
    mov     w5, #0
    cbz     w1, Lchoose_none
Lchoose_pick:
    ldr     s3, [x0, w5, uxtw #2]
    fsub    s2, s2, s3
    fcmp    s2, #0.0
    b.ls    Lchoose_hit
    add     w5, w5, #1
    cmp     w5, w1
    b.lo    Lchoose_pick
Lchoose_none:
    mov     w0, #-1
    ret
Lchoose_hit:
    mov     w0, w5
    ret
FUNC_END(nano_choose)

// unsigned nano_match(const float *p, unsigned n, float value)
// Index of the only element equal to value, 0xffffffff if there are several.
FUNC_START(nano_match)
    mov     w2, #-1
    mov     w3, #0
    cbz     w1, Lmatch_done
Lmatch_loop:
    ldr     s1, [x0, w3, uxtw #2]
    fcmp    s1, s0
    b.ne    Lmatch_next
    cmn     w2, #1
    b.ne    Lmatch_repeated
    mov     w2, w3
Lmatch_next:
    add     w3, w3, #1
    cmp     w3, w1
    b.lo    Lmatch_loop
Lmatch_done:
    mov     w0, w2
    ret
Lmatch_repeated:
    mov     w0, #-1
    ret
FUNC_END(nano_match)

// unsigned nano_suffix(ids, pos, path, budget). Search backwards, keeping
// the newest occurrence on ties. The last two IDs reject four candidate
// endings per iteration. A full match is bounded by both history and 32.
FUNC_START(nano_suffix)
#ifdef NANO_SUFFIX_COMPARE
    adrp    x14, _nano_suffix_mode@PAGE
    ldr     w14, [x14, _nano_suffix_mode@PAGEOFF]
    and     w15, w14, #255
    lsr     w14, w14, #8
    sub     w15, w15, #1
    add     w8, w15, #3
    cmp     w1, w8
#else
    cmp     w1, #7
#endif
    b.lo    Lsuffix_none
    add     x4, x0, w1, uxtw #2
    ldp     w5, w6, [x4, #-4]
    dup     v0.4s, w6
    dup     v1.4s, w5
    sub     w7, w1, #3
#ifdef NANO_SUFFIX_COMPARE
    mov     w8, w15
#else
    mov     w8, #4
#endif
    mov     w9, #0
Lsuffix_scan:
#ifdef NANO_SUFFIX_COMPARE
    cmp     w7, w15
#else
    cmp     w7, #4
#endif
    b.lo    Lsuffix_done
    add     x10, x0, w7, uxtw #2
    cmp     w7, #7
    b.lo    Lsuffix_one
    ldur    q2, [x10, #-12]
    ldur    q3, [x10, #-16]
    cmeq    v2.4s, v2.4s, v0.4s
    cmeq    v3.4s, v3.4s, v1.4s
    and     v2.16b, v2.16b, v3.16b
    // One byte per candidate, highest set byte = latest matching pair.
    xtn     v2.4h, v2.4s
    fmov    x11, d2
    clz     x11, x11
    sub     w7, w7, w11, lsr #4
    cmp     w11, #64
    b.eq    Lsuffix_scan
    add     x10, x0, w7, uxtw #2
    b       Lsuffix_pair
Lsuffix_one:
    ldp     w11, w12, [x10, #-4]
    cmp     w11, w5
    ccmp    w12, w6, #0, eq
    b.ne    Lsuffix_next
Lsuffix_pair:
    mov     w11, #2
Lsuffix_count:
    cmp     w11, w7
    b.hi    Lsuffix_compare
    sub     x12, x10, w11, uxtw #2
    sub     x13, x4, w11, uxtw #2
    ldr     w12, [x12]
    ldr     w13, [x13]
    cmp     w12, w13
    b.ne    Lsuffix_compare
    add     w11, w11, #1
    cmp     w11, #32
    b.lo    Lsuffix_count
Lsuffix_compare:
    cmp     w11, w8
    csel    w9, w7, w9, hi
    csel    w8, w11, w8, hi
    cmp     w8, #32
    b.eq    Lsuffix_done
Lsuffix_next:
    sub     w7, w7, #1
    b       Lsuffix_scan
Lsuffix_done:
    cbz     w9, Lsuffix_none
    add     x10, x0, w9, uxtw #2
    ldr     q0, [x10]
    str     q0, [x2]
    str     w6, [x2]
    sub     w1, w1, w9
    mov     w0, #4
#ifdef NANO_SUFFIX_COMPARE
    cmp     w8, w14
#else
    cmp     w8, #12
#endif
    ccmp    w1, #7, #0, hs
    ccmp    w3, #8, #0, hs
    b.lo    Lsuffix_return
    ldr     q0, [x10, #16]
    str     q0, [x2, #16]
    mov     w0, #8
Lsuffix_return:
    ret
Lsuffix_none:
    mov     w0, #0
    ret
FUNC_END(nano_suffix)
