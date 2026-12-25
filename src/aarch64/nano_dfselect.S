#include "../asm_macros.h"

// Greedy draft chain: the CPU dfSelect(), Darwin arm64. All inputs are BF16.
// Results match the C code compiled with -O3 bit for bit. The sum runs in order
// u=0..255. A product of three BF16 values fits in 24 bits, so fused and split
// multiply-add only differ on underflow; like clang here, split them.
// Leaf code apart from the calls inside this file; no library calls.

// void nano_df_top32(const uint16_t *row, unsigned vocab, unsigned best[32],
//                    float score[32])
// Stable: of equal values the lower index stays first. Missing entries are
// index 0 with -inf. NaN takes the same path as in C.
FUNC_START(nano_df_top32)
    mov     x17, x30
    mov     w9, #0xff800000
    movi    v0.2d, #0
    dup     v1.4s, w9
    stp     q0, q0, [x2]
    stp     q0, q0, [x2, #32]
    stp     q0, q0, [x2, #64]
    stp     q0, q0, [x2, #96]
    stp     q1, q1, [x3]
    stp     q1, q1, [x3, #32]
    stp     q1, q1, [x3, #64]
    stp     q1, q1, [x3, #96]
    fmov    s7, s1                  // score[31]
    mvni    v4.8h, #0x80, lsl #8    // 0x7fff
    mvni    v5.8h, #0x7f            // 0xff80, -inf
    mov     w4, #0                  // index of the block
    // As sign-magnitude integers the values compare without conversion. The
    // filter may pass too much (+0 over -0, all NaN); Lcandidate decides.
Lthreshold:
    fmov    w9, s7
    asr     w9, w9, #16
    asr     w10, w9, #31
    and     w10, w10, #0x7fff
    eor     w9, w9, w10
    dup     v6.8h, w9
Lblock:
    add     w12, w4, #32
    cmp     w12, w1
    b.hi    Lscalar
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
.macro FILTER x, m, t
    sshr    \m\().8h, \x\().8h, #15
    cmhi    \t\().8h, \x\().8h, v5.8h
    and     \m\().16b, \m\().16b, v4.16b
    eor     \m\().16b, \m\().16b, \x\().16b
    cmgt    \m\().8h, \m\().8h, v6.8h
    orr     \m\().16b, \m\().16b, \t\().16b
.endm
    FILTER  v0, v16, v20
    FILTER  v1, v17, v21
    FILTER  v2, v18, v22
    FILTER  v3, v19, v23
    uzp1    v16.16b, v16.16b, v17.16b
    uzp1    v18.16b, v18.16b, v19.16b
    orr     v20.16b, v16.16b, v18.16b
    shrn    v20.8b, v20.8h, #4
    fmov    x9, d20
    cbnz    x9, Lhit
    add     x0, x0, #64
    mov     w4, w12
    b       Lblock
Lhit:
    shrn    v16.8b, v16.8h, #4      // four bits per value
    shrn    v18.8b, v18.8h, #4
    fmov    x9, d16
    fmov    x10, d18
    mov     w14, #0
    cbz     x9, Lsecond
Lcandidate:
    rbit    x11, x9
    clz     x11, x11
    mov     x13, #15
    lsl     x13, x13, x11
    bic     x9, x9, x13
    add     w16, w14, w11, lsr #2   // position in the block
    ldrh    w13, [x0, w16, uxtw #1]
    lsl     w13, w13, #16
    fmov    s0, w13
    add     w11, w4, w16
    fcmp    s0, s0
    b.vs    Lnan
    fcmp    s0, s7
    b.ls    Lrejected
    bl      Linsert
Lrejected:
    cbnz    x9, Lcandidate
Lsecond:
    mov     x9, x10
    mov     x10, #0
    mov     w14, #16
    cbnz    x9, Lcandidate
    add     x0, x0, #64
    mov     w4, w12
    b       Lthreshold
Lnan:                               // may lower score[31]: no more filtering
    add     x0, x0, w16, uxtw #1
    mov     w4, w11
Lscalar:
    cmp     w4, w1
    b.hs    Ltop_done
    ldrh    w13, [x0], #2
    lsl     w13, w13, #16
    fmov    s0, w13
    mov     w11, w4
    add     w4, w4, #1
    fcmp    s0, s7
    b.ls    Lscalar                 // false for NaN
    bl      Linsert
    b       Lscalar
Ltop_done:
    ret     x17
Linsert:                            // s0, index w11; updates s7
    add     x5, x3, #124
    add     x6, x2, #124
Lshift:
    cmp     x5, x3
    b.eq    Lplace
    ldr     s1, [x5, #-4]
    fcmp    s0, s1
    b.le    Lplace                  // true for NaN
    str     s1, [x5], #-4
    ldr     w7, [x6, #-4]
    str     w7, [x6], #-4
    b       Lshift
Lplace:
    str     s0, [x5]
    str     w11, [x6]
    ldr     s7, [x3, #124]
    ret
FUNC_END(nano_df_top32)

// void nano_df_rescore(const float hp[256], const uint16_t *succ,
//                      const unsigned best[32], float score[32])
// score[j] += hp[u]*succ[best[j]][u], u in order. 16 candidates at a time,
// one lane each, so the order inside a sum is untouched.
FUNC_START(nano_df_rescore)
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     w23, #2
Lsixteen:
.macro ROWS a, b
    ldp     w16, w17, [x21], #8
    add     \a, x20, x16, lsl #9
    add     \b, x20, x17, lsl #9
.endm
    ROWS    x0, x1
    ROWS    x2, x3
    ROWS    x4, x5
    ROWS    x6, x7
    ROWS    x8, x9
    ROWS    x10, x11
    ROWS    x12, x13
    ROWS    x14, x15
    ldp     q24, q25, [x22]
    ldp     q26, q27, [x22, #32]
    mov     x16, #0
// One product rounded, then one sum, for four candidates.
.macro STEP op, column, acc, hp
    \op     v30.4s, \column, #16
    fmul    v30.4s, v30.4s, \hp
    fadd    \acc\().4s, \acc\().4s, v30.4s
.endm
// Eight successor rows by eight dimensions, transposed as BF16.
.macro EIGHT a, b, c, d, e, f, g, h, lo, hi
    ldr     q0, [\a, x16]
    ldr     q1, [\b, x16]
    ldr     q2, [\c, x16]
    ldr     q3, [\d, x16]
    ldr     q4, [\e, x16]
    ldr     q5, [\f, x16]
    ldr     q6, [\g, x16]
    ldr     q7, [\h, x16]
    trn1    v16.8h, v0.8h, v1.8h
    trn2    v17.8h, v0.8h, v1.8h
    trn1    v18.8h, v2.8h, v3.8h
    trn2    v19.8h, v2.8h, v3.8h
    trn1    v20.8h, v4.8h, v5.8h
    trn2    v21.8h, v4.8h, v5.8h
    trn1    v22.8h, v6.8h, v7.8h
    trn2    v23.8h, v6.8h, v7.8h
    trn1    v0.4s, v16.4s, v18.4s   // u=0 and 4, first four rows
    trn1    v1.4s, v17.4s, v19.4s
    trn2    v2.4s, v16.4s, v18.4s
    trn2    v3.4s, v17.4s, v19.4s
    trn1    v4.4s, v20.4s, v22.4s   // the other four
    trn1    v5.4s, v21.4s, v23.4s
    trn2    v6.4s, v20.4s, v22.4s
    trn2    v7.4s, v21.4s, v23.4s
    STEP    shll, v0.4h, \lo, v28.s[0]
    STEP    shll, v4.4h, \hi, v28.s[0]
    STEP    shll, v1.4h, \lo, v28.s[1]
    STEP    shll, v5.4h, \hi, v28.s[1]
    STEP    shll, v2.4h, \lo, v28.s[2]
    STEP    shll, v6.4h, \hi, v28.s[2]
    STEP    shll, v3.4h, \lo, v28.s[3]
    STEP    shll, v7.4h, \hi, v28.s[3]
    STEP    shll2, v0.8h, \lo, v29.s[0]
    STEP    shll2, v4.8h, \hi, v29.s[0]
    STEP    shll2, v1.8h, \lo, v29.s[1]
    STEP    shll2, v5.8h, \hi, v29.s[1]
    STEP    shll2, v2.8h, \lo, v29.s[2]
    STEP    shll2, v6.8h, \hi, v29.s[2]
    STEP    shll2, v3.8h, \lo, v29.s[3]
    STEP    shll2, v7.8h, \hi, v29.s[3]
.endm
Ldimensions:
    add     x17, x19, x16, lsl #1
    ldp     q28, q29, [x17]
    EIGHT   x0, x1, x2, x3, x4, x5, x6, x7, v24, v25
    EIGHT   x8, x9, x10, x11, x12, x13, x14, x15, v26, v27
    add     x16, x16, #16
    cmp     x16, #512
    b.ne    Ldimensions
    stp     q24, q25, [x22], #32
    stp     q26, q27, [x22], #32
    subs    w23, w23, #1
    b.ne    Lsixteen
    ldp     x21, x22, [sp, #16]
    ldp     x23, x24, [sp, #32]
    ldp     x19, x20, [sp], #48
    ret
FUNC_END(nano_df_rescore)

// void nano_dfselect(const uint16_t *logits, const uint16_t *hidden,
//     const uint16_t *pred, const uint16_t *succ, unsigned *path,
//     unsigned rows, unsigned vocab)
// logits[rows][vocab], hidden[rows][256]; row 0 is not read. path[0] is the
// predecessor of row 1; path[1..rows-1] is written.
FUNC_START(nano_dfselect)
    .cfi_startproc
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    .cfi_def_cfa x29, 80
    .cfi_offset x29, -80
    .cfi_offset x30, -72
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    str     x25, [sp, #64]
    .cfi_offset x19, -64
    .cfi_offset x20, -56
    .cfi_offset x21, -48
    .cfi_offset x22, -40
    .cfi_offset x23, -32
    .cfi_offset x24, -24
    .cfi_offset x25, -16
    sub     sp, sp, #1280           // best[32], score[32], hp[256]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     w24, w5
    mov     w25, w6
Lrow:
    cmp     w24, #2
    b.lo    Lselect_done
    sub     w24, w24, #1
    add     x19, x19, x25, lsl #1
    add     x20, x20, #512
    mov     x0, x19
    mov     w1, w25
    mov     x2, sp
    add     x3, sp, #128
    bl      _nano_df_top32

    // hidden*pred is common to all candidates.
    ldr     w9, [x23], #4
    add     x9, x21, x9, lsl #9
    mov     x10, x20
    add     x11, sp, #256
    mov     w12, #32
Lproduct:
    ldr     q0, [x10], #16
    ldr     q1, [x9], #16
    shll    v2.4s, v0.4h, #16
    shll2   v3.4s, v0.8h, #16
    shll    v4.4s, v1.4h, #16
    shll2   v5.4s, v1.8h, #16
    fmul    v2.4s, v2.4s, v4.4s
    fmul    v3.4s, v3.4s, v5.4s
    stp     q2, q3, [x11], #32
    subs    w12, w12, #1
    b.ne    Lproduct
    add     x0, sp, #256
    mov     x1, x22
    mov     x2, sp
    add     x3, sp, #128
    bl      _nano_df_rescore

    // First maximum; best[0] if nothing exceeds -inf.
    mov     x9, sp
    add     x10, sp, #128
    ldr     w0, [x9]
    mov     w11, #0xff800000
    fmov    s0, w11
    mov     w12, #32
Lpeak:
    ldr     s1, [x10], #4
    ldr     w11, [x9], #4
    fcmp    s1, s0
    fcsel   s0, s1, s0, gt
    csel    w0, w11, w0, gt
    subs    w12, w12, #1
    b.ne    Lpeak
    str     w0, [x23]
    b       Lrow
Lselect_done:
    mov     sp, x29
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldr     x25, [sp, #64]
    ldp     x29, x30, [sp], #80
    ret
    .cfi_endproc
FUNC_END(nano_dfselect)
