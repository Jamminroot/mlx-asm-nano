#include "../asm_macros.h"
// mtpEncodeRows() of nano_mtp.inc with mtpSyncEncodeAt(), mtpIndexEncode(),
// the sparse index query, nano_fork_select and nano_fork_high encoders, for
// batched fork requests without audit.
// int nano_mtp_rows(id encoder, const NanoMtpRows *c, unsigned pos, int propose)
// Encodes the confirmed rows [synced,pos-1) in batches and, with propose, the
// root row pos-1 and the provisional row pos through the whole MTP body.
// Returns the new synced position, or before encoding anything
// -1: history overwritten, -2: rows past 2048 without index keys, -3: position.
// Graphs are only read; every changed binding lives in the frame. The encoder
// is serial, so there are no barriers. Layout of c: nano_mtp_rows.inc.
//
// x19 encoder, x20 c, w21 pos, w22 row, w23 end, w24 rows, w25 at,
// x26 step or tile rows, x27 mtpBody.steps, w28 tiles.
// Frame: 0 buffers[8], 64 offsets[8], 128 size, 152 group size (24 bytes each),
// 240 group counts of an indirect pass or 0, 248 offset of its next arguments.
// 176 pipeline, 184 argument count, 192 lr of a leaf call, 200 lr of Lrows_index,
// 208 {buffer,offset} of x for index keys, 224 parameter offset of the row.
#define C_BODY      0
#define C_QUERY     8
#define C_SHORT     16
#define C_HIGHDOT   24
#define C_ROOT      32
#define C_NEXT      40
#define C_IDS       48
#define C_ARGS      56
#define C_INPUT     64
#define C_PARAMS    88
#define C_A         112
#define C_BASE      136
#define C_X         160
#define C_ICFG      184
#define C_IW        208
#define C_IY        232
#define C_INORM     256
#define C_IBIAS     280
#define C_IKEYS     304
#define C_META      328
#define C_PINPUT    376
#define C_PNORM     384
#define C_PKEY      392
#define C_PROJ      400
#define C_KV        408
#define C_IPROJ     416
#define C_WORDS     424
#define C_SYNCED    440
#define C_CAPACITY  444
#define C_PARAMCAP  448
#define C_LONG      452
#define C_PLAIN     456
#define C_HIGH      460
#define C_SHAPES    464
#define C_YIELD     488
#define C_YWORDS    496
#define C_THIRD     504
#define C_THIRDW    528
#define C_AFTER     536
#define C_TOPS      540
#define STEP        224
#define ARG(s,a)    ((s)*STEP+32+(a)*24)

// Argument i from a Ref of c, optionally advanced by x\add.
.macro CREF i, off, add
    ldp     x8, x9, [x20, #\off]
.ifnb \add
    add     x9, x9, \add
.endif
    str     x8, [sp, #8*\i]
    str     x9, [sp, #64+8*\i]
.endm
// Argument i from a Ref of mtpBody.
.macro BREF i, off
    add     x10, x27, #\off
    ldp     x8, x9, [x10]
    str     x8, [sp, #8*\i]
    str     x9, [sp, #64+8*\i]
.endm
// threads = width x height, groups of group; count arguments.
.macro SIZES width, height, group, count
    mov     x8, #\width
    mov     x10, #1
    mov     x11, #\group
    stp     x8, \height, [sp, #128]
    stp     x10, x11, [sp, #144]
    stp     x10, x10, [sp, #160]
    mov     x8, #\count
    str     x8, [sp, #184]
.endm
// Eight-row tiles, then one exact tail: at w25, rows per tile w26, tiles w28.
.macro TILE done
    subs    w8, w24, w25
    b.ls    \done
    mov     w26, #8
    lsr     w28, w8, #3
    cmp     w8, #8
    csel    w26, w26, w8, hs
    csinc   w28, w28, wzr, hs
.endm
.macro TILE_SEND table
    ldr     x8, [x20, #\table]
    ldr     x8, [x8, w26, uxtw #3]
    str     x8, [sp, #176]
    bl      Lrows_threads
    madd    w25, w26, w28, w25
.endm

FUNC_START(nano_mtp_rows)
    ldr     w8, [x1, #C_SYNCED]
    ldr     w9, [x1, #C_SYNCED+4]
    subs    w10, w2, w8
    b.ls    Lrows_history
    cmp     w10, w9
    b.hi    Lrows_history
    cmp     w3, #0
    mov     w11, #-1
    csinc   w11, w11, wzr, eq           // end = propose ? pos+1 : pos-1
    ldr     x12, [x1, #C_SHAPES]
    cmp     x12, #0
    ccmp    w3, #0, #4, ne
    cinc    w11, w11, ne                // a third pass
    add     w11, w2, w11
    ldr     w9, [x1, #C_PARAMCAP]
    ldr     w10, [x1, #C_PARAMCAP+4]
    cbnz    w10, Lrows_range
    cmp     w11, #2048
    b.hi    Lrows_short
Lrows_range:
    sub     w10, w2, #1
    cmp     w10, w9
    b.hi    Lrows_position

    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #256
    str     xzr, [sp, #240]
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     w23, w11
    mov     w22, w8
    ldr     x27, [x20, #C_BODY]

    // args[t] = {ids[t+1], t} for every row whose token is known.
    cmp     w3, #0
    csel    w9, w21, w10, ne
    subs    w9, w9, w8
    b.eq    Lrows_filled
    ldp     x10, x11, [x20, #C_IDS]
    add     x10, x10, w8, uxtw #2
    add     x10, x10, #4
    add     x11, x11, w8, uxtw #3
    subs    w9, w9, #4
    b.lo    Lrows_fill_tail
    dup     v1.4s, w8
    movi    v2.4s, #4
    mov     x12, #0x100000000
    mov     x13, #2
    movk    x13, #3, lsl #32
    fmov    d3, x12
    mov     v3.d[1], x13
    add     v1.4s, v1.4s, v3.4s
Lrows_fill:
    ldr     q0, [x10], #16
    st2     {v0.4s, v1.4s}, [x11], #32
    add     v1.4s, v1.4s, v2.4s
    add     w8, w8, #4
    subs    w9, w9, #4
    b.hs    Lrows_fill
Lrows_fill_tail:
    adds    w9, w9, #4
    b.eq    Lrows_filled
Lrows_fill_one:
    ldr     w12, [x10], #4
    stp     w12, w8, [x11], #8
    add     w8, w8, #1
    subs    w9, w9, #1
    b.ne    Lrows_fill_one
Lrows_filled:

    // Confirmed rows, at most 128 at a time and never across the ring's end.
Lrows_chunk:
    sub     w8, w21, #1
    subs    w24, w8, w22
    b.ls    Lrows_body
    mov     w9, #128
    cmp     w24, w9
    csel    w24, w24, w9, lo
    ldr     w9, [x20, #C_CAPACITY]
    udiv    w10, w22, w9
    msub    w10, w10, w9, w22           // slot
    sub     w9, w9, w10
    cmp     w24, w9
    csel    w24, w24, w9, lo
    mov     w11, #12288
    umull   x12, w10, w11
    lsl     x13, x22, #3
    str     x13, [sp, #224]
    CREF    1, C_INPUT, x12
    BREF    0, ARG(0,0)
    BREF    2, ARG(0,2)
    BREF    3, ARG(0,3)
    CREF    4, C_A
    CREF    5, C_PARAMS, x13
    SIZES   256, x24, 256, 6
    ldr     x8, [x20, #C_PINPUT]
    str     x8, [sp, #176]
    bl      Lrows_threads

    mov     w25, #0
Lrows_proj:
    TILE    Lrows_norm
    BREF    0, ARG(1,0)
    BREF    1, ARG(1,1)
    mov     w11, #12288
    umull   x12, w25, w11
    CREF    3, C_BASE, x12
    lsl     x12, x12, #1
    CREF    2, C_A, x12
    SIZES   98304, x28, 128, 4
    TILE_SEND C_PROJ
    b       Lrows_proj
Lrows_norm:
    CREF    0, C_BASE
    BREF    1, ARG(2,1)
    CREF    2, C_X
    SIZES   256, x24, 256, 3
    ldr     x8, [x20, #C_PNORM]
    str     x8, [sp, #176]
    bl      Lrows_threads

    mov     w25, #0
Lrows_kv:
    TILE    Lrows_keys
    BREF    0, ARG(4,1)
    BREF    1, ARG(5,1)
    BREF    3, ARG(6,2)
    mov     w11, #12288
    umull   x12, w25, w11
    CREF    2, C_X, x12
    ldr     x12, [sp, #224]
    add     x12, x12, w25, uxtw #3
    CREF    4, C_PARAMS, x12
    SIZES   16384, x28, 128, 5
    TILE_SEND C_KV
    b       Lrows_kv
Lrows_keys:
    ldr     w8, [x20, #C_LONG]
    cbz     w8, Lrows_chunk_next
    ldp     x8, x9, [x20, #C_X]
    stp     x8, x9, [sp, #208]
    bl      Lrows_index
Lrows_chunk_next:
    add     w22, w22, w24
    b       Lrows_chunk

    // The root row, then the provisional row with the token picked for it.
Lrows_body:
    sub     w22, w21, #1
    mov     w24, #1
    cmp     w22, w23
    b.hs    Lrows_done                  // nothing proposed
    ldr     x8, [x20, #C_SHAPES]
    cbz     x8, Lrows_row
    ldr     x8, [x20, #C_YWORDS]
    str     xzr, [x8, #32]              // passes opened, outcome
Lrows_row:
    cmp     w22, w23
    b.hs    Lrows_done
    lsl     x8, x22, #3
    str     x8, [sp, #224]
    ldr     x8, [x20, #C_SHAPES]
    cbz     x8, Lrows_direct
    subs    w8, w22, w21                // 0 and 1 are dispatched indirectly
    b.lo    Lrows_direct
    ldr     x9, [x20, #C_YWORDS]
    add     x9, x9, #256
    mov     w10, #192
    umaddl  x9, w8, w10, x9
    mov     w10, #576
    mov     w11, #640
    umaddl  x10, w8, w10, x11
    stp     x9, x10, [sp, #240]
Lrows_direct:
    mov     x1, x27
    bl      Lrows_load
    cmp     w22, w21
    b.hs    Lrows_hidden
    ldr     x8, [x20, #C_INPUT]
    ldr     w9, [x20, #C_CAPACITY]
    udiv    w10, w22, w9
    msub    w10, w10, w9, w22
    mov     w11, #12288
    umull   x9, w10, w11
    b       Lrows_input
Lrows_hidden:                           // shared_head_norm of the root row
    ldr     x10, [x20, #C_SHORT]
    ldp     x8, x9, [x10, #ARG(0,2)]
Lrows_input:
    str     x8, [sp, #8]
    str     x9, [sp, #72]
    ldr     x8, [sp, #224]
    str     x8, [sp, #64+8*5]
    bl      Lrows_groups
    mov     w25, #5                     // eh_proj, attn_norm, Q, K, V
    add     x26, x27, #STEP
    bl      Lrows_steps
    mov     x1, x26                     // cache_kv
    bl      Lrows_load
    ldr     x8, [sp, #224]
    str     x8, [sp, #64+8*3]
    bl      Lrows_groups
    ldr     w8, [x20, #C_LONG]
    cbz     w8, Lrows_attention
    add     x10, x27, #ARG(2,2)
    ldp     x8, x9, [x10]
    stp     x8, x9, [sp, #208]
    bl      Lrows_index
    cmp     w22, #2048
    b.lo    Lrows_attention

    // The 2048 keys for this row; meta is captured per depth.
    sub     w8, w22, w21
    add     w8, w8, #1                  // depth 0 or 1
    add     x9, x20, #C_WORDS
    cmp     w8, #2
    b.eq    Lrows_third
    ldr     x9, [x9, x8, lsl #3]
    add     x10, x20, #C_META
    mov     w11, #24
    madd    x28, x8, x11, x10
    b       Lrows_meta
Lrows_third:
    ldr     x9, [x20, #C_THIRDW]
    add     x28, x20, #C_THIRD
Lrows_meta:
    str     w22, [x9, #4]
    ldr     x26, [x20, #C_QUERY]
    mov     w25, #3
    bl      Lrows_steps
    mov     x1, x26
    bl      Lrows_load
    ldp     x8, x9, [x28]
    str     x8, [sp, #8*4]
    str     x9, [sp, #64+8*4]
    add     w8, w22, #4                 // only positions 0..t
    lsr     w8, w8, #2
    str     x8, [sp, #128]
    bl      Lrows_groups
    ldr     w25, [x20, #C_TOPS]         // the row is their last argument
Lrows_top:
    add     x26, x26, #STEP
    mov     x1, x26
    bl      Lrows_load
    ldr     x10, [sp, #184]
    add     x10, sp, x10, lsl #3
    ldp     x8, x9, [x28]
    stur    x8, [x10, #-8]
    str     x9, [x10, #64-8]
    bl      Lrows_groups
    subs    w25, w25, #1
    b.ne    Lrows_top
Lrows_attention:
    add     x1, x27, #7*STEP
    bl      Lrows_load
    ldr     x8, [sp, #224]
    str     x8, [sp, #64+8*3]
    bl      Lrows_groups
    ldr     w25, [x20, #C_AFTER]        // the rest of the body
    add     x26, x27, #8*STEP
    bl      Lrows_steps
    mov     w25, #1
    ldr     x26, [x20, #C_SHORT]
    bl      Lrows_steps

    ldr     w8, [x20, #C_HIGH]
    cbz     w8, Lrows_choose
    ldr     x1, [x20, #C_HIGHDOT]
    bl      Lrows_load
    ldr     w8, [x20, #C_HIGH]
    str     x8, [sp, #128]
    bl      Lrows_groups
Lrows_choose:
    add     x9, x20, #C_SHAPES
    ldr     x10, [x9]
    cbz     x10, Lrows_fork
    sub     w8, w22, w21
    add     w8, w8, #1
    ldr     x26, [x9, w8, uxtw #3]
    mov     w25, #1
    bl      Lrows_steps                 // tile statistics
    mov     x1, x26
    bl      Lrows_load
    sub     w8, w21, #1                 // the root's entry in every pass
    lsl     x8, x8, #3
    str     x8, [sp, #64+8*1]
    b       Lrows_pick
Lrows_fork:
    add     w8, w22, #1
    cmp     w8, w21
    ldp     x9, x10, [x20, #C_ROOT]
    csel    x26, x9, x10, eq
    ldr     w9, [x20, #C_PLAIN]
    ccmp    w9, #0, #0, ne              // eq: selection kernels, provisional row
    cset    w28, ne
    add     w8, w22, #1
    cmp     w8, w21
    csinc   w28, w28, wzr, ne           // the root always writes the next token
    mov     w25, #1
    bl      Lrows_steps
    mov     x1, x26
    bl      Lrows_load
    cbz     w28, Lrows_pick
    ldr     x8, [sp, #224]
    str     x8, [sp, #64+8*1]
    sub     w8, w22, w21
    add     w8, w8, #1
    lsl     x8, x8, #3
    str     x8, [sp, #64+8*2]
Lrows_pick:
    bl      Lrows_groups
    add     w22, w22, #1
    b       Lrows_row

Lrows_done:
    // end is pos+1 or pos-1; synced becomes pos or pos-1.
    cmp     w23, w21
    csel    w0, w21, w23, hi
    mov     sp, x29
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret
Lrows_history:
    mov     w0, #-1
    ret
Lrows_short:
    mov     w0, #-2
    ret
Lrows_position:
    mov     w0, #-3
    ret

// Index keys of w24 rows: indexer.attn_k, then index_key.
Lrows_index:
    str     x30, [sp, #200]
    mov     w25, #0
Lrows_iproj:
    TILE    Lrows_ikey
    CREF    0, C_ICFG
    CREF    1, C_IW
    ldp     x8, x9, [sp, #208]
    mov     w11, #12288
    umaddl  x9, w25, w11, x9
    str     x8, [sp, #8*2]
    str     x9, [sp, #64+8*2]
    lsl     x12, x25, #9
    CREF    3, C_IY, x12
    SIZES   4096, x28, 128, 4
    TILE_SEND C_IPROJ
    b       Lrows_iproj
Lrows_ikey:
    CREF    0, C_IY
    CREF    1, C_INORM
    CREF    2, C_IBIAS
    CREF    3, C_IKEYS
    ldr     x12, [sp, #224]
    CREF    4, C_PARAMS, x12
    SIZES   128, x24, 128, 5
    ldr     x8, [x20, #C_PKEY]
    str     x8, [sp, #176]
    ldr     x30, [sp, #200]
    b       Lrows_threads

// w25 unchanged steps from x26, which advances past them.
Lrows_steps:
    str     x30, [sp, #200]
Lrows_steps_next:
    mov     x1, x26
    bl      Lrows_load
    bl      Lrows_groups
    add     x26, x26, #STEP
    subs    w25, w25, #1
    b.ne    Lrows_steps_next
    ldr     x30, [sp, #200]
    ret

// Step x1 into the frame: threads/group x 1 groups. ld3 splits {b,off,stride}.
Lrows_load:
    ldr     x8, [x1]
    ldp     w9, w10, [x1, #12]
    ldr     w11, [x1, #20]
    udiv    w9, w9, w10
    mov     x12, #1
    stp     x9, x12, [sp, #128]
    stp     x12, x10, [sp, #144]
    stp     x12, x12, [sp, #160]
    stp     x8, x11, [sp, #176]
    add     x13, x1, #32
    ld3     {v0.2d, v1.2d, v2.2d}, [x13], #48
    ld3     {v3.2d, v4.2d, v5.2d}, [x13], #48
    ld3     {v16.2d, v17.2d, v18.2d}, [x13], #48
    ld3     {v19.2d, v20.2d, v21.2d}, [x13]
    stp     q0, q3, [sp]
    stp     q16, q19, [sp, #32]
    stp     q1, q4, [sp, #64]
    stp     q17, q20, [sp, #96]
    ret

// Send the frame. Both sizes go by reference and the callee owns that storage;
// they are written again for every dispatch.
Lrows_groups:
    str     x30, [sp, #192]
    ldr     x9, [sp, #240]
    cbnz    x9, Lrows_indirect
    bl      Lrows_bind
    ldr     x30, [sp, #192]
    b       "_objc_msgSend$dispatchThreadgroups:threadsPerThreadgroup:"
Lrows_threads:
    str     x30, [sp, #192]
    ldr     x9, [sp, #240]
    cbz     x9, Lrows_threads_direct
    ldr     x8, [sp, #128]
    ldr     x10, [sp, #152]
    udiv    x8, x8, x10
    str     x8, [sp, #128]
    b       Lrows_indirect
Lrows_threads_direct:
    bl      Lrows_bind
    ldr     x30, [sp, #192]
    b       "_objc_msgSend$dispatchThreads:threadsPerThreadgroup:"
// The group count goes to the shared table. The gate at the end of the
// previous pass copies it to the arguments, or leaves zero groups there.
Lrows_indirect:
    ldr     x8, [sp, #128]
    str     w8, [x9], #4
    str     x9, [sp, #240]
    bl      Lrows_bind
    ldr     x2, [x20, #C_YIELD]
    ldr     x3, [sp, #248]
    add     x8, x3, #12
    str     x8, [sp, #248]
    add     x4, sp, #152
    ldr     x30, [sp, #192]
    b       "_objc_msgSend$dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:"
Lrows_bind:
    str     x30, [sp, #232]
    mov     x0, x19
    ldr     x2, [sp, #176]
    bl      "_objc_msgSend$setComputePipelineState:"
    mov     x0, x19
    mov     x2, sp
    add     x3, sp, #64
    mov     x4, #0
    ldr     x5, [sp, #184]
    bl      "_objc_msgSend$setBuffers:offsets:withRange:"
    mov     x0, x19
    add     x2, sp, #128
    add     x3, sp, #152
    ldr     x30, [sp, #232]
    ret
FUNC_END(nano_mtp_rows)

// void nano_yield_count(unsigned accepted): one tree cycle of this request.
FUNC_START(nano_yield_count)
    adrp    x8, _yieldOutcome@PAGE
    ldr     x8, [x8, _yieldOutcome@PAGEOFF]
    cbz     x8, Lcount_done
    ldr     w8, [x8]
    cmp     w8, #5
    b.hi    Lcount_done
    cmp     w0, #4
    b.hi    Lcount_done
    add     w8, w8, w8, lsl #2
    add     w8, w8, w0
    adrp    x9, _nano_yield_counts@PAGE
    add     x9, x9, _nano_yield_counts@PAGEOFF
    ldr     w10, [x9, w8, uxtw #2]
    add     w10, w10, #1
    str     w10, [x9, w8, uxtw #2]
Lcount_done:
    ret
FUNC_END(nano_yield_count)
