#include "../asm_macros.h"
// promptAttention() of nano.m.
// void nano_prompt_mqa(id encoder, const Ref a[5], unsigned rows,
//                      unsigned maxTile, id const mqaTile[5])
// a = {q, kv, out, params, index}. Rows whose context still fits the 2048
// window share one list and go in tiles of 4, 2 or 1; every later row has its
// own list and goes alone. params is read once, on entry. maxTile is 1..4
// (3 acts as 2). Offsets advance by at*{67584, 0, 16384, 8, 8192} bytes.
//
// x19 encoder, x20 a, w21 rows, w22 maxTile, x23 mqaTile, w24 dense rows,
// w25 at, w26 tile, w27 count. [sp]: 5 buffers, [sp,40]: 5 offsets,
// [sp,80]: two MTLSize.
FUNC_START(nano_prompt_mqa)
    cbz     w2, Lmqa_empty
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    str     x27, [sp, #80]
    sub     sp, sp, #128
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     w22, w3
    mov     x23, x4
    ldr     x0, [x20, #72]
    bl      "_objc_msgSend$contents"
    ldr     x8, [x20, #80]
    add     x8, x0, x8
    ldr     w8, [x8, #4]            // context length before the first row
    mov     w9, #2048
    subs    w8, w9, w8
    csel    w8, w8, wzr, hi
    cmp     w8, w21
    csel    w24, w8, w21, lo
    mov     w25, #0
Lmqa_next:
    mov     w26, #1
    mov     w8, w21
    subs    w9, w24, w25
    b.ls    Lmqa_tile
    cmp     w9, w22
    csel    w26, w9, w22, lo
    cmp     w26, #3
    cset    w10, eq
    sub     w26, w26, w10
    cmp     w26, #1
    csel    w8, w21, w24, eq        // single rows run on past the window
Lmqa_tile:
    sub     w8, w8, w25
    udiv    w27, w8, w26
    mov     x0, x19
    ldr     x2, [x23, x26, lsl #3]
    bl      "_objc_msgSend$setComputePipelineState:"
    ldp     x8, x9, [x20]
    ldp     x10, x11, [x20, #24]
    ldp     x12, x13, [x20, #48]
    ldp     x14, x15, [x20, #72]
    ldp     x16, x17, [x20, #96]
    stp     x8, x10, [sp]
    stp     x12, x14, [sp, #16]
    str     x16, [sp, #32]
    add     w8, w25, w25, lsl #5
    lsl     w8, w8, #11
    add     x9, x9, x8
    lsl     w8, w25, #14
    add     x13, x13, x8
    lsl     w8, w25, #3
    add     x15, x15, x8
    lsl     w8, w25, #13
    add     x17, x17, x8
    stp     x9, x11, [sp, #40]
    stp     x13, x15, [sp, #56]
    str     x17, [sp, #72]
    mov     x0, x19
    mov     x2, sp
    add     x3, sp, #40
    mov     x4, #0
    mov     x5, #5
    bl      "_objc_msgSend$setBuffers:offsets:withRange:"
    // Both sizes go by reference and the callee owns that storage.
    mov     w8, #16
    mov     w9, #1
    mov     w10, #1024
    stp     x8, x27, [sp, #80]
    stp     x9, x10, [sp, #96]
    stp     x9, x9, [sp, #112]
    mov     x0, x19
    add     x2, sp, #80
    add     x3, sp, #104
    bl      "_objc_msgSend$dispatchThreadgroups:threadsPerThreadgroup:"
    madd    w25, w26, w27, w25
    cmp     w25, w21
    b.lo    Lmqa_next
    mov     sp, x29
    ldr     x27, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
Lmqa_empty:
    ret
FUNC_END(nano_prompt_mqa)
