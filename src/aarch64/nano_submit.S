#include "../asm_macros.h"

// Darwin arm64, public Metal selectors only. Each 160-byte record has
// pipeline, binding count, barrier scope, grid x/y, group x, buffers,
// offsets. A zero grid x means ceil(context/4) for index_score.
// void nano_submit(id encoder, const Dispatch *records, unsigned count,
//                  unsigned scoreGroups)
FUNC_START(nano_submit)
    .cfi_startproc
    stp     x29, x30, [sp, #-48]!
    .cfi_def_cfa_offset 48
    .cfi_offset x29, -48
    .cfi_offset x30, -40
    mov     x29, sp
    .cfi_def_cfa_register x29
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    .cfi_offset x19, -32
    .cfi_offset x20, -24
    .cfi_offset x21, -16
    .cfi_offset x22, -8
    sub     sp, sp, #48
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     w22, w3
    cbz     w21, Lsubmit_done
Lsubmit_loop:
    ldr     w2, [x20, #12]
    cbz     w2, Lsubmit_pipeline
    mov     x0, x19
    bl      "_objc_msgSend$memoryBarrierWithScope:"
Lsubmit_pipeline:
    ldr     x2, [x20]
    mov     x0, x19
    bl      "_objc_msgSend$setComputePipelineState:"
    ldr     w5, [x20, #8]
    add     x2, x20, #32
    add     x3, x20, #96
    mov     x4, #0
    mov     x0, x19
    bl      "_objc_msgSend$setBuffers:offsets:withRange:"
    // MTLSize is passed indirectly. Copy both structures on every call.
    ldp     w8, w9, [x20, #16]
    ldr     w10, [x20, #24]
    cmp     w8, #0
    csel    w8, w22, w8, eq
    mov     x11, #1
    stp     x8, x9, [sp]
    stp     x11, x10, [sp, #16]
    stp     x11, x11, [sp, #32]
    mov     x2, sp
    add     x3, sp, #24
    mov     x0, x19
    bl      "_objc_msgSend$dispatchThreadgroups:threadsPerThreadgroup:"
    add     x20, x20, #160
    subs    w21, w21, #1
    b.ne    Lsubmit_loop
Lsubmit_done:
    mov     sp, x29
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #48
    ret
    .cfi_endproc
FUNC_END(nano_submit)
