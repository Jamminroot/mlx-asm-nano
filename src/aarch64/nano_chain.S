#include "../asm_macros.h"
// executeChain() of nano.m without appended drafts, profiling and the oracle.
// int nano_chain(Chain *c, Graph *g, unsigned steps, unsigned end, unsigned width)
// Chain: 0 prepared, 8 lead (+1, or borrowed in the native MTP pool),
// 16 draft, 24 verify, 32 single,
// 40 block, 48 id encode(Graph*,first,steps,end,width,probe) returning +0,
// 56 prepareUntil, 60 split. Graph.n is at 2048*224.
// Commits lead, then the prepared or a new command; encodes the next step while
// it runs, commits neither of its buffers; waits. Returns 1, or 0 if a command
// did not complete or encode returned nil. Every committed command has been
// waited for by then, and c still owns whatever was prepared.
// The caller supplies the autorelease pool.
//
// x19 c, x20 g, w21 steps, w22 end, x23 command, x24 lead, w25 result.
FUNC_START(nano_chain)
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     w22, w3
    mov     w26, w4
    mov     w25, #1
#ifdef NANO_NATIVE_MTP
    // nano_generate owns the pool containing both prepared commands.
    ldp     x0, x24, [x19]
    stp     xzr, xzr, [x19]
    cbnz    x0, Lchain_ready
#else
    ldr     x0, [x19, #8]
    bl      _objc_autorelease       // nil is fine
    mov     x24, x0
    str     xzr, [x19, #8]
    ldr     x0, [x19]
    cbz     x0, Lchain_encode
    bl      _objc_autorelease
    b       Lchain_ready
#endif
Lchain_encode:
    mov     x0, x20
    mov     w1, #0
    mov     w2, w21
    mov     w3, w22
    mov     w4, w26
    mov     w5, #0
    ldr     x8, [x19, #48]
    blr     x8
Lchain_ready:
    mov     x23, x0
    str     xzr, [x19]
    cbz     x23, Lchain_fail        // before lead changes any recurrent state
    cbz     x24, Lchain_commit
    mov     x0, x24
    bl      "_objc_msgSend$commit"
Lchain_commit:
    mov     x0, x23
    bl      "_objc_msgSend$commit"

    // Next step. Shared token and position words are written after this one.
    ldp     x8, x0, [x19, #16]
    mov     w1, #0
    mov     w4, #4
    cmp     x20, x8
    b.eq    Lchain_prepare
    ldr     w8, [x19, #56]
    cmp     w8, w22
    b.ls    Lchain_wait
    add     x8, x20, #0x70, lsl #12
    ldr     w8, [x8]
    cmp     w8, w21
    b.ne    Lchain_wait
    ldp     x0, x8, [x19, #32]
    cmp     x20, x0
    ccmp    x20, x8, #4, ne
    b.ne    Lchain_wait
    mov     w4, #1
    ldr     w2, [x19, #60]
    cbz     w2, Lchain_prepare
    add     w3, w22, #1
    mov     w5, #0
    ldr     x8, [x19, #48]
    blr     x8
#ifndef NANO_NATIVE_MTP
    bl      _objc_retain
#endif
    str     x0, [x19, #8]
    cmp     x0, #0
    csel    w25, w25, wzr, ne
    ldr     x0, [x19, #32]
    ldr     w1, [x19, #60]
    mov     w4, #1
Lchain_prepare:
    add     x8, x0, #0x70, lsl #12
    ldr     w2, [x8]
    add     w3, w22, w4
    mov     w5, #0
    ldr     x8, [x19, #48]
    blr     x8
#ifndef NANO_NATIVE_MTP
    bl      _objc_retain
#endif
    str     x0, [x19]
    cmp     x0, #0
    csel    w25, w25, wzr, ne

Lchain_wait:
    mov     x0, x23
    bl      "_objc_msgSend$waitUntilCompleted"
    cbz     x24, Lchain_status
    mov     x0, x24
    bl      "_objc_msgSend$waitUntilCompleted"
    mov     x0, x24
    bl      "_objc_msgSend$status"
    cmp     x0, #4
    b.ne    Lchain_fail
Lchain_status:
    mov     x0, x23
    bl      "_objc_msgSend$status"
    cmp     x0, #4
    csel    w0, w25, wzr, eq
Lchain_exit:
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
Lchain_fail:
    mov     w0, #0
    b       Lchain_exit
FUNC_END(nano_chain)
