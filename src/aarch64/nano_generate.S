#include "../asm_macros.h"

// Production request state machine. CPU owns the committed prefix at x21;
// a verifier may see provisional rows but they are never published directly.
// x19 request, x20 IDs, w21 consumed, w22 prompt, w23 exclusive end,
// w24 policy (bit 1 is mutable drafting), x25 plan, x26 autorelease pool,
// w27 first output index, w28 output count.
.equ GEN_SPAN, 96
.equ GEN_PLAN, 128
.equ GEN_WINDOW, 192
.equ GEN_CREDIT, 200
.equ GEN_SEEDS, 208
.equ GEN_LEFT, 280
.equ GEN_TARGET_ONLY, 284

FUNC_START(nano_generate)
    stp x29,x30,[sp,#-288]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    ldr x8,[x19]
    ldr x20,[x8,#8]
    ldp w21,w22,[x19,#80]
    ldp w23,w24,[x19,#88]
    add x25,sp,#GEN_PLAN
    str xzr,[sp,#GEN_SPAN]
    ldr w9,[x8,#40]
    ldr w10,[x19,#100]
    stp w9,w10,[sp,#GEN_SPAN+8]
    str xzr,[sp,#GEN_WINDOW]
    mov w8,#112
    str w8,[sp,#GEN_CREDIT]
    mov w28,#0
#ifdef NANO_NATIVE_MTP
    bl _objc_autoreleasePoolPush
    mov x26,x0
    mov w8,#8
    str w8,[sp,#GEN_LEFT]
    adrp x8,_nano_mtp_host@PAGE
    add x8,x8,_nano_mtp_host@PAGEOFF
    ldr w8,[x8,#140]
    str w8,[sp,#GEN_TARGET_ONLY]
#endif
Lgen_next:
#ifdef NANO_NATIVE_MTP
    cmp w21,w22
    b.hi Lgen_decoding
    mov x0,x19
    mov w1,w21
    add x2,sp,#GEN_SPAN
    bl _nano_checkpoint_step
Lgen_decoding:
#endif
    cmp w21,w23
    b.hs Lgen_finish
    ldr x8,[x19]
    ldr x8,[x8,#32]
    ldr w8,[x8]
    cbnz w8,Lgen_finish
#ifndef NANO_NATIVE_MTP
    bl _objc_autoreleasePoolPush
    mov x26,x0
#endif
#ifdef NANO_NATIVE_MTP
    ldr w8,[sp,#GEN_TARGET_ONLY]
    cbnz w8,Lgen_no_flush
    mov w0,w21
    bl _nano_mtp_flush
    cbz w0,Lgen_error
Lgen_no_flush:
#endif
    mov x0,x20
    mov w1,w21
    mov w2,w22
    add x3,sp,#GEN_SPAN
    ldr w4,[x19,#96]
    bl _nano_prompt_step
    mov w3,w0
    mov x0,x20
    mov w1,w21
    mov w2,w23
    ldr w8,[sp,#GEN_SPAN+16]
    cmp w8,#0
    cset w4,ne
    orr w4,w24,w4,lsl #5
    ldr w8,[sp,#GEN_SPAN+24]
    orr w4,w4,w8,lsl #6
    mov x5,x25
    bl _nano_plan
    ldr w8,[x25,#36]
    cbz w8,Lgen_prepare
    ldr x8,[x19,#48]
    ldr x8,[x8]
    cbz x8,Lgen_prepare
    ldr x8,[x19,#56]
    blr x8
Lgen_prepare:
    ldr x8,[x19,#40]
    ldr w9,[x25,#44]
    str w9,[x8]
    ldr w8,[x25,#40]
    cbnz w8,Lgen_tree
    ldr w8,[x25,#36]
    cbz w8,Lgen_plain
    ldr w8,[x25,#32]
    cbnz w8,Lgen_path
    // Linear DFlash: the callback only submits the draft graph and
    // invokes nano_dfselect; the verifier still runs through nano_linear.
    mov w0,w21
    mov x1,x25
    ldr x8,[x19,#64]
    blr x8
Lgen_path:
    mov x1,x25
    b Lgen_params
Lgen_plain:
    add x1,x20,x21,lsl #2
Lgen_params:
    ldr x0,[x19,#8]
    mov w2,w21
    ldr w3,[x25,#52]
    ldr w4,[x25,#36]
    bl _nano_params
    ldr w8,[x25,#52]
    add w21,w21,w8
    ldr w0,[x25,#48]
    mov w1,w21
    cmp w21,w22
    cset w2,lo
    ldr w3,[sp,#GEN_SPAN+28]
    ubfx w4,w24,#1,#1
    ldr x8,[x19,#72]
    blr x8
    cmp w21,w22
    b.lo Lgen_continue
    ldr w3,[x25,#56]
    sub w27,w21,w3
    add w27,w27,#1
    mov x4,#0
    ldr w8,[x25,#48]
    cbz w8,Lgen_mask
    ldr w8,[sp,#GEN_SPAN+24]
    cbz w8,Lgen_linear
Lgen_mask:
    ldr x4,[x19,#24]
Lgen_linear:
    ldr x0,[x19]
    mov w1,w27
    mov x2,x25
    bl _nano_linear
    cbz w0,Lgen_error
    mov w28,w0
#ifdef NANO_NATIVE_MTP
    cmp w27,w22
    b.ls Lgen_emit
    ldr w8,[sp,#GEN_TARGET_ONLY]
    cbnz w8,Lgen_emit
    sub w0,w27,#1
    mov w1,w28
    ldr w2,[x25,#52]
    bl _nano_mtp_accept
    cbz w0,Lgen_error
#endif
    b Lgen_emit

Lgen_tree:
    ldr x9,[x19,#8]
    ldr w10,[x20,x21,lsl #2]
    stp w10,w21,[x9]
    ldr x9,[x19]
    ldp x10,x11,[x9,#16]
    ldr x11,[x11]
    str x11,[sp,#GEN_SEEDS]
    add x0,sp,#GEN_SEEDS
    ldr x1,[x19,#16]
    lsl w2,w8,#2
    ldr w3,[x9,#40]
    mov w4,#0
    ldr s0,[x19,#116]
    ldr s1,[x10]
    ldr s2,[x9,#44]
    bl _nano_init_draw
    ldr x0,[x19,#120]
    ldr x1,[x19,#128]
    mov w2,w21
    ldr w3,[x25,#40]
    ldr w4,[x19,#136]
    bl _nano_tree_run
    cbz w0,Lgen_error
    add w27,w21,#1
    add x0,x20,x27,lsl #2
    ldr x1,[x19,#16]
    ldr w8,[x1,#116]
    str w8,[x19,#140]
    ldr w2,[x25,#40]
    lsl w2,w2,#2
    ldr x8,[x19]
    ldp x9,x3,[x8,#16]
    ldr s0,[x9]
    fcmp s0,#0.0
    csel x3,x3,xzr,gt
    add x4,sp,#GEN_SEEDS
    bl _nano_commit_ids
    cbz w0,Lgen_error
    mov w28,w0
#ifdef NANO_NATIVE_MTP
    ldr x8,[x19,#16]
    ldr w2,[x8,#96]
    cmp w2,w28
    b.ne Lgen_error
    mov w0,w21
    mov w1,w28
    bl _nano_mtp_accept
    cbz w0,Lgen_error
    mov w0,w28
    bl _nano_yield_count
#endif
Lgen_emit:
    add w21,w27,w28
    sub w21,w21,#1
    ldr x0,[x19,#32]
    add x1,x20,x27,lsl #2
    ldr x2,[x19,#144]
    mov w3,w28
    ldr w4,[sp,#GEN_SPAN+8]
    mov w5,#1
    bl _nano_emit
    tbnz w0,#31,Lgen_error
    ldr w8,[x20,x21,lsl #2]
    ldr w9,[sp,#GEN_SPAN+8]
    cmp w8,w9
    b.eq Lgen_eos
    ldr w8,[x19,#104]
    cbz w8,Lgen_continue
    ldr w8,[x25,#36]
    cbz w8,Lgen_continue
    ldr w8,[x25,#32]
    cbnz w8,Lgen_continue
    ldr w1,[x25,#40]
    mov w3,#6
    cbnz w1,Lgen_tree_adapt
    mov w1,#1
    b Lgen_window
Lgen_tree_adapt:
    ldr w3,[x19,#112]
    cbz w3,Lgen_threshold
    mov w2,w1
    mov w1,w28
    ldr w0,[sp,#GEN_CREDIT]
    bl _nano_credit
    str w0,[sp,#GEN_CREDIT]
    cmp w0,#0
    b.gt Lgen_continue
    b Lgen_cut
Lgen_threshold:
    ldr w3,[x19,#108]
Lgen_window:
    add x0,sp,#GEN_WINDOW
    sub w2,w28,w1
    bl _nano_window
    cbnz w0,Lgen_continue
Lgen_cut:
    bic w24,w24,#2
Lgen_continue:
#ifdef NANO_NATIVE_MTP
    // Bound transient Metal objects to eight iterations. Commands prepared
    // ahead are borrowed except while crossing a pool boundary.
    ldr w8,[sp,#GEN_LEFT]
    subs w8,w8,#1
    str w8,[sp,#GEN_LEFT]
    b.ne Lgen_next
    ldr x8,[x19,#48]
    ldp x0,x27,[x8]
    cbz x0,Lgen_rotate
    bl _objc_retain
    cbz x27,Lgen_rotate
    mov x0,x27
    bl _objc_retain
Lgen_rotate:
    mov x0,x26
    bl _objc_autoreleasePoolPop
    bl _objc_autoreleasePoolPush
    mov x26,x0
    ldr x8,[x19,#48]
    ldr x0,[x8]
    cbz x0,Lgen_reset
    bl _objc_autorelease
    cbz x27,Lgen_reset
    mov x0,x27
    bl _objc_autorelease
Lgen_reset:
    mov w8,#8
    str w8,[sp,#GEN_LEFT]
    b Lgen_next
Lgen_eos:
Lgen_finish:
    bl _nano_drop
    bl _nano_tree_forget
    mov x0,x26
    bl _objc_autoreleasePoolPop
#else
    mov x0,x26
    bl _objc_autoreleasePoolPop
    b Lgen_next
Lgen_eos:
    mov x0,x26
    bl _objc_autoreleasePoolPop
Lgen_finish:
#endif
    str w21,[x19,#80]
    str w24,[x19,#92]
    ldr w8,[x20,x21,lsl #2]
    cmp w28,#0
    csel w8,wzr,w8,eq
    str w8,[x19,#152]
    mov w0,#1
    b Lgen_exit
Lgen_error:
#ifdef NANO_NATIVE_MTP
    bl _nano_drop
    bl _nano_tree_forget
#endif
    mov x0,x26
    bl _objc_autoreleasePoolPop
    mov w0,#0
Lgen_exit:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#288
    ret
FUNC_END(nano_generate)
