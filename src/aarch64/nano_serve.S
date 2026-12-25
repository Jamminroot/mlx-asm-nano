#include "../asm_macros.h"

// NAS1 service loop. x19 NanoWorker (begins with NanoGeneration), x20
// runtime, x21 header, w22 consumed prefix, w23 draft validity, w24 prompt,
// w25 budget, x26 sampling, w27 screen eligibility, x28 cancellation word.
FUNC_START(nano_serve)
    stp x29,x30,[sp,#-96]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    adrp x20,_nano_runtime@PAGE
    add x20,x20,_nano_runtime@PAGEOFF
    mov w22,#0
    mov w23,#0
    ldr x28,[x19,#192]
    mov w0,#-16
    mov w1,#1
Lserve_reply:
    bl _nano_control
    cmp w0,#0
    b.le Lserve_fail
    bl _nano_receive
    cbz x0,Lserve_exit
    mov x21,x0
    str wzr,[x28]
    ldr x0,[x19,#32]
    ldr x1,[x19,#224]
    add x2,x21,#44
    ldr w3,[x21,#4]
    ldr x4,[x19,#168]
    mov w5,#65536
    bl _nano_parts
    cbz w0,Lserve_prompt
    mov w24,w0
    mov w8,#65536
    sub w8,w8,w24
    ldr w25,[x21,#8]
    cmp w25,w8
    csel w25,w25,w8,lo
    cbz w25,Lserve_budget
    add x26,x21,#20
    ldp s0,s1,[x26]
    ldp s2,s3,[x26,#8]
    fmov s4,#1.0
    fmov s5,#10.0
    fmul s6,s5,s5
    // Ordered lower and upper comparisons also reject NaN/infinity.
    fcmp s0,#0.0
    b.lt Lserve_invalid
    fcmp s0,s5
    b.gt Lserve_invalid
    fcmp s1,#0.0
    b.lt Lserve_invalid
    fcmp s1,s4
    b.gt Lserve_invalid
    fcmp s2,#0.0
    b.lt Lserve_invalid
    fcmp s2,s4
    b.gt Lserve_invalid
    fcmp s3,#0.0
    b.lt Lserve_invalid
    fcmp s3,s6
    b.gt Lserve_invalid
    ldp w8,w9,[x26,#16]
    cmp w8,#64,lsl #12
    b.hi Lserve_invalid
    cmp w9,#16,lsl #12
    b.hi Lserve_invalid
    str x26,[x19,#176]
    ldr x8,[x21,#12]
    str x8,[x19,#216]
    str wzr,[x19,#140]
    str wzr,[x19,#204]
    str wzr,[x19,#116]
    fcmp s0,#0.0
    b.eq Lserve_heads
    ldr w8,[x19,#312]
    str w8,[x19,#116]
    fmov s0,s1
    bl _nano_logf
    str s0,[x19,#204]
Lserve_heads:
    mov w27,#0
    movi v6.16b,#0
    movi v7.16b,#0
    str xzr,[x19,#24]
    ldr x8,[x19,#248]
    cbz x8,Lserve_bind
    ldp s0,s1,[x26]
    ldp s2,s3,[x26,#8]
    fmov s4,#1.0
    fcmp s3,#0.0
    b.eq Lserve_cut
    fcmp s3,s4
    b.ne Lserve_bind
Lserve_cut:
    fcmp s0,#0.0
    b.eq Lserve_screen
    fcmp s1,#0.0
    b.eq Lserve_bind
Lserve_screen:
    ldr s5,[x19,#204]
    stp s0,s5,[x8]
    mov w27,#1
    ldr q6,[x19,#256]
    ldr q7,[x19,#288]
    ldr x8,[x19,#240]
    cbz x8,Lserve_bind
    ldr w9,[x26,#16]
    cbnz w9,Lserve_bind
    fcmp s2,s4
    b.ne Lserve_bind
    str x8,[x19,#24]
    ldr q6,[x19,#272]
Lserve_bind:
    // plans[0,7] share a final-row head. plans[3] verifies four rows.
    str q6,[x20,#224]
    str q6,[x20,#1232]
    str q7,[x20,#656]
    cbz w22,Lserve_policy
    cmp w22,w24
    b.hs Lserve_cold
    ldr x0,[x19,#168]
    ldr x1,[x19,#232]
    mov w2,w22
    bl _nano_prefix
    cmp w0,w22
    b.eq Lserve_policy
Lserve_cold:
    mov w22,#0
Lserve_policy:
    stp w22,w24,[x19,#80]
    add w8,w24,w25
    sub w8,w8,#1
    str w8,[x19,#88]
    ldr w8,[x19,#308]
    and w1,w27,w8
    ldr w8,[x19,#304]
    bfi w1,w8,#1,#1
    cmp w22,#0
    cset w9,eq
    orr w9,w9,w23
    bfi w1,w9,#2,#1
    ldr w9,[x19,#104]
#ifdef NANO_NATIVE_MTP
    mov w9,#1                  // eligibility cutoff, not adaptive decoding
#endif
    bfi w1,w9,#3,#1
    mov x0,x26
    mov w2,w25
    mov w3,w24
#ifdef NANO_NATIVE_MTP
    // Only the length gate changes. nano_policy still checks the sampler,
    // budget and prefix. Never draft from a target-only cached prefix.
    adrp x10,_nano_mtp_host@PAGE
    add x10,x10,_nano_mtp_host@PAGEOFF
    ldr w11,[x10,#144]
    cmp w25,#512
    csel w11,w11,wzr,hs
    cmp w11,#0
    csel w3,wzr,w24,ne
#endif
    bl _nano_policy
#ifdef NANO_NATIVE_MTP
    tst w0,#1
    csel w0,w0,wzr,ne          // no linear DFlash graph
#endif
    ldr w8,[x19,#304]
    and w9,w0,#2
    orr w8,w8,w9
    bfi w8,w0,#2,#1
    str w8,[x19,#92]
    ldr x8,[x19,#168]
    str x8,[x20,#80]
#ifdef NANO_NATIVE_MTP
    adrp x9,_nano_mtp_host@PAGE
    add x9,x9,_nano_mtp_host@PAGEOFF
    ldr x10,[x9,#48]
    str x8,[x10]
    str w24,[x9]
    // Short prompts always retain draft state, including for a future
    // extension. Long prompts collect it only when actually drafting.
    cmp w24,#8192
    cset w11,hs
    bic w11,w11,w0,lsr #1
    str w11,[x9,#140]
    // Policy was computed for the cold request (or direct continuation).
    // Restore only after its actual draft-state requirement is known.
    mov x0,x19
    mov w1,w22
    mov w2,w24
    bl _nano_checkpoint_begin
    mov w22,w0
    str w22,[x19,#80]
    adrp x9,_nano_mtp_host@PAGE
    add x9,x9,_nano_mtp_host@PAGEOFF
    str wzr,[x9,#8]
    ldr x10,[x9,#32]
    str wzr,[x10]
    cbnz w22,Lserve_mtp_ready
    str wzr,[x9,#4]
    ldr x10,[x9,#16]
    str wzr,[x10]
Lserve_mtp_ready:
#endif
    orr w0,w24,#0x80000000
    mov w1,w22
    bl _nano_control
    cmp w0,#0
    b.le Lserve_fail
#ifdef NANO_NATIVE_MTP
    mov w0,w24
    bl _yieldSelect
#endif
    mov x0,x19
    bl _nano_generate
    cbz w0,Lserve_fail
#ifdef NANO_NATIVE_MTP
    bl _yieldReport
#endif
#ifndef NANO_NATIVE_MTP
    bl _nano_drop
#endif
    ldr w22,[x19,#80]
    ldr w8,[x19,#140]
    cmp w8,#0
    csel w22,w22,wzr,eq
    ldr w8,[x19,#92]
    ubfx w23,w8,#1,#1
#ifdef NANO_NATIVE_MTP
    ldr w8,[x28]
    cmp w8,#0
    csel w22,w22,wzr,eq
    adrp x9,_nano_mtp_host@PAGE
    add x9,x9,_nano_mtp_host@PAGEOFF
    ldr w23,[x9,#140]
    eor w23,w23,#1
    cbz w23,Lserve_swap
    ldr w10,[x9,#4]
    cmp w22,w10
    csel w22,w22,wzr,eq
    ldr x9,[x9,#16]
    ldr w9,[x9]
    sub w10,w10,w9
    cmp w10,#1024
    csel w22,w22,wzr,ls
Lserve_swap:
#endif
    ldr x8,[x19,#168]
    ldr x9,[x19,#232]
    str x8,[x19,#232]
    str x9,[x19,#168]
    ldr w8,[x19,#152]
    ldr w9,[x19,#200]
    ldr w10,[x28]
    cmp w8,w9
    ccmp w10,#0,#0,ne
    cset w1,eq
    mov w0,#-14
    b Lserve_reply
Lserve_prompt:
    mov w1,#1
    b Lserve_error
Lserve_budget:
    mov w1,#2
    b Lserve_error
Lserve_invalid:
    mov w1,#3
Lserve_error:
    mov w0,#-15
    b Lserve_reply
Lserve_fail:
    mov w0,#1
Lserve_exit:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#96
    ret
FUNC_END(nano_serve)
