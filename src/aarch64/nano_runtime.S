#include "../asm_macros.h"

// One runtime per serialized worker. The eight templates are immutable
// during generation. Patch a local copy for each encoder, including slices
// prepared ahead of sampling; never bake a provisional token into the graph.
.globl _nano_runtime
.zerofill __DATA,__bss,_nano_runtime,1360,6
.macro runtime reg
    adrp \reg,_nano_runtime@PAGE
    add \reg,\reg,_nano_runtime@PAGEOFF
.endm

FUNC_START(nano_slice)
    stp x29,x30,[sp,#-224]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    runtime x19
    add x20,sp,#64
    mov w21,#0
    add x8,x19,#144
Lslice_find:
    ldr x9,[x8,x21,lsl #3]
    cmp x9,x0
    b.eq Lslice_found
    add w21,w21,#1
    cmp w21,#7
    b.lo Lslice_find
    b Lslice_fail
Lslice_found:
    cmp w21,#4
    b.ne Lslice_template
    ldr x8,[x19,#72]
    ldr w8,[x8,#4100]
    cbnz w8,Lslice_template
    mov w21,#7                  // prompt tail, not eight speculative rows
Lslice_template:
    add x8,x19,#208
    mov w9,#144
    madd x8,x21,x9,x8
    ldp q0,q1,[x8]
    ldp q2,q3,[x8,#32]
    ldp q4,q5,[x8,#64]
    ldp q6,q7,[x8,#96]
    ldr q16,[x8,#128]
    stp q0,q1,[x20]
    stp q2,q3,[x20,#32]
    stp q4,q5,[x20,#64]
    stp q6,q7,[x20,#96]
    str q16,[x20,#128]
    stp w3,w4,[x20,#48]
    add x8,x0,#0x70,lsl #12
    ldr w8,[x8]
    cmp w2,w8
    b.hi Lslice_fail
    b.eq Lslice_full
    stp xzr,xzr,[x20,#16]
    str xzr,[x20,#72]
Lslice_full:
#ifdef NANO_NATIVE_MTP
    adrp x9,_nano_mtp_host@PAGE
    add x9,x9,_nano_mtp_host@PAGEOFF
    ldr w10,[x9,#140]
    cbnz w10,Lslice_head
    ldr w9,[x9]
    cmp w3,w9
    b.ls Lslice_head
    // Match the exact head descriptor, not the shared read_hc pipeline.
    // Even a split lead must use the absolute graph end.
    sub w9,w8,#2
    mov w10,#224
    ldr x11,[x20]
    madd x9,x9,x10,x11
    str x9,[x20,#80]
    mov w9,#-1
    str w9,[x20,#68]           // substitute linear ring readout
Lslice_head:
#endif
    ldr x8,[x20,#72]
    cbz x8,Lslice_filter
    sub w2,w2,#2
    b Lslice_limits
Lslice_filter:
    ldr x8,[x20,#16]
    cmp x8,#0
    cset w8,ne
    sub w2,w2,w8
Lslice_limits:
    cmp w1,w2
    b.hi Lslice_fail
    ldr x8,[x20]
    mov w9,#224
    uxtw x1,w1
    uxtw x2,w2
    madd x1,x1,x9,x8
    madd x2,x2,x9,x8
    stp x1,x2,[x20]
    cmp w21,#2
    b.ne Lslice_command
    ldp w8,w9,[x19,#120]
    cmp w4,w8
    b.ls Lslice_command
    cmp w4,w9
    b.ls Lslice_expert
    str xzr,[x20,#104]
Lslice_expert:
    ldr w9,[x19,#128]
    cmp w4,w9
    b.ls Lslice_command
    str xzr,[x20,#80]
Lslice_command:
    ldr x0,[x19,#64]
    bl "_objc_msgSend$commandBufferWithUnretainedReferences"
    cbz x0,Lslice_fail
    mov x22,x0
    cmp w21,#0
    ccmp w21,#3,#4,ne
    b.ne Lslice_serial
    ldr w8,[x19,#132]
    cbz w8,Lslice_serial
    mov w2,#1
    bl "_objc_msgSend$computeCommandEncoderWithDispatchType:"
    b Lslice_encode
Lslice_serial:
    bl "_objc_msgSend$computeCommandEncoder"
Lslice_encode:
    cbz x0,Lslice_fail
    mov x23,x0
    mov x1,x20
    sub w8,w21,#1
    cmp w8,#1
    b.ls Lslice_prompt
    cmp w21,#7
    b.eq Lslice_prompt
    bl _nano_range
    b Lslice_end
Lslice_prompt:
    bl _nano_prompt
Lslice_end:
    mov w24,w0
    mov x0,x23
    bl "_objc_msgSend$endEncoding"
#ifdef NANO_NATIVE_MTP
    cbz w24,Lslice_fail
    mov x0,x22
    ldp w1,w2,[x20,#48]
    bl _nano_mtp_prompt
    mov w24,w0
#endif
    cmp w24,#0
    csel x0,x22,xzr,ne
    b Lslice_exit
Lslice_fail:
    mov x0,#0
Lslice_exit:
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#224
    ret
FUNC_END(nano_slice)

FUNC_START(nano_drop)
    runtime x8
#ifdef NANO_NATIVE_MTP
    stp xzr,xzr,[x8]
    ret
#else
    ldp x9,x0,[x8]
    stp xzr,xzr,[x8]
    cbz x0,Ldrop_main
    stp x29,x30,[sp,#-32]!
    mov x29,sp
    str x9,[sp,#16]
    bl _objc_release
    ldr x9,[sp,#16]
    ldp x29,x30,[sp],#32
Ldrop_main:
    cbz x9,Ldrop_done
    mov x0,x9
    b _objc_release
Ldrop_done:
    ret
#endif
FUNC_END(nano_drop)

// Linear learned draft. nano_chain also pre-encodes its verifier.
FUNC_START(nano_draft)
    stp x29,x30,[sp,#-32]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    runtime x19
    mov x20,x1
    mov w3,w0
    ldp x8,x9,[x19,#72]
    ldr w9,[x9,x3,lsl #2]
    stp w9,w3,[x8]
    mov w4,#16
    str w4,[x8,#4096]
    mov x0,x19
    ldr x1,[x19,#16]
    add x8,x1,#0x70,lsl #12
    ldr w2,[x8]
    bl _nano_chain
    cbz w0,Ldraft_fail
    ldp x0,x1,[x19,#88]
    ldp x2,x3,[x19,#104]
    mov x4,x20
    mov w5,#4
    mov w6,#65536
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#32
    b _nano_dfselect
Ldraft_fail:
    ldr x8,[x19,#136]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#32
    br x8
FUNC_END(nano_draft)

// Select the target graph by NanoPlan index. The context projection is a
// separate serial submission only while learned proposals remain eligible.
FUNC_START(nano_target)
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    runtime x19
    mov w20,w1
    mov w21,w4
    str w3,[x19,#120]
    add x8,x19,#144
    ldr x1,[x8,w0,uxtw #3]
    ldr x8,[x19,#72]
    ldr w22,[x8,#4096]
    add x8,x1,#0x70,lsl #12
    ldr w8,[x8]
    sub w2,w8,w2,lsl #1
    mov x0,x19
    mov w3,w20
    mov w4,w22
    bl _nano_chain
    str wzr,[x19,#120]
    cbz w0,Ltarget_fail
#ifdef NANO_NATIVE_MTP
    b Ltarget_done
#endif
    cbz w21,Ltarget_done
    mov x0,x19
    ldr x1,[x19,#192]
    add x8,x1,#0x70,lsl #12
    ldr w2,[x8]
    mov w3,w20
    mov w4,w22
    bl _nano_chain
    cbz w0,Ltarget_fail
Ltarget_done:
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#48
    ret
Ltarget_fail:
    ldr x8,[x19,#136]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#48
    br x8
FUNC_END(nano_target)
