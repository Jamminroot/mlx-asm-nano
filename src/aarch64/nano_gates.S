#include "../asm_macros.h"

// Router: only replace the original mapping after a lossless conversion.
FUNC_START(nano_route_plan)
    stp x29,x30,[sp,#-96]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    mov x19,x0
    mov x20,x1
    mov w21,#1
    ldr w8,[x19,#36]
    cbz w8,Lroute_emit
    mov w0,#786432
    add x8,sp,#48
    ldr x9,[x19,#16]
    blr x9
    ldr x0,[x20]
    bl "_objc_msgSend$contents"
    ldr x8,[x20,#8]
    add x22,x0,x8
    ldr x0,[sp,#48]
    bl "_objc_msgSend$contents"
    mov x1,x0
    mov x0,x22
    bl _nano_router_pack
    cbz w0,Lroute_fallback
    ldr x0,[x20]
    ldr x8,[sp,#48]
    stp x8,xzr,[x20]
    str xzr,[x20,#16]
    mov w21,#2
    b Lroute_release
Lroute_fallback:
    ldr x0,[sp,#48]
Lroute_release:
    bl "_objc_msgSend$release"
Lroute_emit:
    add x8,x19,#40
    ldr x1,[x8,x21,lsl #3]
    ldr x0,[x19]
    mov w2,#16384
    mov w3,#128
    mov x4,x20
    mov w5,#3
    mov w6,#0
    ldr w7,[x19,#32]
    bl _nano_append
    cmp w0,#0
    csel w0,w21,wzr,ne
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#96
    ret
FUNC_END(nano_route_plan)

// x23: final single-row arguments. Build each batched projection in
// x24, preserving the first config unless replaced by the packed planes.
.macro GREF dst,doff,src,soff
    ldr q0,[\src,#\soff]
    ldr x8,[\src,#\soff+16]
    str q0,[\dst,#\doff]
    str x8,[\dst,#\doff+16]
.endm
FUNC_START(nano_gate_plan)
    stp x29,x30,[sp,#-384]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    mov x19,x0
    mov x20,x1
    mov x21,x2
    mov w22,#0
    add x23,sp,#80
    add x24,sp,#272
    add x26,x23,#24
    GREF x23,48,x20,0
    GREF x23,72,x20,24
    GREF x23,120,x20,48
    GREF x23,168,x20,72
    GREF x24,48,x20,0
Lgate_loop:
    adr x8,Lgate_sizes
    ldr w25,[x8,x22,lsl #2]
    mov w0,#3
    mov x8,x24
    ldr x9,[x19,#16]
    blr x9
    ldr x0,[x24]
    bl "_objc_msgSend$contents"
    mov w8,#3072
    stp w8,w25,[x0]
    str w25,[x0,#8]
    cbnz w22,Lgate_weight
    GREF x23,0,x24,0
Lgate_weight:
    adr x0,Lgate_names
    add x0,x0,x22,lsl #4
    mov w1,#30
    mov w2,#3072
    mov w3,w25
    mov w4,#1
    mov x8,x26
    ldr x9,[x19,#24]
    blr x9
    GREF x24,24,x26,0
    add x20,x20,#24
    GREF x24,72,x20,0
    ldr x0,[x19]
    ldr x1,[x19,#64]
    lsl w2,w25,#5
    mov w3,#128
    mov x4,x24
    mov w5,#4
    mov w6,#1
    ldr w7,[x19,#32]
    orr w7,w7,#8
    bl _nano_append
    cbz w0,Lgate_end
    add x26,x26,#48
    cbnz w22,Lgate_advance
    add x26,x26,#24 // skip the shared input after Wgate
Lgate_advance:
    add w22,w22,#1
    cmp w22,#3
    b.lo Lgate_loop
    ldr w8,[x19,#40]
    cmp w8,#2
    b.ne Lgate_single
    mov w0,#0x2400
    movk w0,#27,lsl #16
    mov x8,x21
    ldr x9,[x19,#16]
    blr x9
    GREF x24,0,x23,24
    GREF x24,24,x21,0
    ldr x8,[x21]
    mov w9,#4718592
    stp x8,x9,[x24,#48]
    stp xzr,x8,[x24,#64]
    mov w9,#7077888
    stp x9,xzr,[x24,#80]
    ldr x0,[x19,#72]
    ldr x8,[x19]
    ldr x8,[x8,#64]
    blr x8
    mov x1,x0
    ldr x0,[x19,#8]
    mov w2,#1179648
    mov w3,#128
    mov x4,x24
    mov w5,#4
    mov w6,#0
    bl _nano_push
    cbz x0,Lgate_fail
Lgate_single:
    ldr x8,[x21]
    ldr x0,[x19,#88]
    cbz x8,Lgate_resolve
    GREF x23,0,x21,0
    ldr x0,[x19,#80]
Lgate_resolve:
    ldr x20,[x19]
    ldr x8,[x20,#64]
    blr x8
    mov x1,x0
    ldr x0,[x20,#32]
    mov w2,#52224
    mov w3,#128
    mov x4,x23
    mov w5,#8
    mov w6,#0
    bl _nano_push
    cmp x0,#0
    cset w0,ne
    b Lgate_end
Lgate_fail:
    mov w0,#0
Lgate_end:
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#384
    ret
FUNC_END(nano_gate_plan)
Lgate_sizes: .long 1536,24,72
Lgate_names:
    .asciz "attn_gate"
    .space 6
    .asciz "ssm_alpha"
    .space 6
    .asciz "ssm_beta"
.p2align 2
