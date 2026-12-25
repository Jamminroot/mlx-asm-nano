#include "../asm_macros.h"

// Serial prefill. The exact dense path uses a private Step with a ROWS
// grid (one group per 8 rows). Never mutate the reusable tensor graph.
FUNC_START(nano_prompt)
    stp x29,x30,[sp,#-320]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    mov x19,x0
    mov x20,x1
    ldp x21,x22,[x20]
    ldp w23,w24,[x20,#48]
    mov w25,#0
    add x26,sp,#80
Lprompt_loop:
    cmp x21,x22
    b.hs Lprompt_head
    ldr w8,[x21,#12]
    cbz w8,Lprompt_next
    ldr x10,[x20,#80]
    cbz x10,Lprompt_pipeline
    ldp x11,x12,[x20,#88]
    ldr w12,[x12,x25,lsl #2]
    cbz w12,Lprompt_pipeline
    ldr w11,[x11,x25,lsl #2]
    ldr w9,[x20,#136]
    cmp w12,#1
    ccmp w9,#0,#4,eq
    cinc w11,w11,ne
    mov w9,#224
    madd x10,x11,x9,x10
    madd x11,x12,x9,x10
    bl Lprompt_subrange
    cbz w0,Lprompt_return
    b Lprompt_next
Lprompt_pipeline:
    ldr x9,[x21]
#ifdef NANO_NATIVE_MTP
    ldr x10,[x20,#40]
    cmp x9,x10
    b.eq Lprompt_next
#endif
    ldr x10,[x20,#104]
    cmp x9,x10
    b.eq Lprompt_dense
    ldr x10,[x20,#120]
    cmp x9,x10
    b.eq Lprompt_attention
    ldr x10,[x20,#32]
    cmp x9,x10
    cset w8,eq
    cmp w23,#2048
    b.hi Lprompt_long
    cbnz w8,Lprompt_next
    ldrb w9,[x21,#28]
    cbz w9,Lprompt_long
    ldr w9,[x20,#60]
    cbnz w9,Lprompt_next
Lprompt_long:
    add w3,w23,#3
    lsr w3,w3,#2
    mul w3,w3,w8
    mov x1,x21
    mov w2,w24
    mov x5,#0
    bl Lprompt_send
    b Lprompt_next
Lprompt_attention:
    mov x0,x19
    add x1,x21,#32
    mov w2,w24
    mov w3,#4
    ldr x4,[x20,#128]
    bl _nano_prompt_mqa
    b Lprompt_next
Lprompt_dense:
    mov x0,x26
    mov x1,x21
    mov w2,#224
    bl _nano_copy
    ldr x8,[x20,#112]
    str x8,[x26]
    ldr w3,[x26,#12]
    lsr w3,w3,#4
    mov w8,#128
    str w8,[x26,#16]
    mov w8,#1
    str w8,[x26,#24]
    add w2,w24,#7
    lsr w2,w2,#3
    mov x1,x26
    mov x5,#0
    bl Lprompt_send
Lprompt_next:
    add x21,x21,#224
    add w25,w25,#1
    b Lprompt_loop
Lprompt_head:
    ldr x21,[x20,#72]
    cbz x21,Lprompt_ok
    mov x1,x21
    mov w2,w24
    mov w3,#0
    ldr x8,[x21,#48]
    sub w5,w24,#1
    mul x5,x5,x8
    bl Lprompt_send
    ldp x10,x11,[x20,#16]
    cbnz x10,Lprompt_filter
    add x10,x21,#224
    add x11,x10,#224
Lprompt_filter:
    bl Lprompt_subrange
    b Lprompt_return
Lprompt_ok:
    mov w0,#1
Lprompt_return:
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#320
    ret
Lprompt_subrange:
    stp x10,x11,[x26]
    stp xzr,xzr,[x26,#16]
    ldp q0,q1,[x20,#32]
    stp q0,q1,[x26,#32]
    str xzr,[x26,#64]
    mov x0,x19
    mov x1,x26
    b _nano_range
Lprompt_send:
    mov x0,x19
    mov w4,#0
    mov x6,#0
    mov w7,#1
    b _nano_dispatch
FUNC_END(nano_prompt)
