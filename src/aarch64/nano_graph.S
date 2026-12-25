#include "../asm_macros.h"

// Ref result is indirect in x8 (Darwin arm64). mode 0: plain words,
// 1: 512 rows with a byte stride, 2: recurrent state with eight slots.
FUNC_START(nano_buffer)
    stp x29,x30,[sp,#-64]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    mov x19,x8
    mov x20,#0
    mov x21,x3
    mov x22,x4
    mov w9,#2
    cbz w2,Lbuf_plain
    cmp w2,#1
    b.ne Lbuf_state
    lsl x20,x1,#2
    mov w9,#11
    b Lbuf_plain
Lbuf_state:
    ldr w10,[x22]
    cmp w10,#80
    b.hs Lbuf_bad
    mov w9,#5
    b Lbuf_alloc
Lbuf_plain:
    mov x22,#0
Lbuf_alloc:
    lsl x2,x1,x9
    lsr x10,x2,x9
    cmp x10,x1
    b.ne Lbuf_bad
    mov x3,#0
    bl "_objc_msgSend$newBufferWithLength:options:"
    cbz x0,Lbuf_bad
    cbz x22,Lbuf_out
    ldr w9,[x22]
    str x0,[x21,x9,lsl #3]
    add w9,w9,#1
    str w9,[x22]
    b Lbuf_out
Lbuf_bad:
    mov x0,#0
    mov x20,#0
Lbuf_out:
    stp x0,xzr,[x19]
    str x20,[x19,#16]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#64
    ret
FUNC_END(nano_buffer)

// Single-device cache. Bounded linear probing, no false hits on collisions.
FUNC_START(nano_kernel)
    eor x9,x1,x1,lsr #12
    ubfx w9,w9,#3,#9
    mov w10,#512
Lkernel_loop:
    add x11,x0,x9,lsl #4
    ldr x12,[x11]
    cbz x12,Lkernel_miss
    cmp x12,x1
    b.eq Lkernel_hit
    add w9,w9,#1
    and w9,w9,#511
    subs w10,w10,#1
    b.ne Lkernel_loop
    mov x0,x1
    br x2
Lkernel_hit:
    ldr x0,[x11,#8]
    ret
Lkernel_miss:
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x11,x2,[sp,#16]
    mov x0,x1
    bl _objc_retain
    str x0,[sp,#32]
    ldr x2,[sp,#24]
    blr x2
    ldr x11,[sp,#16]
    ldr x12,[sp,#32]
    stp x12,x0,[x11]
    ldp x29,x30,[sp],#48
    ret
FUNC_END(nano_kernel)

// Append one validated Step; avoid reading padding after the final Ref.
FUNC_START(nano_push)
    add x8,x0,#0x70,lsl #12
    ldr w9,[x8]
    cmp w9,#2048
    b.hs Lpush_bad
    cmp w5,#8
    b.hi Lpush_bad
    cbz w3,Lpush_bad
    udiv w10,w2,w3
    msub w10,w10,w3,w2
    cbnz w10,Lpush_bad
    mov w10,#224
    madd x0,x9,x10,x0
    add w9,w9,#1
    str w9,[x8]
    str x1,[x0]
    stp w2,w3,[x0,#12]
    stp w5,w6,[x0,#20]
    strh wzr,[x0,#28]
    add x8,x0,#32
    cbz w5,Lpush_done
Lpush_ref:
    ldp x9,x10,[x4]
    ldr x11,[x4,#16]
    add x4,x4,#24
    stp x9,x10,[x8]
    str x11,[x8,#16]
    add x8,x8,#24
    subs w5,w5,#1
    b.ne Lpush_ref
Lpush_done:
    ret
Lpush_bad:
    mov x0,#0
    ret
FUNC_END(nano_push)

// Expand a logical operation in graph order: batch, short, verify, copy,
// single. Flags: byteUp[1:0], draft, blocks only, prompt only.
// x19 builder, x20 name, w21 threads, w22 group, x23 bindings,
// w24 count, w25 operation, w26 flags, w27 graph, w28 width.
FUNC_START(nano_append)
    stp x29,x30,[sp,#-256]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    mov x20,x1
    mov w21,w2
    mov w22,w3
    mov x23,x4
    mov w24,w5
    mov w25,w6
    mov w26,w7
    mov w27,#0
Lfan_next:
    mov x0,x20
    mov w2,w21
    mov w3,w22
    mov x4,x23
    mov w5,w24
    mov w6,#0
    cmp w27,#4
    b.eq Lfan_single
    mov w28,#512
    cbz w27,Lfan_kind
    mov w28,#8
    cmp w27,#2
    b.ne Lfan_kind
    tbnz w26,#4,Lfan_ok
    tbz w26,#2,Lfan_skip
    mov w28,#4
Lfan_kind:
    cmp w25,#1
    b.eq Lfan_matrix
    cmp w25,#2
    b.eq Lfan_expert
    cmp w25,#3
    b.eq Lfan_expert
    cmp w25,#4
    b.eq Lfan_conv
    cmp w25,#5
    b.eq Lfan_gdp
    mov w6,#1
    b Lfan_send
Lfan_conv:
    ldr x0,[x19,#144]
    b Lfan_send
Lfan_gdp:
    ldr x0,[x19,#152]
    b Lfan_send
Lfan_matrix:
    cbnz w27,Lfan_small
    mov w6,#2
    ldp x8,x9,[x19,#72]
    lsr w10,w21,#5
    tst w10,#31
    csel x0,x8,x9,eq
    csel w2,w10,w21,eq
    mov w10,#32
    csel w3,w10,w22,eq
    b Lfan_send
Lfan_small:
    ldp x8,x9,[x19,#88]
    cmp w27,#2
    csel x0,x8,x9,eq
    b Lfan_send
Lfan_expert:
    cmp w24,#4
    b.lo Lfan_bad
    add x4,sp,#128
    ldp q0,q1,[x23]
    ldp q2,q3,[x23,#32]
    stp q0,q1,[x4]
    stp q2,q3,[x4,#32]
    ldr x8,[x23,#64]
    str x8,[x4,#64]
    cbnz w27,Lfan_group
    ldr x8,[x19,#40]
    ldp x9,x10,[x8]
    ldr x11,[x8,#16]
    stp x9,x10,[x4,#72]
    str x11,[x4,#88]
    ldp x8,x9,[x19,#104]
    mov w10,#4096
    mov w11,#768
    cmp w25,#2
    csel x0,x8,x9,eq
    csel w2,w10,w11,eq
    mov w3,#32
    mov w5,#4
    mov w6,#3
    b Lfan_send
Lfan_group:
    ldr q0,[x23,#80]
    ldr q1,[x23,#64]
    stp q1,q0,[x4,#64]
    ldr x8,[x19,#48]
    ldp x9,x10,[x8]
    ldr x11,[x8,#16]
    stp x9,x10,[x4,#96]
    str x11,[x4,#112]
    ldp x8,x9,[x19,#120]
    tst w26,#2
    csel x0,x8,x9,ne
    ldr x9,[x19,#136]
    cmp w25,#2
    csel x0,x0,x9,eq
    mul w2,w21,w28
    mov w5,#5
    mov w8,#7
    cmp w27,#3
    csel w6,w8,wzr,eq
Lfan_send:
    bl Lfan_push
    cbz x0,Lfan_bad
    cmp w25,#6
    b.ne Lfan_advance
    // select10 has an additional per-width routing step.
    cmp w24,#3
    b.lo Lfan_bad
    add x4,sp,#128
    ldp x8,x9,[x23,#48]
    ldr x10,[x23,#64]
    stp x8,x9,[x4]
    str x10,[x4,#16]
    ldp x8,x9,[x19,#40]
    cmp w27,#0
    csel x8,x8,x9,eq
    ldp x9,x10,[x8]
    ldr x11,[x8,#16]
    stp x9,x10,[x4,#24]
    str x11,[x4,#40]
    mov w6,#0
    cbnz w27,Lfan_routes
    ldr x8,[x19,#56]
    ldp x9,x10,[x8]
    ldr x11,[x8,#16]
    stp x9,x10,[x4,#48]
    str x11,[x4,#64]
    ldr x0,[x19,#160]
    mov w2,#512
    mov w5,#3
    b Lfan_route_send
Lfan_routes:
    ldr x0,[x19,#168]
    mov w8,#10
    mul w2,w8,w28
    mov w5,#2
    mov w8,#6
    cmp w27,#3
    csel w6,w8,wzr,eq
Lfan_route_send:
    mov w3,w2
    bl Lfan_push
    cbz x0,Lfan_bad
Lfan_advance:
    add w27,w27,#1
    b Lfan_next
Lfan_skip:
    mov w27,#4
    b Lfan_next
Lfan_single:
    tbnz w26,#3,Lfan_ok
    tbz w26,#0,Lfan_final
    cmp w25,#2
    b.ne Lfan_final
    ldr x0,[x19,#176]
Lfan_final:
    bl Lfan_push
    cbz x0,Lfan_bad
Lfan_ok:
    mov w0,#1
    b Lfan_out
Lfan_bad:
    mov w0,#0
Lfan_out:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#256
    ret
Lfan_push:
    stp w2,w3,[sp,#96]
    str x4,[sp,#104]
    stp w5,w6,[sp,#112]
    str x30,[sp,#120]
    ldr x8,[x19,#64]
    blr x8
    mov x1,x0
    ldr x0,[x19,x27,lsl #3]
    ldp w2,w3,[sp,#96]
    ldr x4,[sp,#104]
    ldp w5,w6,[sp,#112]
    ldr x30,[sp,#120]
    b _nano_push
FUNC_END(nano_append)
