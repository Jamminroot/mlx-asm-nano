#include "../asm_macros.h"

// Expand a BF16 projection once. Only decode/verify may replace its last
// step. The batch, short and copy graphs keep their original projection.
// x19 plan, x20 builder, x21 refs, w22 k, w23 n, w24 pack flags,
// w25 weight count, w26 kernel pair, w27 decode threads, x28 scratch.
FUNC_START(nano_matrix)
    sub sp,sp,#432
    stp x29,x30,[sp]
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    ldr x20,[x19]
    add x21,sp,#128
    add x28,sp,#304
    mov w22,w2
    mov w23,w3
    ldr w24,[x19,#28]
    ldp q0,q1,[x1]
    ldp q2,q3,[x1,#32]
    ldp q4,q5,[x1,#64]
    stp q0,q1,[x21]
    stp q2,q3,[x21,#32]
    stp q4,q5,[x21,#64]
    mov x0,x20
    ldr x1,[x19,#32]
    lsl w27,w23,#5
    mov w2,w27
    mov w3,#128
    mov x4,x21
    mov w5,#4
    mov w6,#1
    ldr w7,[x19,#24]
    bl _nano_append
    cbz w0,Lmatrix_exit
    tbz w24,#0,Lmatrix_ok
    cmp w23,#768
    b.lo Lmatrix_ok
    umull x25,w22,w23
    lsr x8,x25,#32
    cbnz x8,Lmatrix_bad
    tbz w24,#1,Lmatrix_pack
    ldr x0,[x21,#24]
    bl "_objc_msgSend$contents"
    ldr x8,[x21,#32]
    add x0,x0,x8
    lsr w1,w25,#7
    bl _nano_pack_misses
    cmp w0,#256
    b.lo Lmatrix_pack
    tbz w24,#2,Lmatrix_ok
    tst w22,#15
    b.ne Lmatrix_ok
    tst w23,#7
    b.ne Lmatrix_ok
    tst w25,#511
    b.ne Lmatrix_ok
    mov w26,#10
    b Lmatrix_half
Lmatrix_pack:
    mov w26,#2
    tbz w24,#3,Lmatrix_row
    tst w22,#255
    mov w8,#4
    csel w26,w8,w26,eq
Lmatrix_row:
    tbz w24,#4,Lmatrix_alloc
    tst w23,#7
    b.ne Lmatrix_alloc
    mov w26,#6
Lmatrix_half:
    lsr w27,w27,#1
Lmatrix_alloc:
    mov w2,w25
    add x8,x21,#96
    bl Lmatrix_buffer
    lsr w2,w25,#1
    add x8,x21,#120
    bl Lmatrix_buffer
    lsr w2,w25,#7
    cmp w26,#10
    csel w2,w22,w2,eq
    add x8,x21,#144
    bl Lmatrix_buffer
    ldp q0,q1,[x21]
    ldr q2,[x21,#32]
    ldp q3,q4,[x21,#96]
    ldr q5,[x21,#128]
    ldr q6,[x21,#144]
    ldr x8,[x21,#160]
    stp q0,q1,[x28]
    str q2,[x28,#32]
    cmp w26,#10
    b.eq Lmatrix_columns
    // [weight, low, high, base]
    stp q3,q4,[x28,#48]
    str q5,[x28,#80]
    str q6,[x28,#96]
    str x8,[x28,#112]
    add x4,x28,#24
    mov w5,#4
    mov w1,#1
    b Lmatrix_enqueue
Lmatrix_columns:
    str q6,[x28,#48]
    str x8,[x28,#64]
    ldr x0,[x19,#8]
    mov w1,#8
    lsl w2,w22,#4
    mov w3,#256
    mov x4,x28
    mov w5,#3
    bl Lmatrix_push
    // [config, weight, low, high, column]
    add x0,x28,#48
    add x1,x21,#96
    mov w2,#72
    bl _nano_copy
    mov x4,x28
    mov w5,#5
    mov w1,#9
Lmatrix_enqueue:
    ldr x0,[x19,#8]
    lsr w2,w25,#2
    mov w3,#128
    bl Lmatrix_push
    ldr x0,[x20,#32]
    mov w1,w26
    bl Lmatrix_replace
    ldr w8,[x19,#24]
    tbz w8,#2,Lmatrix_ok
    ldr x0,[x20,#16]
    add w1,w26,#1
    bl Lmatrix_replace
Lmatrix_ok:
    mov w0,#1
    b Lmatrix_exit
Lmatrix_bad:
    mov w0,#0
Lmatrix_exit:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp]
    add sp,sp,#432
    ret
Lmatrix_buffer:
    stp x8,x30,[sp,#96]
    ldr x0,[x19,#16]
    mov w3,#0
    bl "_objc_msgSend$newBufferWithLength:options:"
    cbz x0,Lmatrix_bad
    ldp x8,x30,[sp,#96]
    stp x0,xzr,[x8]
    str xzr,[x8,#16]
    ret
Lmatrix_replace:
    add x8,x0,#0x70,lsl #12
    ldr w9,[x8]
    cbz w9,Lmatrix_bad
    sub w9,w9,#1
    str w9,[x8]
    mov w2,w27
    mov w3,#128
    mov x4,x21
    mov w5,#7
Lmatrix_push:
    // Save all dispatch operands across the pipeline resolver.
    stp x0,x30,[sp,#96]
    stp w2,w3,[sp,#112]
    sub x8,x4,x28
    stp w8,w5,[sp,#120]
    add x8,x19,#32
    ldr x0,[x8,x1,lsl #3]
    ldr x8,[x20,#64]
    blr x8
    mov x1,x0
    ldr x0,[sp,#96]
    ldp w2,w3,[sp,#112]
    ldp w8,w5,[sp,#120]
    add x4,x28,w8,sxtw
    mov w6,#0
    bl _nano_push
    cbz x0,Lmatrix_bad
    ldr x30,[sp,#104]
    ret
FUNC_END(nano_matrix)
