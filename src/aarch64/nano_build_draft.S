#include "../asm_macros.h"

// Pinned TensorFold 58774b4 safetensors. Verify every metadata byte before
// indexing the layout. Metal copies all weights; drop the mapping on return.
// x19 builder, x20 map, x21 device, x22 op, x23 layer, x24 Ref slots,
// x25 dst, x26 operand, x27 args, x28 layout. No per-layer string lookups.
FUNC_START(nano_build_draft)
    sub sp,sp,#2656
    stp x29,x30,[sp]
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    cbz x19,Ldf_bad
    // Path, device, both graphs and seven mandatory pipelines are contiguous.
    mov x8,x19
    mov w9,#11
Ldf_kernel:
    ldr x10,[x8],#8
    cbz x10,Ldf_bad
    subs w9,w9,#1
    b.ne Ldf_kernel
    add x8,x19,#168
    mov w9,#5
Ldf_output_ptr:
    ldr x10,[x8],#8
    cbz x10,Ldf_bad
    subs w9,w9,#1
    b.ne Ldf_output_ptr
    ldp x0,x21,[x19]
    mov w1,#0
    bl _open
    tbnz w0,#31,Ldf_bad
    mov w25,w0
    mov x1,#0
    mov w2,#2
    bl _lseek
    mov w26,#0xccb0
    movk w26,#0x6de0,lsl #16
    cmp x0,x26
    b.ne Ldf_short
    mov x1,x26
    mov x0,#0
    mov w2,#1
    mov w3,#2
    mov w4,w25
    mov x5,#0
    bl _mmap
    mov x20,x0
    mov w0,w25
    bl _close
    cmn x20,#1
    b.eq Ldf_bad
    adr x8,Ldf_header
    mov x9,x20
    mov w10,#555
    movi v2.16b,#0
Ldf_verify:
    ldr q0,[x8],#16
    ldr q1,[x9],#16
    eor v0.16b,v0.16b,v1.16b
    orr v2.16b,v2.16b,v0.16b
    subs w10,w10,#1
    b.ne Ldf_verify
    umaxv b2,v2.16b
    fmov w8,s2
    cbnz w8,Ldf_invalid
    // Record both graph watermarks and each owned Metal allocation until
    // all 116 steps have been built. No external Ref is published early.
    ldp x8,x9,[x19,#16]
    add x8,x8,#0x70,lsl #12
    add x9,x9,#0x70,lsl #12
    ldr w8,[x8]
    ldr w9,[x9]
    str w8,[sp,#1120]
    str w9,[sp,#1124]
    str xzr,[sp,#1128]
    adr x28,Ldf_offsets
    add x24,sp,#96
    add x27,sp,#928
    add x8,x19,#96
    ldp q0,q1,[x8]
    ldp q2,q3,[x8,#32]
    ldr x9,[x8,#64]
    stp q0,q1,[x24]
    stp q2,q3,[x24,#32]
    str x9,[x24,#64]
    mov w23,#0
    adr x22,Ldf_recipe
Ldf_read:
    ldp w8,w9,[x22],#8
    mov w10,#24
    madd x25,x9,x10,x24
    cbz w8,Ldf_done
    cmp w8,#7
    b.eq Ldf_dispatch
    cmp w8,#6
    b.eq Ldf_loop
    ldr w26,[x22],#4
    cmp w8,#1
    b.eq Ldf_buffer
    cmp w8,#3
    b.ls Ldf_weight
    // Configuration: (fixed value, fixed value or layer index).
    ldr w9,[x22],#4
    cmp w8,#5
    csel w9,w23,w9,eq
    orr x26,x26,x9,lsl #32
    mov x2,#8
    bl Ldf_alloc
    bl "_objc_msgSend$contents"
    cbz x0,Ldf_reject
    str x26,[x0]
    b Ldf_read
Ldf_buffer:
    lsl x2,x26,#2
    bl Ldf_alloc
    b Ldf_read
Ldf_alloc:
    str x30,[sp,#1112]
    mov x0,x21
    mov x3,#0
    bl "_objc_msgSend$newBufferWithLength:options:"
    cbz x0,Ldf_reject
    bl Ldf_record
    stp x0,xzr,[x25]
    str xzr,[x25,#16]
    ldr x30,[sp,#1112]
    ret
Ldf_record:
    add x8,sp,#1136
    ldr x9,[sp,#1128]
    cmp x9,#190
    b.hs Ldf_overflow
    str x0,[x8,x9,lsl #3]
    add x9,x9,#1
    str x9,[sp,#1128]
    ret
Ldf_overflow:
    bl _objc_release
    b Ldf_reject
Ldf_weight:
    b.eq Ldf_layer_weight
    b Ldf_copy
Ldf_layer_weight:
    mov w9,#15
    madd w26,w23,w9,w26
    add w26,w26,#5
Ldf_copy:
    add x8,x28,x26,lsl #3
    ldp w2,w3,[x8]
    add x2,x20,x2
    mov x0,x21
    mov w4,#0
    bl "_objc_msgSend$newBufferWithBytes:length:options:"
    cbz x0,Ldf_reject
    bl Ldf_record
    stp x0,xzr,[x25]
    str xzr,[x25,#16]
    b Ldf_read
Ldf_loop:
    add w23,w23,#1
    cmp w23,#5
    b.hs Ldf_read
    adr x22,Ldf_body
    b Ldf_read
Ldf_dispatch:
    add x8,x19,#16
    ldr x0,[x8,x9,lsl #3]
    ldp w8,w2,[x22],#8
    ldp w3,w6,[x22],#8
    ldr w5,[x22],#4
    add x9,x19,#32
    ldr x1,[x9,x8,lsl #3]
    mov w9,w5
    mov x4,x27
Ldf_bind:
    ldr w8,[x22],#4
    madd x8,x8,x10,x24
    ldp x11,x12,[x8]
    ldr x13,[x8,#16]
    stp x11,x12,[x4]
    str x13,[x4,#16]
    add x4,x4,#24
    subs w9,w9,#1
    b.ne Ldf_bind
    mov x4,x27
    bl _nano_push
    cbz x0,Ldf_reject
    str wzr,[x0,#8]
    b Ldf_read
Ldf_done:
    // Slots 3..7 are exported in order: taps, proposals, selector, books.
    add x8,x24,#72
    add x9,x19,#168
    mov w10,#5
Ldf_export:
    ldr x11,[x9],#8
    ldp x12,x13,[x8]
    ldr x14,[x8,#16]
    stp x12,x13,[x11]
    str x14,[x11,#16]
    add x8,x8,#24
    subs w10,w10,#1
    b.ne Ldf_export
    mov w25,#1
    b Ldf_unmap
Ldf_reject:
    ldp x8,x9,[x19,#16]
    add x8,x8,#0x70,lsl #12
    add x9,x9,#0x70,lsl #12
    ldr w10,[sp,#1120]
    ldr w11,[sp,#1124]
    str w10,[x8]
    str w11,[x9]
    add x22,sp,#1136
    ldr x23,[sp,#1128]
    cbz x23,Ldf_invalid
Ldf_release:
    sub x23,x23,#1
    ldr x0,[x22,x23,lsl #3]
    bl _objc_release
    cbnz x23,Ldf_release
Ldf_invalid:
    mov w25,#0
Ldf_unmap:
    mov x0,x20
    mov w1,#0xccb0
    movk w1,#0x6de0,lsl #16
    bl _munmap
    mov w0,w25
    b Ldf_exit
Ldf_short:
    mov w0,w25
    bl _close
Ldf_bad:
    mov w0,#0
Ldf_exit:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp]
    add sp,sp,#2656
    ret
FUNC_END(nano_build_draft)

// Values are buffer slots, never addresses. Kernel IDs match NanoDraft.
// 0 emb, 1 output, 2 params, 3..7 exports; 8 ctx, 9 x, 10 norm,
// 11 dyn, 12 h, 13 k, 14 v, 15 q, 16 tmp, 17 gate, 18 up.
// 19 kw, 20 vw, 21 kn, 22 cache, 23 kv config, 24 norm weight,
// 25 conv base, 26 projection, 27 temporary weight, 28 temporary config.
#define BUF(d,n) .long 1,d,n
#define WT(d,i) .long 2,d,i
#define LW(d,i) .long 3,d,i
#define MM(g,w,x,y,k,n) .long 4,28,k,n,7,g,0,n,32,4,4,28,w,x,y
#define NORM(g,x,w,y) .long 7,g,1,256,256,1,3,x,w,y
#define CONV(x,y,i) .long 4,28,i,0,7,1,3,3072,256,1,5,x,11,25,y,28
#define KV(g) .long 7,g,4,256,128,1,6,13,14,21,22,2,23
.p2align 4
Ldf_recipe:
    BUF(3,512*7680)
    BUF(8,512*1536)
    BUF(9,16*1536)
    BUF(10,16*1536)
    BUF(11,16*768)
    BUF(12,16*1536)
    BUF(13,512*512)
    BUF(14,512*512)
    BUF(15,16*1536)
    BUF(16,16*1536)
    BUF(17,16*6144)
    BUF(18,16*6144)
    WT(27,3)
    MM(0,27,3,8,15360,3072)
    WT(27,4)
    NORM(0,8,27,8)
    .long 7,1,2,3072,256,1,3,0,9,2
Ldf_body:
    LW(19,10)
    LW(20,14)
    LW(21,9)
    BUF(22,(65536+16)*1024)
    .long 5,23,0,0
    MM(0,19,8,13,3072,1024)
    MM(0,20,8,14,3072,1024)
    KV(0)
    LW(24,2)
    LW(25,0)
    LW(26,1)
    NORM(1,9,24,10)
    MM(1,26,10,11,3072,1536)
    CONV(10,12,0)
    LW(27,13)
    MM(1,27,12,15,3072,3072)
    MM(1,19,12,13,3072,1024)
    MM(1,20,12,14,3072,1024)
    KV(1)
    LW(27,12)
    .long 5,28,1,0
    .long 7,1,4,768,128,1,6,15,14,27,15,2,28
    .long 7,1,5,6144,256,1,5,15,22,16,2,23
    LW(27,11)
    MM(1,27,16,12,3072,3072)
    CONV(12,9,1)
    LW(24,8)
    LW(25,6)
    LW(26,7)
    NORM(1,9,24,10)
    MM(1,26,10,11,3072,1536)
    CONV(10,12,0)
    LW(27,4)
    MM(1,27,12,17,3072,12288)
    LW(27,5)
    MM(1,27,12,18,3072,12288)
    .long 7,1,6,12288,256,1,2,17,18
    LW(27,3)
    MM(1,27,17,12,12288,3072)
    CONV(12,9,1)
    .long 6,0
    WT(27,80)
    NORM(1,9,27,10)
    BUF(4,16*32768)
    BUF(5,16*128)
    MM(1,1,10,4,3072,65536)
    WT(27,0)
    MM(1,27,10,5,3072,256)
    WT(6,1)
    WT(7,2)
    .long 0,0
#include "nano_draft_layout.inc"
