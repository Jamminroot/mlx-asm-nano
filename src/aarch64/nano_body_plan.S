#include "../asm_macros.h"

// Draft variants that share the original graph's buffers.
// int nano_short_draft(const NanoBodyPlanner *);
//   draft -> short: the packed target head replaces the last projection.
// int nano_body_draft(const NanoBodyPlanner *, unsigned flags);
//   short -> mlp (only the MLP in 8 bits), body (flag 1: all 45 matrices) and
//   pack (one ctx_pack per matrix); flag 2 keeps Q/K/V in one allocation.
//   From the fifth attention on, row dispatches shrink to four rows.
// 0, or the failed check: 1 projection, 2 QKV layout, 3 matrix layout,
// 4 invalid dispatch, 5 buffer. The graphs are unusable after an error.
#define DRAFT       0
#define HEAD        8
#define SHORT       16
#define MLP         24
#define BODY        32
#define PACK        40
#define PROPOSALS   48
#define DEVICE      56
#define PIPELINES   64
#define RESOLVE     72
#define SHORT_HEAD  80
#define CTX_PACK    88
#define DF_MM8      96
#define DF_ATTN     104
#define DF_MM       112
#define DF_GQA      120
#define ROWS        1
#define DRAFT_TILES 4
#define FOUR        5
// Stack: bindings of the pack step, then of the df_mm8 step.
#define WEIGHT      0
#define QUANT       24
#define SCALE       48
#define CFG         72
#define BIND        96
#define QKV         216
#define QKV_SCALE   240
#define QKV_LAST    264
#define ATTN        272
#define MATRIX      280
#define GROUPED     288
#define FRAME       304

// \from must not be x9-x11.
.macro REF from,offset,to
    ldp x9,x10,[\from,#\offset]
    ldr x11,[\from,#\offset+16]
    stp x9,x10,[sp,#\to]
    str x11,[sp,#\to+16]
.endm
.macro KERNEL name
    ldr x0,[x19,#\name]
    ldr x9,[x19,#RESOLVE]
    blr x9
    mov x1,x0
.endm
// words in w1, Ref to [sp,#to]
.macro BUFFER to
    ldr x0,[x19,#DEVICE]
    ldr x0,[x0]
    mov w2,#0
    add x8,sp,#\to
    bl _nano_buffer
    ldr x0,[sp,#\to]
    cbz x0,Lbody_buffer
.endm

    .text
    .p2align 4
// Append step x1 to graph x0. w23 counts attentions, see above.
Lbody_append:
    mov w8,#0x70000
    ldr w9,[x0,x8]
    mov w10,#224
    umaddl x10,w9,w10,x0
    add w9,w9,#1
    str w9,[x0,x8]
    .irp offset,0,32,64,96,128,160,192
    ldp q0,q1,[x1,#\offset]
    stp q0,q1,[x10,#\offset]
    .endr
    ldr w9,[x10,#24]
    cmp w9,#ROWS
    ccmp w23,#5,#0,eq
    b.ne Lbody_appended
    mov w9,#FOUR
    str w9,[x10,#24]
Lbody_appended:
    ret

// x19 planner, x20 last projection, x21 short graph.
FUNC_START(nano_short_draft)
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x23,[sp,#32]
    sub sp,sp,#96
    mov x19,x0
    ldr x1,[x19,#DRAFT]
    ldr x21,[x19,#SHORT]
    mov w23,#0x70000
    ldr w9,[x1,x23]
    subs w10,w9,#2
    b.lo Lshort_bad
    str w10,[x21,x23]
    mov w11,#224
    umaddl x20,w10,w11,x1
    umull x2,w9,w11
    mov x0,x21
    bl _nano_copy
    ldr x9,[x20,#104]
    ldr x10,[x19,#PROPOSALS]
    ldr x11,[x10]
    cmp x9,x11
    b.ne Lshort_bad
    ldr x12,[x19,#HEAD]
    ldr w9,[x12,x23]
    cbz w9,Lshort_bad
    REF x12,56,0
    REF x12,80,24
    REF x20,80,48
    ldr x12,[x19,#PROPOSALS]
    REF x12,0,72
    KERNEL SHORT_HEAD
    mov x0,x21
    mov w2,#65536*32
    mov w3,#128
    mov x4,sp
    mov w5,#4
    mov w6,#0
    bl _nano_push
    cbz x0,Lshort_dispatch
    mov x0,x21
    add x1,x20,#224
    bl Lbody_append // w23 is not 5: the grid stays
    mov w0,#0
Lshort_out:
    mov sp,x29
    ldp x19,x20,[sp,#16]
    ldp x21,x23,[sp,#32]
    ldp x29,x30,[sp],#48
    ret
Lshort_bad:
    mov w0,#1
    b Lshort_out
Lshort_dispatch:
    mov w0,#4
    b Lshort_out
FUNC_END(nano_short_draft)

// x19 planner, x20 source step, w21 steps left (this one included), w22 flags,
// w23 attentions, w24 MLP matrices, w25 matrices, w26 x w27 current matrix,
// w28 it belongs to an MLP.
FUNC_START(nano_body_draft)
    stp x29,x30,[sp,#-96]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    sub sp,sp,#FRAME
    mov x19,x0
    mov w22,w1
    tbz w22,#2,Lbody_lookup
    KERNEL DF_GQA
    cbz x1,Lbody_dispatch
    str x1,[sp,#GROUPED]
Lbody_lookup:
    // Look up, never create.
    ldr x0,[x19,#PIPELINES]
    ldr x0,[x0]
    ldr x2,[x19,#DF_ATTN]
    bl "_objc_msgSend$objectForKeyedSubscript:"
    str x0,[sp,#ATTN]
    ldr x0,[x19,#PIPELINES]
    ldr x0,[x0]
    ldr x2,[x19,#DF_MM]
    bl "_objc_msgSend$objectForKeyedSubscript:"
    str x0,[sp,#MATRIX]
    str xzr,[sp,#QKV]
    ldr x20,[x19,#SHORT]
    mov w8,#0x70000
    ldr w21,[x20,x8]
    mov w23,#0
    mov w24,#0
    mov w25,#0
    cbz w21,Lbody_check
Lbody_step:
    ldr x8,[x20]
    ldp x9,x10,[sp,#ATTN]
    cmp x8,x9
    cinc w23,w23,eq
    // The head and the selector projection stay as they are.
    cmp x8,x10
    b.ne Lbody_plain
    cmp w21,#2
    b.ls Lbody_plain
    ldr x0,[x20,#32]
    bl "_objc_msgSend$contents"
    ldp w26,w27,[x0]
    mov w8,#12288
    cmp w26,w8
    ccmp w27,w8,#4,ne
    cset w28,eq
    add w24,w24,w28
    add w25,w25,#1
    orr w8,w28,w22
    tbz w8,#0,Lbody_plain
    // Q followed by K: one allocation for the three.
    tbz w22,#1,Lbody_range
    mov w8,#3072
    cmp w27,w8
    ccmp w26,w8,#0,eq
    b.ne Lbody_range
    ldr x8,[x20]
    ldr x9,[x20,#224]
    ldr w10,[x20,#236]
    cmp x8,x9
    b.ne Lbody_range
    cmp w10,#1024
    b.ne Lbody_range
    mov w1,#5120*3072/4
    BUFFER QKV
    mov w1,#5120
    BUFFER QKV_SCALE
    sub w8,w21,#2
    str w8,[sp,#QKV_LAST]
Lbody_range:
    ldr x12,[sp,#QKV]
    cbz x12,Lbody_alone
    ldr w9,[sp,#QKV_LAST]
    subs w9,w21,w9
    b.lo Lbody_alone
    // Rows 0, 3072 and 4096 of the shared matrix for Q, K and V.
    mov w10,#4096
    cbz w9,Lbody_slice
    mov w10,#3072
    cmp w9,#1
    csel w10,w10,wzr,eq
Lbody_slice:
    mov w8,#3072
    mov w11,#1024
    cmp w10,#0
    csel w11,w8,w11,eq
    cmp w26,w8
    ccmp w27,w11,#0,eq
    b.ne Lbody_layout
    umull x9,w10,w8
    stp x12,x9,[sp,#QUANT]
    str xzr,[sp,#QUANT+16]
    ldr x12,[sp,#QKV_SCALE]
    lsl w10,w10,#2
    stp x12,x10,[sp,#SCALE]
    str xzr,[sp,#SCALE+16]
    b Lbody_pack
Lbody_alone:
    mul w1,w26,w27
    lsr w1,w1,#2
    BUFFER QUANT
    mov w1,w27
    BUFFER SCALE
Lbody_pack:
    mov w1,#2
    BUFFER CFG
    bl "_objc_msgSend$contents"
    stp w26,wzr,[x0]
    REF x20,56,WEIGHT
    KERNEL CTX_PACK
    ldr x0,[x19,#PACK]
    lsl w2,w27,#5
    mov w3,#128
    mov x4,sp
    mov w5,#4
    mov w6,#0
    bl _nano_push
    cbz x0,Lbody_dispatch
    REF x20,32,BIND
    REF sp,QUANT,BIND+24
    REF x20,80,BIND+48
    REF x20,104,BIND+72
    REF sp,SCALE,BIND+96
    KERNEL DF_MM8
    ldr x0,[x19,#BODY]
    mov w2,w27
    mov w3,#32
    add x4,sp,#BIND
    mov w5,#5
    mov w6,#DRAFT_TILES
    bl _nano_push
    cbz x0,Lbody_dispatch
    cmp w28,#0
    csel x1,x0,x20,ne
    b Lbody_mlp
Lbody_plain:
    ldr x0,[x19,#BODY]
    mov x1,x20
    bl Lbody_append // keeps x1
    // Only the first four attention blocks have all 16 query rows.
    // x10 is the copied Step. Preserve the original and the MLP graph.
    tbz w22,#2,Lbody_mlp
    cmp w23,#5
    b.hs Lbody_mlp
    ldr x8,[sp,#ATTN]
    ldr x9,[x20]
    cmp x8,x9
    b.ne Lbody_mlp
    ldr x8,[sp,#GROUPED]
    mov w9,#2048
    str x8,[x10]
    str w9,[x10,#12]
Lbody_mlp:
    ldr x0,[x19,#MLP]
    bl Lbody_append
    add x20,x20,#224
    subs w21,w21,#1
    b.ne Lbody_step
Lbody_check:
    cmp w24,#15
    b.ne Lbody_count
    cmp w25,#45
    b.ne Lbody_count
    cmp w23,#5
    b.ne Lbody_count
    mov w0,#0
Lbody_out:
    mov sp,x29
    ldp x19,x20,[sp,#16]
    ldp x21,x22,[sp,#32]
    ldp x23,x24,[sp,#48]
    ldp x25,x26,[sp,#64]
    ldp x27,x28,[sp,#80]
    ldp x29,x30,[sp],#96
    ret
Lbody_layout:
    mov w0,#2
    b Lbody_out
Lbody_count:
    mov w0,#3
    b Lbody_out
Lbody_dispatch:
    mov w0,#4
    b Lbody_out
Lbody_buffer:
    mov w0,#5
    b Lbody_out
FUNC_END(nano_body_draft)
