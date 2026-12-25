#include "../asm_macros.h"

// int nano_decode_plan(const NanoDecodePlanner *, const Graph *source,
//                      unsigned verifier, unsigned schedule);
// Compile one decode graph (verifier 0 or 1) into target[verifier]: index and
// Q/K/V waves, fused recurrent gates, paired experts, MoE waves. Returns 0 or
// the failed check: 1 QKV, 2 index, 3 gate, 4 MoE input, 5 branch sizes,
// 6 router. The target is unusable after an error.
// x19 planner, x20 source, x21 target, x22 span, w23 layers left, w24 verifier,
// w25 schedule, w26/w27 qkv and qkv+3 (then scratch), x28 sizeof(Step).
// Stack: 13 known pipelines, then the snapshot of one MoE layer (48 steps).
#define TARGET      0
#define SPANS       8
#define GATES       16
#define CONFIG      24
#define PIPELINES   32
#define ALLOCATE    40
#define RESOLVE     48
#define NAMES       56  // packed_gates4, ssm_verify, pair_routes, paired_up
#define KNOWN       88
#define CACHE_KV    0
#define INDEX_KEY   8
#define INDEX_QUERY 16
#define INDEX_WEIGHTS 24
#define BF_VERIFY   32
#define GROUP_ROUTES 40
#define GROUPED_UP  48
#define READ_HC     56
#define ROUTER      64  // router, router16, router16_pair, router16_quad
#define SELECT10    96
#define SNAPSHOT    112
#define FUSE_BIT    1
#define WAVES_BIT   2
#define PAIR_BIT    3
#define INDEX_BIT   4

.macro STEP out,base,index
    umaddl \out,\index,w28,\base
.endm
.macro EXPECT base,offset,known
    ldr x16,[\base,#\offset]
    ldr x17,[sp,#\known]
    cmp x16,x17
.endm
.macro REF from,offset,to
    ldp x13,x14,[\from,#\offset]
    ldr x15,[\from,#\offset+16]
    stp x13,x14,[x10,#\to]
    str x15,[x10,#\to+16]
.endm

FUNC_START(nano_decode_plan)
    stp x29,x30,[sp,#-96]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    sub sp,sp,#2,lsl #12
    sub sp,sp,#2672
    mov x19,x0
    mov x20,x1
    mov w24,w2
    mov w25,w3
    ldp x21,x22,[x19,#TARGET]
    mov w9,#8
    movk w9,#7,lsl #16
    umaddl x21,w24,w9,x21
    mov w9,#960
    umaddl x22,w24,w9,x22
    mov w28,#224
    mov w8,#0x70000
    ldr w9,[x20,x8]
    str w9,[x21,x8]
    mov x0,x21
    umull x2,w9,w28
    bl _nano_copy
    // Look up, never create: a kernel absent from the graphs stays absent.
    mov x23,#0
Lplan_known:
    ldr x8,[x19,#PIPELINES]
    ldr x0,[x8]
    add x8,x19,#KNOWN
    ldr x2,[x8,x23,lsl #3]
    bl "_objc_msgSend$objectForKeyedSubscript:"
    str x0,[sp,x23,lsl #3]
    add x23,x23,#1
    cmp x23,#13
    b.lo Lplan_known
    mov w23,#40

Lplan_layer:
    ldr w26,[x22]
    add w27,w26,#3
    // Q, K, V: one input, one output, ascending slices.
    STEP x9,x20,w26
    ldr x10,[x9,#80]
    ldr x11,[x9,#104]
    mov w12,#3
Lplan_qkv:
    ldr w14,[x9,#20]
    cmp w14,#4
    b.lo Lplan_bad_qkv
    ldr x14,[x9,#80]
    cmp x14,x10
    b.ne Lplan_bad_qkv
    ldp x14,x13,[x9,#104]
    cmp x14,x11
    b.ne Lplan_bad_qkv
    cmp w12,#3
    b.eq Lplan_first
    cmp x13,x15
    b.ls Lplan_bad_qkv
Lplan_first:
    mov x15,x13
    add x9,x9,#224
    subs w12,w12,#1
    b.ne Lplan_qkv
    // x9 is now source[qkv+3], w12 zero.

    ldr w8,[x22,#16]
    cbnz w8,Lplan_recurrent
    tbz w25,#WAVES_BIT,Lplan_body
    tbz w25,#INDEX_BIT,Lplan_body
    // Producers 1,3,5 join Q/K/V, consumers 0,2,4 form the next wave.
    STEP x10,x21,w27
    EXPECT x9,0,CACHE_KV
    b.ne Lplan_bad_index
    EXPECT x9,448,INDEX_KEY
    b.ne Lplan_bad_index
    EXPECT x9,672,INDEX_QUERY
    b.ne Lplan_bad_index
    EXPECT x9,1120,INDEX_WEIGHTS
    b.ne Lplan_bad_index
    mov w11,#0x0531
    movk w11,#0x42,lsl #16
Lplan_index:
    and w13,w11,#15
    STEP x13,x9,w13
    .irp offset,0,32,64,96,128,160,192
    ldp q0,q1,[x13,#\offset]
    stp q0,q1,[x10,#\offset]
    .endr
    cmp w12,#3
    cset w14,ne
    strb w14,[x10,#29]
    add x10,x10,#224
    lsr w11,w11,#4
    add w12,w12,#1
    cmp w12,#6
    b.lo Lplan_index
    b Lplan_body

Lplan_recurrent:
    cbz w24,Lplan_body
    tbz w25,#FUSE_BIT,Lplan_body
    EXPECT x9,0,BF_VERIFY
    b.ne Lplan_bad_gate
    EXPECT x9,224,BF_VERIFY
    b.ne Lplan_bad_gate
    EXPECT x9,448,BF_VERIFY
    b.ne Lplan_bad_gate
    ldr w10,[x9,#12]
    mov w11,#1536*32
    cmp w10,w11
    b.ne Lplan_bad_gate
    ldr w10,[x9,#236]
    cmp w10,#24*32
    b.ne Lplan_bad_gate
    ldr w10,[x9,#460]
    cmp w10,#72*32
    b.ne Lplan_bad_gate
    // One shape table for all layers, allocated by the first fusion.
    ldr x8,[x19,#CONFIG]
    ldr x9,[x8]
    cbnz x9,Lplan_config
    mov x0,#9
    ldr x9,[x19,#ALLOCATE]
    blr x9
    ldr x8,[x19,#CONFIG]
    ldr x0,[x8]
    bl "_objc_msgSend$contents"
    adr x9,Lplan_shapes
    ldp q0,q1,[x9]
    ldr w10,[x9,#32]
    stp q0,q1,[x0]
    str w10,[x0,#32]
Lplan_config:
    ldr x9,[x19,#GATES]
    mov w10,#40
    sub w10,w10,w23
    mov w11,#24
    umaddl x26,w10,w11,x9
    ldp x0,x10,[x19,#NAMES]
    ldr x9,[x26]
    cbnz x9,Lplan_fuse
    mov x0,x10
    ldr x26,[x19,#CONFIG]
Lplan_fuse:
    ldr x9,[x19,#RESOLVE]
    blr x9
    STEP x9,x20,w27
    STEP x10,x21,w27
    str x0,[x10]
    mov w11,#1632*32
    mov w12,#128
    stp wzr,w11,[x10,#8]
    str w12,[x10,#16]
    mov w11,#8
    stp w11,wzr,[x10,#20]
    str wzr,[x10,#28]
    REF x26,0,32
    REF x9,56,56
    REF x9,80,80
    REF x9,104,104
    REF x9,280,128
    REF x9,328,152
    add x9,x9,#448
    REF x9,56,176
    REF x9,104,200
    str wzr,[x10,#236]
    str wzr,[x10,#460]
    sub w26,w27,#3

Lplan_body:
    ldr w8,[x22,#20]
    cbnz w8,Lplan_moe
    tbz w25,#WAVES_BIT,Lplan_next
    // K, V and the recurrent gates join Q.
    mov w9,#2
    ldr w8,[x22,#16]
    cbz w8,Lplan_dense
    add w9,w9,w24,lsl #1
    add w9,w9,#1
Lplan_dense:
    STEP x10,x21,w26
    mov w11,#1
Lplan_parallel:
    add x10,x10,#224
    strb w11,[x10,#29]
    subs w9,w9,#1
    b.ne Lplan_parallel
    b Lplan_next

Lplan_moe:
    cbz w24,Lplan_waves
    tbz w25,#PAIR_BIT,Lplan_waves
    ldr w27,[x22,#4]
Lplan_pair:
    ldr w8,[x22,#8]
    cmp w27,w8
    b.hs Lplan_waves
    STEP x26,x21,w27
    EXPECT x26,0,GROUP_ROUTES
    b.ne Lplan_up
    ldr x0,[x19,#NAMES+16]
    ldr x9,[x19,#RESOLVE]
    blr x9
    str x0,[x26]
Lplan_up:
    EXPECT x26,0,GROUPED_UP
    b.ne Lplan_paired
    ldr x0,[x19,#NAMES+24]
    ldr x9,[x19,#RESOLVE]
    blr x9
    str x0,[x26]
Lplan_paired:
    add w27,w27,#1
    b Lplan_pair

Lplan_waves:
    tbz w25,#WAVES_BIT,Lplan_next
    ldr w26,[x22]
    cmp w26,#2
    b.lo Lplan_bad_input
    STEP x9,x21,w26
    sub x9,x9,#448
    EXPECT x9,0,READ_HC
    b.ne Lplan_bad_input
    EXPECT x9,224,READ_HC
    b.ne Lplan_bad_input
    tbz w25,#INDEX_BIT,Lplan_sizes
    mov w10,#1
    strb w10,[x9,#253]
Lplan_sizes:
    ldp w10,w11,[x22,#4]
    ldr w12,[x22,#12]
    cmp w26,w10
    b.hi Lplan_bad_sizes
    cmp w11,w12
    b.hi Lplan_bad_sizes
    sub w27,w12,w26
    cmp w27,#48
    b.hs Lplan_bad_sizes
    sub w11,w11,w10
    sub w11,w11,#4
    cmp w11,#20
    b.hi Lplan_bad_sizes
    STEP x9,x21,w10
    ldr x10,[x9]
    ldp x11,x12,[sp,#ROUTER]
    ldp x13,x14,[sp,#ROUTER+16]
    cmp x10,x11
    ccmp x10,x12,#4,ne
    ccmp x10,x13,#4,ne
    ccmp x10,x14,#4,ne
    b.ne Lplan_bad_router
    EXPECT x9,224,SELECT10
    b.ne Lplan_bad_router
    // The latent projection needs only r, not the top-10 selection.
    add w10,w24,#2
    STEP x10,x9,w10
    ldr x10,[x10,#80]
    ldr x11,[x9,#56]
    cmp x10,x11
    b.ne Lplan_bad_router
    STEP x26,x21,w26
    add x0,sp,#SNAPSHOT
    mov x1,x26
    umull x2,w27,w28
    bl _nano_copy
    mov x0,x26
    add x1,sp,#SNAPSHOT
    mov w2,w27
    ldp w8,w3,[x22]
    ldr w4,[x22,#8]
    sub w3,w3,w8
    sub w4,w4,w8
    add w5,w24,#2
    // First wave: Q/K/V plus the gates, one step when they are fused.
    mov w6,#3
    ldr w8,[x22,#16]
    cbz w8,Lplan_schedule
    mov w6,#4
    cbz w24,Lplan_schedule
    tbnz w25,#FUSE_BIT,Lplan_schedule
    mov w6,#6
Lplan_schedule:
    bl _nano_waves
Lplan_next:
    add x22,x22,#24
    subs w23,w23,#1
    b.ne Lplan_layer
    mov w0,#0
Lplan_out:
    mov sp,x29
    ldp x19,x20,[sp,#16]
    ldp x21,x22,[sp,#32]
    ldp x23,x24,[sp,#48]
    ldp x25,x26,[sp,#64]
    ldp x27,x28,[sp,#80]
    ldp x29,x30,[sp],#96
    ret
Lplan_bad_qkv:
    mov w0,#1
    b Lplan_out
Lplan_bad_index:
    mov w0,#2
    b Lplan_out
Lplan_bad_gate:
    mov w0,#3
    b Lplan_out
Lplan_bad_input:
    mov w0,#4
    b Lplan_out
Lplan_bad_sizes:
    mov w0,#5
    b Lplan_out
Lplan_bad_router:
    mov w0,#6
    b Lplan_out
    .p2align 2
Lplan_shapes:
    .long 3072,1536,1536,3072,24,24,3072,72,72
FUNC_END(nano_decode_plan)
