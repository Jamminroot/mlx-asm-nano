#include "../asm_macros.h"

// int nano_expert_plan(const NanoExpertPlan *, const ExpertRefs *,
//                      const Ref *r, const Ref *extra, unsigned flags);
// Append the routed experts of the current layer to all decode and prompt
// graphs: router, top 10, latent projection, up, down (dense or split into
// masks, spans and join), reduction. 0, or 1 for an invalid dispatch.
// Flags: 1 exact small prompts, 2 paired exact up, 4 prompt keeps its dense
// down (NANO_SP_DUAL), 8 dual spans, 16 draft graphs, 32 profile categories.
#define BLOCK       0
#define SHORT       8
#define VERIFY      16
#define COPY        24
#define SINGLE      32
#define DENSE       40
#define PACK        48
#define MAP         56
#define ORDER       64
#define DENSE_START 72
#define DENSE_STEPS 80
#define ROUTE       88
#define MATRIX      96
#define WEIGHT      104
#define ALLOCATE    112
#define FANOUT      120
#define RESOLVE     128
#define OPS         136 // select10, expert_up, expert_down, reduce10
#define EXACT_UP2   168
#define TILE_PACK   176
#define TILED_DOWN  184
#define MASKS       192
#define DUAL_SPAN   200
#define SCALAR      208
#define JOIN        216
#define EXACT_BIT   0
#define PAIR_BIT    1
#define KEEP_BIT    2
#define DUAL_BIT    3
#define DRAFT_BIT   4
#define PROFILE_BIT 5
#define EXPERT_TILES 3
#define EXPERT_ROWS 7
// ExpertRefs
#define E_PROB      0
#define E_IDS       24
#define E_LATENT    48
#define E_UP        72
#define E_DOWN      96
#define E_MASKS     120
#define E_PARTIALS  144
#define E_IDENTITY  168
#define E_PROMPT    192
#define E_SCORES    216
#define E_SPARSE    240
// Stack: seven bindings, then local Refs. A and B are by-value arguments,
// which the callee may overwrite.
#define ARG(n)      (n*24)
#define WU          168
#define WD          192
#define SPANS       216
#define EXACT       240
#define A           264
#define B           288
#define FRAME       320

// \from must not be x9-x11.
.macro REF from,offset,to
    ldp x9,x10,[\from,#\offset]
    ldr x11,[\from,#\offset+16]
    stp x9,x10,[sp,#\to]
    str x11,[sp,#\to+16]
.endm
.macro LOAD name,type,k,n,e,to
    adr x0,\name
    mov w1,#\type
    mov x2,#\k
    mov x3,#\n
    mov x4,#\e
    add x8,sp,#\to
    ldr x9,[x19,#WEIGHT]
    blr x9
.endm
.macro FAN op,threads,group,n,kind
    ldr x0,[x19,#OPS+8*\op]
    mov w1,#\threads
    mov w2,#\group
    mov x3,sp
    mov w4,#\n
    mov w5,#\kind
    mov w6,#0
    ldr x9,[x19,#FANOUT]
    blr x9
.endm
.macro PROJECT name,k,n
    adr x0,\name
    add x1,sp,#A
    add x2,sp,#B
    mov w3,#\k
    mov w4,#\n
    ldr x9,[x19,#MATRIX]
    blr x9
.endm
// Graph in x0, threads in w2, bindings at sp.
.macro PUSH kernel,group,n,grid
    ldr x1,[x19,#\kernel]
    mov w3,#\group
    mov x4,sp
    mov w5,#\n
    mov w6,#\grid
    bl Lexpert_push
    cbz x0,Lexpert_bad
.endm
.macro COPY_STEP
    .irp offset,0,32,64,96,128,160,192
    ldp q0,q1,[x1,#\offset]
    stp q0,q1,[x0,#\offset]
    .endr
.endm

    .text
    .p2align 4
// nano_push with the kernel's name in x1.
Lexpert_push:
    stp x29,x30,[sp,#-64]!
    mov x29,sp
    stp x0,x4,[sp,#16]
    stp w2,w3,[sp,#32]
    stp w5,w6,[sp,#40]
    mov x0,x1
    ldr x9,[x19,#RESOLVE]
    blr x9
    mov x1,x0
    ldp x0,x4,[sp,#16]
    ldp w2,w3,[sp,#32]
    ldp w5,w6,[sp,#40]
    bl _nano_push
    ldp x29,x30,[sp],#64
    ret

// The last step of the prompt graph has w1 exact steps, starting with the
// next one. Returns that step in x0, graph length already advanced.
Lexpert_dense:
    mov w12,#0x70000
    ldr x8,[x19,#BLOCK]
    ldr w9,[x8,x12]
    sub w9,w9,#1
    ldr x8,[x19,#DENSE]
    ldr w10,[x8,x12]
    ldp x13,x14,[x19,#DENSE_START]
    str w10,[x13,w9,uxtw #2]
    str w1,[x14,w9,uxtw #2]
    add w11,w10,w1
    str w11,[x8,x12]
    mov w11,#224
    umaddl x0,w10,w11,x8
    ret

// x19 plan, x20 refs, x21 r, x22 extra, w23 flags; in the sparse loop x25
// graph, w26 routed rows, w27 grid, w28 graph index; x24 scratch.
FUNC_START(nano_expert_plan)
    stp x29,x30,[sp,#-96]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    sub sp,sp,#FRAME
    mov x19,x0
    mov x20,x1
    mov x21,x2
    mov x22,x3
    mov w23,w4

    REF x21,0,A
    REF x20,E_PROB,B
    add x0,sp,#A
    add x1,sp,#B
    ldr x9,[x19,#ROUTE]
    blr x9
    LOAD Lname_bias,0,512,1,1,ARG(1)
    REF x20,E_PROB,ARG(0)
    REF x20,E_IDS,ARG(2)
    FAN 0,32,32,3,6
    REF x21,0,A
    REF x20,E_LATENT,B
    PROJECT Lname_down,3072,768
    LOAD Lname_up_exps,39,768,4096,512,WU
    LOAD Lname_down_exps,39,4096,768,512,WD
    REF sp,WU,ARG(0)
    REF x20,E_LATENT,ARG(1)
    REF x20,E_UP,ARG(2)
    REF x20,E_IDS,ARG(3)
    FAN 1,40960*8,128,4,2

    tbz w23,#EXACT_BIT,Lexpert_down
    // The copy graph's up projection, over the prompt's sorted slots.
    mov w1,#1
    bl Lexpert_dense
    ldr x8,[x19,#COPY]
    ldr w9,[x8,x12]
    sub w9,w9,#1
    umaddl x1,w9,w11,x8
    COPY_STEP
    ldr x8,[x19,#MAP]
    ldr x8,[x8]
    mov w9,#4
    stp x8,x9,[x0,#128]
    str xzr,[x0,#144]
    tbz w23,#PAIR_BIT,Lexpert_down
    ldr x24,[x19,#MAP]
    REF x24,0,ARG(3) // weights, latent and output are still bound
    ldr x0,[x19,#DENSE]
    mov w2,#256*128
    PUSH EXACT_UP2,128,4,EXPERT_TILES
    tbz w23,#PROFILE_BIT,Lexpert_down
    mov w9,#1
    str w9,[x0,#8]

Lexpert_down:
    REF sp,WD,ARG(0)
    REF x20,E_UP,ARG(1)
    REF x20,E_DOWN,ARG(2)
    REF x20,E_IDS,ARG(3)
    FAN 2,7680*8,128,4,3
    ldr w8,[x20,#E_SPARSE]
    cbz w8,Lexpert_reduce

    // Repacked weights and their exact tail, one pack step per layer.
    mov w0,#512*768*128*4
    add x8,sp,#SPANS
    ldr x9,[x19,#ALLOCATE]
    blr x9
    mov w0,#512*768*32
    add x8,sp,#EXACT
    ldr x9,[x19,#ALLOCATE]
    blr x9
    // The dense weights are still bound.
    REF sp,SPANS,ARG(1)
    REF sp,EXACT,ARG(2)
    ldr x0,[x19,#PACK]
    mov w2,#512*768*32
    PUSH TILE_PACK,256,3,0
    tbnz w23,#KEEP_BIT,Lexpert_split
    REF sp,SPANS,ARG(0)
    REF x20,E_UP,ARG(1)
    REF x20,E_DOWN,ARG(2)
    ldr x24,[x19,#MAP]
    REF x24,0,ARG(3)
    REF sp,EXACT,ARG(4)
    ldr x0,[x19,#BLOCK]
    mov w8,#0x70000
    ldr w9,[x0,x8]
    sub w9,w9,#1
    str w9,[x0,x8]
    mov w2,#384
    PUSH TILED_DOWN,32,5,EXPERT_TILES

    // Replace the down projection of single, short, verify and copy.
Lexpert_split:
    mov w28,#0
Lexpert_graph:
    adr x8,Lexpert_graphs
    add x8,x8,x28,lsl #2
    ldrb w9,[x8]
    ldrb w26,[x8,#1]
    ldrb w27,[x8,#2]
    ldr x25,[x19,x9]
    mov w8,#0x70000
    ldr w9,[x25,x8]
    sub w9,w9,#1
    str w9,[x25,x8]
    REF x20,E_UP,ARG(0)
    REF x20,E_MASKS,ARG(1)
    lsl w2,w26,#12
    ldr x1,[x19,#MASKS]
    mov w3,#256
    mov w5,#2
    bl Lexpert_piece
    REF sp,SPANS,ARG(0)
    REF sp,EXACT,ARG(1)
    REF x20,E_UP,ARG(2)
    REF x20,E_MASKS,ARG(3)
    REF x20,E_IDS,ARG(4)
    ldr x24,[x19,#ORDER]
    add x8,x20,#E_IDENTITY
    cmp w28,#0
    csel x24,x8,x24,eq
    REF x24,0,ARG(5)
    REF x20,E_PARTIALS,ARG(6)
    ldp x1,x8,[x19,#DUAL_SPAN]
    mov w9,#768*4
    mul w2,w26,w9
    tbnz w23,#DUAL_BIT,Lexpert_span
    mov x1,x8
    lsl w2,w2,#1
Lexpert_span:
    mov w3,#128
    mov w5,#7
    bl Lexpert_piece
    REF x20,E_PARTIALS,ARG(0)
    REF x20,E_DOWN,ARG(1)
    ldr x1,[x19,#JOIN]
    mov w9,#768*32
    mul w2,w26,w9
    mov w3,#128
    mov w5,#2
    bl Lexpert_piece
    add w28,w28,#1
    cmp w28,#4
    b.eq Lexpert_exact
    cmp w28,#2
    b.ne Lexpert_graph
    tbnz w23,#DRAFT_BIT,Lexpert_graph
    b Lexpert_reduce

Lexpert_exact:
    // Exact small prompts: the copy graph's three steps, on prompt scratch.
    tbz w23,#EXACT_BIT,Lexpert_reduce
    mov w1,#3
    bl Lexpert_dense
    ldr w9,[x25,x12]
    sub w9,w9,#3
    umaddl x1,w9,w11,x25
    mov x24,x0
    mov x2,#3*224
    bl _nano_copy
    ldp x8,x9,[x20,#E_PROMPT]
    ldr x10,[x20,#E_PROMPT+16]
    stp x8,x9,[x24,#56]
    str x10,[x24,#72]
    stp x8,x9,[x24,#224+104]
    str x10,[x24,#224+120]
    ldr x8,[x19,#MAP]
    ldr x8,[x8]
    mov w9,#4
    stp x8,x9,[x24,#224+152]
    str xzr,[x24,#224+168]
    ldp x8,x9,[x20,#E_SCORES]
    ldr x10,[x20,#E_SCORES+16]
    stp x8,x9,[x24,#224+176]
    str x10,[x24,#224+192]
    stp x8,x9,[x24,#448+32]
    str x10,[x24,#448+48]

Lexpert_reduce:
    LOAD Lname_norm,0,768,1,1,ARG(2)
    REF x20,E_DOWN,ARG(0)
    REF x20,E_IDS,ARG(1)
    REF x20,E_LATENT,ARG(3)
    FAN 3,256,256,4,0
    REF x20,E_LATENT,A
    REF x22,0,B
    PROJECT Lname_up,768,3072
    mov w0,#0
Lexpert_out:
    mov sp,x29
    ldp x19,x20,[sp,#16]
    ldp x21,x22,[sp,#32]
    ldp x23,x24,[sp,#48]
    ldp x25,x26,[sp,#64]
    ldp x27,x28,[sp,#80]
    ldp x29,x30,[sp],#96
    ret
Lexpert_bad:
    mov w0,#1
    b Lexpert_out

// One step of a split down projection. Leaves the function on failure:
// Lexpert_out restores everything from x29.
Lexpert_piece:
    mov x24,x30
    mov x0,x25
    mov x4,sp
    mov w6,w27
    bl Lexpert_push
    cbz x0,Lexpert_bad
    ret x24

// Graph offset in the plan, routed rows, grid.
Lexpert_graphs:
    .byte SINGLE,10,0,0, SHORT,80,0,0, VERIFY,40,0,0, COPY,80,EXPERT_ROWS,0
Lname_bias:      .asciz "exp_probs_b.bias"
Lname_down:      .asciz "ffn_latent_down"
Lname_up_exps:   .asciz "ffn_up_exps"
Lname_down_exps: .asciz "ffn_down_exps"
Lname_norm:      .asciz "ffn_routed_norm"
Lname_up:        .asciz "ffn_latent_up"
    .p2align 2
FUNC_END(nano_expert_plan)
