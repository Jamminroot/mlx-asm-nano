#include "../asm_macros.h"

// ARM64 ASM port of buildGpuContext() from src/metal/nano_draft.inc:130-152.
// Reuses _nano_buffer and _nano_push from src/aarch64/nano_graph.S.
//
// NanoGpuContext (96 bytes):
//   +0  id<MTLDevice> device
//   +8  const Graph *context
//   +16 Graph *gpuContext
//   +24 Graph *ctxPack
//   +32 id kernels[5]  { df_mm, df_kv, ctx_pack, ctx_dot, ctx_split }
//   +72 Ref taps       (24 bytes)
//
// Returns:
//   0  ok
//  -1  context->n != 17
//  -2  unexpected context projection pipeline (!= df_mm)
//  -3  unexpected context KV pipeline (!= df_kv)
//  -4  buffer allocation or contents failure
//  -5  graph capacity / nano_push failure

.equ CTX_HIDDEN,    0
.equ CTX_PROJECTED, 24
.equ CTX_Q,         48
.equ CTX_SCALES,    72
.equ CTX_CFG,       96
.equ CTX_ARGS,      120

FUNC_START(nano_build_gpu_context)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #256

    mov     x19, x0                 // ctx
    ldp     x20, x21, [x19]         // x20 = device, x21 = context
    ldp     x22, x23, [x19, #16]    // x22 = gpuContext, x23 = ctxPack

    // Validate context->n == 17 before allocating.
    add     x8, x21, #0x70, lsl #12
    ldr     w8, [x8]
    cmp     w8, #17
    b.ne    Lctx_err_graph

    // hidden = context->steps[0].args[3] (offset 32 + 3*24 = 104)
    add     x0, sp, #CTX_HIDDEN
    add     x1, x21, #104
    bl      Lctx_copy_ref

    // projected = buf(4 * 10240 / 2) = buf(20480)
    add     x8, sp, #CTX_PROJECTED
    mov     x0, x20
    mov     x1, #20480
    mov     w2, #0
    mov     x3, #0
    mov     x4, #0
    bl      _nano_buffer
    ldr     x8, [sp, #CTX_PROJECTED]
    cbz     x8, Lctx_err_alloc

    // Two packing/dot stages:
    //   stage 0: k=15360, n=3072,  j in 0..0,  stepIdx=0,                  packThreads=3072*32
    //   stage 1: k=3072,  n=10240, j in 0..9,  stepIdx=2+3*(j/2)+(j%2),    packThreads=1024*32
    mov     w24, #0                 // stage = 0
Lctx_stage:
    cbnz    w24, Lctx_stage1
    mov     w26, #15360             // k
    mov     w27, #3072              // n
    mov     w28, #1                 // j_limit
    b       Lctx_stage_alloc
Lctx_stage1:
    mov     w26, #3072              // k
    mov     w27, #10240             // n
    mov     w28, #10                // j_limit

Lctx_stage_alloc:
    // q = buf(k * n / 4)
    mul     x1, x26, x27
    lsr     x1, x1, #2
    add     x8, sp, #CTX_Q
    mov     x0, x20
    mov     w2, #0
    mov     x3, #0
    mov     x4, #0
    bl      _nano_buffer
    ldr     x8, [sp, #CTX_Q]
    cbz     x8, Lctx_err_alloc

    // scales = buf(n)
    add     x8, sp, #CTX_SCALES
    mov     x0, x20
    mov     x1, x27
    mov     w2, #0
    mov     x3, #0
    mov     x4, #0
    bl      _nano_buffer
    ldr     x8, [sp, #CTX_SCALES]
    cbz     x8, Lctx_err_alloc

    // Inner pack loop: j = 0 .. j_limit - 1
    mov     w25, #0
Lctx_pack_loop:
    // stepIdx = stage ? (2 + 3*(j/2) + (j&1)) : 0
    mov     w8, #0
    cbz     w24, Lctx_pack_step
    lsr     w9, w25, #1
    add     w9, w9, w9, lsl #1      // 3 * (j / 2)
    and     w10, w25, #1
    add     w8, w9, w10
    add     w8, w8, #2
Lctx_pack_step:
    mov     w9, #224
    umaddl  x9, w8, w9, x21         // x9 = &context->steps[stepIdx]
    ldr     x10, [x9]               // step.pipeline
    ldr     x11, [x19, #32]         // kernels[0] == df_mm
    cmp     x10, x11
    b.ne    Lctx_err_proj

    // args[0] = step.args[1] (offset 32 + 24 = 56)
    add     x0, sp, #CTX_ARGS
    add     x1, x9, #56
    bl      Lctx_copy_ref
    // args[1] = q
    add     x0, sp, #(CTX_ARGS + 24)
    add     x1, sp, #CTX_Q
    bl      Lctx_copy_ref
    // args[2] = scales
    add     x0, sp, #(CTX_ARGS + 48)
    add     x1, sp, #CTX_SCALES
    bl      Lctx_copy_ref
    // args[3] = dfConfig(k, j * 1024)
    add     x8, sp, #(CTX_ARGS + 72)
    mov     w1, w26
    lsl     w2, w25, #10
    bl      Lctx_alloc_cfg
    cbz     w0, Lctx_err_alloc

    // nano_push(ctxPack, ctx_pack, (stage ? 1024 : 3072) * 32, 128, args, 4, 0)
    mov     x0, x23
    ldr     x1, [x19, #48]          // kernels[2] == ctx_pack
    mov     w8, #3072
    mov     w9, #1024
    cmp     w24, #0
    csel    w2, w8, w9, eq
    lsl     w2, w2, #5              // * 32
    mov     w3, #128
    add     x4, sp, #CTX_ARGS
    mov     w5, #4
    mov     w6, #0
    bl      _nano_push
    cbz     x0, Lctx_err_push
    str     wzr, [x0, #8]           // category = 0

    add     w25, w25, #1
    cmp     w25, w28
    b.lo    Lctx_pack_loop

    // push(gpuContext, ctx_dot, n * 32, 128, {q, scales, stage?hidden:taps, stage?projected:hidden, dfConfig(k,n)}, 5)
    add     x0, sp, #CTX_ARGS
    add     x1, sp, #CTX_Q
    bl      Lctx_copy_ref
    add     x0, sp, #(CTX_ARGS + 24)
    add     x1, sp, #CTX_SCALES
    bl      Lctx_copy_ref
    add     x0, sp, #(CTX_ARGS + 48)
    add     x8, x19, #72            // &ctx->taps
    add     x9, sp, #CTX_HIDDEN
    cmp     w24, #0
    csel    x1, x8, x9, eq
    bl      Lctx_copy_ref
    add     x0, sp, #(CTX_ARGS + 72)
    add     x8, sp, #CTX_HIDDEN
    add     x9, sp, #CTX_PROJECTED
    cmp     w24, #0
    csel    x1, x8, x9, eq
    bl      Lctx_copy_ref
    add     x8, sp, #(CTX_ARGS + 96)
    mov     w1, w26
    mov     w2, w27
    bl      Lctx_alloc_cfg
    cbz     w0, Lctx_err_alloc

    mov     x0, x22
    ldr     x1, [x19, #56]          // kernels[3] == ctx_dot
    lsl     w2, w27, #5             // n * 32
    mov     w3, #128
    add     x4, sp, #CTX_ARGS
    mov     w5, #5
    mov     w6, #0
    bl      _nano_push
    cbz     x0, Lctx_err_push
    str     wzr, [x0, #8]

    // if (!stage) gpuContext.steps[gpuContext.n++] = context->steps[1];
    cbnz    w24, Lctx_next_stage
    mov     x0, x22
    add     x1, x21, #224           // &context->steps[1]
    bl      Lctx_copy_step
    cbz     w0, Lctx_err_push

Lctx_next_stage:
    add     w24, w24, #1
    cmp     w24, #2
    b.lo    Lctx_stage

    // KV split loop: i = 0..4, kv = context->steps[4 + 3*i]
    mov     w24, #0
Lctx_kv_loop:
    add     w8, w24, w24, lsl #1    // 3 * i
    add     w8, w8, #4              // 4 + 3 * i
    mov     w9, #224
    umaddl  x25, w8, w9, x21        // x25 = &context->steps[4 + 3*i]
    ldr     x10, [x25]              // kv.pipeline
    ldr     x11, [x19, #40]         // kernels[1] == df_kv
    cmp     x10, x11
    b.ne    Lctx_err_kv

    // push(gpuContext, ctx_split, 4096, 256, {projected, kv.args[0], kv.args[1], kv.args[5]}, 4)
    add     x0, sp, #CTX_ARGS
    add     x1, sp, #CTX_PROJECTED
    bl      Lctx_copy_ref
    add     x0, sp, #(CTX_ARGS + 24)
    add     x1, x25, #32            // kv.args[0]
    bl      Lctx_copy_ref
    add     x0, sp, #(CTX_ARGS + 48)
    add     x1, x25, #56            // kv.args[1]
    bl      Lctx_copy_ref
    add     x0, sp, #(CTX_ARGS + 72)
    add     x1, x25, #152           // kv.args[5] (32 + 5*24)
    bl      Lctx_copy_ref

    mov     x0, x22
    ldr     x1, [x19, #64]          // kernels[4] == ctx_split
    mov     w2, #4096
    mov     w3, #256
    add     x4, sp, #CTX_ARGS
    mov     w5, #4
    mov     w6, #0
    bl      _nano_push
    cbz     x0, Lctx_err_push
    str     wzr, [x0, #8]

    // gpuContext.steps[gpuContext.n++] = kv;
    mov     x0, x22
    mov     x1, x25
    bl      Lctx_copy_step
    cbz     w0, Lctx_err_push

    add     w24, w24, #1
    cmp     w24, #5
    b.lo    Lctx_kv_loop

    mov     w0, #0
    b       Lctx_exit

Lctx_err_graph:
    mov     w0, #-1
    b       Lctx_exit
Lctx_err_proj:
    mov     w0, #-2
    b       Lctx_exit
Lctx_err_kv:
    mov     w0, #-3
    b       Lctx_exit
Lctx_err_alloc:
    mov     w0, #-4
    b       Lctx_exit
Lctx_err_push:
    mov     w0, #-5

Lctx_exit:
    mov     sp, x29
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// Helper: copy 24-byte Ref from x1 to x0 (leaf, clobbers x8..x10).
Lctx_copy_ref:
    ldp     x8, x9, [x1]
    ldr     x10, [x1, #16]
    stp     x8, x9, [x0]
    str     x10, [x0, #16]
    ret

// Helper: append 224-byte Step from x1 into Graph *x0; returns w0=1 ok or 0 if full.
Lctx_copy_step:
    add     x8, x0, #0x70, lsl #12
    ldr     w9, [x8]
    cmp     w9, #2048
    b.hs    Lctx_cs_full
    mov     w10, #224
    umaddl  x2, w9, w10, x0
    add     w9, w9, #1
    str     w9, [x8]
    .irp offset,0,32,64,96,128,160,192
    ldp     q0, q1, [x1, #\offset]
    stp     q0, q1, [x2, #\offset]
    .endr
    mov     w0, #1
    ret
Lctx_cs_full:
    mov     w0, #0
    ret

// Helper: allocate 2-word config buffer via _nano_buffer into Ref *x8, write (w1, w2) to contents.
// Uses x20 = device. Returns w0=1 ok or 0 on allocation/contents failure.
Lctx_alloc_cfg:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x8, [sp, #16]
    stp     w1, w2, [sp, #24]
    mov     x0, x20
    mov     x1, #2
    mov     w2, #0
    mov     x3, #0
    mov     x4, #0
    bl      _nano_buffer
    ldr     x8, [sp, #16]
    ldr     x0, [x8]
    cbz     x0, Lctx_cfg_fail
    bl      "_objc_msgSend$contents"
    cbz     x0, Lctx_cfg_fail
    ldp     w1, w2, [sp, #24]
    stp     w1, w2, [x0]
    mov     w0, #1
    b       Lctx_cfg_ret
Lctx_cfg_fail:
    mov     w0, #0
Lctx_cfg_ret:
    ldp     x29, x30, [sp], #32
    ret
FUNC_END(nano_build_gpu_context)
