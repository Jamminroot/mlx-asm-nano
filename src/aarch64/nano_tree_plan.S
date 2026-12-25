#include "../asm_macros.h"

// ARM64 ASM port of buildTree() + treeCache(taps, 7680, 0) + nstates loop from
// src/metal/nano.m:312-339 (NANO_LIVE / NANO_PREFETCH stay in C glue).
// Reuses _nano_buffer and _nano_push from src/aarch64/nano_graph.S.
//
// NanoTreePlan (336 bytes):
//   +0   id<MTLDevice> device
//   +8   Graph *graphs[6]    { expandTree, drawTree, drawSingle, drawCopy, commitTree, advanceTree }
//   +56  id kernels[9]       { tree_ranges, tree_merge, tree_expand,
//                              tree_peaks, tree_sample, tree_accept,
//                              tree_cache, tree_state, tree_advance }
//   +128 Ref inputs[8]       { proposals, selector, predBook, succBook,
//                              params, treeCtl, logits, taps }
//   +320 const id *states
//   +328 unsigned nstates
//
// Returns:
//   0  ok
//  -1  allocation / contents failure
//  -2  graph push / capacity / thread alignment failure
//  -3  nil kernel or nil state buffer

.equ TP_LISTS, 0
.equ TP_TOP,   24
.equ TP_PEAKS, 48
.equ TP_PICKS, 72
.equ TP_ARGS,  96     // 7 * 24 = 168 bytes -> [96..263]

FUNC_START(nano_build_tree)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #272

    mov     x19, x0                 // const NanoTreePlan *p
    ldr     x20, [x19]              // device
    ldp     x21, x22, [x19, #8]     // expandTree, drawTree
    ldp     x23, x24, [x19, #24]    // drawSingle, drawCopy
    ldp     x25, x26, [x19, #40]    // commitTree, advanceTree

    // Allocate scratch buffers in exact C order:
    //   lists = buf(3*256*32 = 24576), top = buf(96), peaks = buf(4096), picks = buf(8*262144 = 2097152)
    mov     x1, #24576
    add     x8, sp, #TP_LISTS
    bl      Ltp_buf
    cbz     w0, Ltp_err_alloc

    mov     x1, #96
    add     x8, sp, #TP_TOP
    bl      Ltp_buf
    cbz     w0, Ltp_err_alloc

    mov     x1, #4096
    add     x8, sp, #TP_PEAKS
    bl      Ltp_buf
    cbz     w0, Ltp_err_alloc

    mov     x1, #2097152
    add     x8, sp, #TP_PICKS
    bl      Ltp_buf
    cbz     w0, Ltp_err_alloc

    // push(expandTree, tree_ranges, 24576, 128, {proposals, lists}, 2)
    add     x0, sp, #TP_ARGS
    add     x1, x19, #128           // proposals
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 24)
    add     x1, sp, #TP_LISTS
    bl      Ltp_copy_ref
    mov     x0, x21
    ldr     x1, [x19, #56]          // tree_ranges
    mov     w2, #24576
    mov     w3, #128
    mov     w5, #2
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    // push(expandTree, tree_merge, 768, 256, {proposals, lists, top}, 3)
    // args[0..1] already hold {proposals, lists}
    add     x0, sp, #(TP_ARGS + 48)
    add     x1, sp, #TP_TOP
    bl      Ltp_copy_ref
    mov     x0, x21
    ldr     x1, [x19, #64]          // tree_merge
    mov     w2, #768
    mov     w3, #256
    mov     w5, #3
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    // push(expandTree, tree_expand, 32, 32, {proposals, selector, predBook, succBook, top, params, treeCtl}, 7)
    // args[0] already holds proposals
    add     x0, sp, #(TP_ARGS + 24)
    add     x1, x19, #152           // selector
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 48)
    add     x1, x19, #176           // predBook
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 72)
    add     x1, x19, #200           // succBook
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 96)
    add     x1, sp, #TP_TOP
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 120)
    add     x1, x19, #224           // params
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 144)
    add     x1, x19, #248           // treeCtl
    bl      Ltp_copy_ref
    mov     x0, x21
    ldr     x1, [x19, #72]          // tree_expand
    mov     w2, #32
    mov     w3, #32
    mov     w5, #7
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    // push(drawTree, tree_peaks, 262144, 256, {logits, peaks}, 2)
    add     x0, sp, #TP_ARGS
    add     x1, x19, #272           // logits
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 24)
    add     x1, sp, #TP_PEAKS
    bl      Ltp_copy_ref
    mov     x0, x22
    ldr     x1, [x19, #80]          // tree_peaks
    mov     w2, #262144
    mov     w3, #256
    mov     w5, #2
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    // push(drawTree, tree_sample, 1024, 256, {logits, peaks, params, treeCtl, picks}, 5)
    // args[0..1] already hold {logits, peaks}
    add     x0, sp, #(TP_ARGS + 48)
    add     x1, x19, #224           // params
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 72)
    add     x1, x19, #248           // treeCtl
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 96)
    add     x1, sp, #TP_PICKS
    bl      Ltp_copy_ref
    mov     x0, x22
    ldr     x1, [x19, #88]          // tree_sample
    mov     w2, #1024
    mov     w3, #256
    mov     w5, #5
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    // push(drawTree, tree_accept, 1, 1, {params, treeCtl}, 2)
    add     x0, sp, #TP_ARGS
    add     x1, x19, #224           // params
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 24)
    add     x1, x19, #248           // treeCtl
    bl      Ltp_copy_ref
    mov     x0, x22
    ldr     x1, [x19, #96]          // tree_accept
    mov     w2, #1
    mov     w3, #1
    mov     w5, #2
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    // Clone drawTree -> drawSingle and drawCopy, then patch threads[0..1]
    add     x8, x22, #0x70, lsl #12
    ldr     w9, [x8]                // n = drawTree->n
    cmp     w9, #2
    b.lo    Ltp_err_push
    cmp     w9, #2048
    b.hi    Ltp_err_push

    add     x10, x23, #0x70, lsl #12
    str     w9, [x10]               // drawSingle->n = n
    add     x10, x24, #0x70, lsl #12
    str     w9, [x10]               // drawCopy->n = n

    mov     x11, x22                // src = drawTree->steps
    mov     x12, x23                // dst1 = drawSingle->steps
    mov     x13, x24                // dst2 = drawCopy->steps
    mov     w14, w9
Ltp_clone_loop:
    .irp offset,0,32,64,96,128,160,192
    ldp     q0, q1, [x11, #\offset]
    stp     q0, q1, [x12, #\offset]
    stp     q0, q1, [x13, #\offset]
    .endr
    add     x11, x11, #224
    add     x12, x12, #224
    add     x13, x13, #224
    subs    w14, w14, #1
    b.ne    Ltp_clone_loop

    // drawSingle.steps[0].threads = 65536; drawSingle.steps[1].threads = 256;
    mov     w8, #65536
    str     w8, [x23, #12]
    mov     w8, #256
    str     w8, [x23, #236]         // 224 + 12

    // drawCopy.steps[0].threads = 524288 (8*65536); drawCopy.steps[1].threads = 2048 (8*256);
    mov     w8, #524288
    str     w8, [x24, #12]
    mov     w8, #2048
    str     w8, [x24, #236]

    // treeCache(taps, 7680, 0): push(commitTree, tree_cache, 7680, 256, {taps, params, treeCtl, dfConfig(7680,0)}, 4)
    add     x0, sp, #TP_ARGS
    add     x1, x19, #296           // taps
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 24)
    add     x1, x19, #224           // params
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 48)
    add     x1, x19, #248           // treeCtl
    bl      Ltp_copy_ref
    add     x8, sp, #(TP_ARGS + 72)
    mov     w1, #7680
    mov     w2, #0
    bl      Ltp_alloc_cfg
    cbz     w0, Ltp_err_alloc

    mov     x0, x25
    ldr     x1, [x19, #104]         // tree_cache
    mov     w2, #7680
    mov     w3, #256
    mov     w5, #4
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    // for (unsigned i = 0; i < nstates; i++)
    ldr     w27, [x19, #328]        // nstates
    cbz     w27, Ltp_advance
    ldr     x28, [x19, #320]        // states array
    cbz     x28, Ltp_err_null
    // args[1] = params, args[2] = treeCtl are ALREADY populated in TP_ARGS+24, TP_ARGS+48!
Ltp_state_loop:
    ldr     x21, [x28], #8          // x21 = states[i] (expandTree no longer needed)
    cbz     x21, Ltp_err_null
    mov     x0, x21
    bl      "_objc_msgSend$length"
    lsr     x22, x0, #7             // size = length / 8 / 16 (drawTree no longer needed)

    // args[0] = {states[i], 0, 0}
    stp     x21, xzr, [sp, #TP_ARGS]
    str     xzr, [sp, #(TP_ARGS + 16)]

    // args[3] = dfConfig(size, 0)
    add     x8, sp, #(TP_ARGS + 72)
    mov     w1, w22
    mov     w2, #0
    bl      Ltp_alloc_cfg
    cbz     w0, Ltp_err_alloc

    // push(commitTree, tree_state, size, 96, args, 4)
    mov     x0, x25
    ldr     x1, [x19, #112]         // tree_state
    mov     w2, w22
    mov     w3, #96
    mov     w5, #4
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    subs    w27, w27, #1
    b.ne    Ltp_state_loop

Ltp_advance:
    // push(advanceTree, tree_advance, 1, 1, {params, treeCtl}, 2)
    add     x0, sp, #TP_ARGS
    add     x1, x19, #224           // params
    bl      Ltp_copy_ref
    add     x0, sp, #(TP_ARGS + 24)
    add     x1, x19, #248           // treeCtl
    bl      Ltp_copy_ref
    mov     x0, x26
    ldr     x1, [x19, #120]         // tree_advance
    mov     w2, #1
    mov     w3, #1
    mov     w5, #2
    bl      Ltp_push
    cmp     w0, #0
    b.lt    Ltp_ret

    mov     w0, #0
    b       Ltp_ret

Ltp_err_alloc:
    mov     w0, #-1
    b       Ltp_ret
Ltp_err_push:
    mov     w0, #-2
    b       Ltp_ret
Ltp_err_null:
    mov     w0, #-3

Ltp_ret:
    mov     sp, x29
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// Leaf helper: copy 24-byte Ref from x1 to x0.
Ltp_copy_ref:
    ldp     x8, x9, [x1]
    ldr     x10, [x1, #16]
    stp     x8, x9, [x0]
    str     x10, [x0, #16]
    ret

// Helper: allocate x1 words via _nano_buffer into Ref *x8 (uses x20=device).
Ltp_buf:
    stp     x29, x30, [sp, #-32]!
    mov     x29, sp
    str     x8, [sp, #16]
    mov     x0, x20
    mov     w2, #0
    mov     x3, #0
    mov     x4, #0
    bl      _nano_buffer
    ldr     x8, [sp, #16]
    ldr     x9, [x8]
    cmp     x9, #0
    cset    w0, ne
    ldp     x29, x30, [sp], #32
    ret

// Helper: allocate 2-word config buffer via _nano_buffer into Ref *x8, write (w1, w2) to contents.
Ltp_alloc_cfg:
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
    cbz     x0, Ltp_cfg_fail
    bl      "_objc_msgSend$contents"
    cbz     x0, Ltp_cfg_fail
    ldp     w1, w2, [sp, #24]
    stp     w1, w2, [x0]
    mov     w0, #1
    b       Ltp_cfg_ret
Ltp_cfg_fail:
    mov     w0, #0
Ltp_cfg_ret:
    ldp     x29, x30, [sp], #32
    ret

// Helper: validate kernel x1 != nil, call _nano_push(x0, x1, w2, w3, sp+TP_ARGS, w5, 0),
// zero category, return w0=0 ok, -3 nil kernel, -2 push fail.
Ltp_push:
    cbz     x1, Ltp_p_nokern
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    add     x4, sp, #(TP_ARGS + 16)
    mov     w6, #0
    bl      _nano_push
    cbz     x0, Ltp_p_fail
    str     wzr, [x0, #8]           // category = 0
    mov     w0, #0
    ldp     x29, x30, [sp], #16
    ret
Ltp_p_fail:
    mov     w0, #-2
    ldp     x29, x30, [sp], #16
    ret
Ltp_p_nokern:
    mov     w0, #-3
    ret
FUNC_END(nano_build_tree)
