#include "../asm_macros.h"

// ARM64 ASM port of buildScreen(Ref output, Ref cfg) from src/metal/nano.m:862-901
// (non-NANO_HEAD6_COMPARE path). Reuses _nano_buffer and _nano_push from nano_graph.S.
//
// NanoScreen (264 bytes):
//   +0   id<MTLDevice> device
//   +8   Graph *graphs[4]   { headPack, screen, screen4, maskScreen }
//   +40  Ref *exports[3]    { &margin, &ballots, &oracle }
//   +64  id kernels[12]     { head_pack, head_screen, head_screen4, cut, merge, head_exact,
//                             h6_pack, h6_one, h6_four, head_mask, bf_mv, bf_verify }
//   +160 Ref inputs[4]      { output, cfg, hidden, logits }
//   +256 unsigned flags     bit0=head6, bit1=exactCut, bit2=masked, bit3=checkHead
//
// Returns:
//   0  ok
//  -1  allocation failure (_nano_buffer returned nil)
//  -2  graph push / capacity overflow
//  -3  missing (nil) required kernel

.equ SCR_Q,      0
.equ SCR_BOUNDS, 24
.equ SCR_CUT,    48
.equ SCR_SIX,    72
.equ SCR_SCALES, 96
.equ SCR_ARGS,   120

FUNC_START(nano_build_screen)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #304

    mov     x19, x0                 // const NanoScreen *s
    ldr     x20, [x19]              // device
    ldp     x21, x22, [x19, #8]     // headPack, screen
    ldp     x23, x24, [x19, #24]    // screen4, maskScreen
    ldr     w25, [x19, #256]        // flags

    // qrows = (flags & 1) ? 65536 : 262144
    mov     w8, #262144
    mov     w9, #65536
    tst     w25, #1
    csel    w26, w9, w8, ne         // w26 = qrows

    // exactCut = (flags & 1) && (flags & 2)
    and     w8, w25, #3
    cmp     w8, #3
    cset    w27, eq                 // w27 = exactCut

    // q = buf(qrows * 768)
    mov     x8, #768
    mul     x1, x26, x8
    add     x8, sp, #SCR_Q
    bl      Lscr_buf
    cbz     w0, Lscr_err_alloc

    // bounds = buf(262144 * 2) = buf(524288)
    mov     x1, #524288
    add     x8, sp, #SCR_BOUNDS
    bl      Lscr_buf
    cbz     w0, Lscr_err_alloc

    // cut = buf(514 * 4) = buf(2056)
    mov     x1, #2056
    add     x8, sp, #SCR_CUT
    bl      Lscr_buf
    cbz     w0, Lscr_err_alloc

    // *margin = buf(2)
    mov     x1, #2
    ldr     x8, [x19, #40]          // exports[0] = &margin
    bl      Lscr_buf
    cbz     w0, Lscr_err_alloc

    // push(headPack, head_pack, qrows*32, 128, {output, q, bounds}, 3)
    add     x0, sp, #SCR_ARGS
    add     x1, x19, #160           // output
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 24)
    add     x1, sp, #SCR_Q
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 48)
    add     x1, sp, #SCR_BOUNDS
    bl      Lscr_copy_ref
    mov     x0, x21
    ldr     x1, [x19, #64]          // kernels[0] = head_pack
    lsl     w2, w26, #5             // qrows * 32
    mov     w3, #128
    mov     w5, #3
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

    // args = {q, bounds, hidden, logits} for head_screen & head_screen4
    add     x0, sp, #SCR_ARGS
    add     x1, sp, #SCR_Q
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 24)
    add     x1, sp, #SCR_BOUNDS
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 48)
    add     x1, x19, #208           // hidden
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 72)
    add     x1, x19, #232           // logits
    bl      Lscr_copy_ref

    // push(screen, head_screen, qrows*32, 128, args, 4)
    mov     x0, x22
    ldr     x1, [x19, #72]          // kernels[1] = head_screen
    lsl     w2, w26, #5
    mov     w3, #128
    mov     w5, #4
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

    // push(screen4, head_screen4, qrows*32, 128, args, 4)
    mov     x0, x23
    ldr     x1, [x19, #80]          // kernels[2] = head_screen4
    lsl     w2, w26, #5
    mov     w3, #128
    mov     w5, #4
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

    // if (qrows < 262144) { ... }
    tbz     w25, #0, Lscr_cut

    // rows = 196608; six = buf(rows*576), scales = buf(rows*6)
    mov     w28, #196608
    mov     x8, #576
    mul     x1, x28, x8
    add     x8, sp, #SCR_SIX
    bl      Lscr_buf
    cbz     w0, Lscr_err_alloc

    mov     x8, #6
    mul     x1, x28, x8
    add     x8, sp, #SCR_SCALES
    bl      Lscr_buf
    cbz     w0, Lscr_err_alloc

    // push(headPack, h6_pack, rows*32, 128, {output, six, bounds, scales}, 4)
    add     x0, sp, #SCR_ARGS
    add     x1, x19, #160           // output
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 24)
    add     x1, sp, #SCR_SIX
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 48)
    add     x1, sp, #SCR_BOUNDS
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 72)
    add     x1, sp, #SCR_SCALES
    bl      Lscr_copy_ref
    mov     x0, x21
    ldr     x1, [x19, #112]         // kernels[6] = h6_pack
    lsl     w2, w28, #5             // rows * 32
    mov     w3, #128
    mov     w5, #4
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

    // args = {six, scales, hidden, logits} for h6_one & h6_four
    add     x0, sp, #SCR_ARGS
    add     x1, sp, #SCR_SIX
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 24)
    add     x1, sp, #SCR_SCALES
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 48)
    add     x1, x19, #208           // hidden
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 72)
    add     x1, x19, #232           // logits
    bl      Lscr_copy_ref

    // push(screen, h6_one, rows*32, 128, args, 4); step->parallel = 1
    mov     x0, x22
    ldr     x1, [x19, #120]         // kernels[7] = h6_one
    lsl     w2, w28, #5
    mov     w3, #128
    mov     w5, #4
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret
    mov     w8, #1
    strb    w8, [x1, #29]           // parallel = 1 (x1 holds pushed Step* from Lscr_push)

    // push(screen4, h6_four, rows*32, 128, args, 4); step->parallel = 1
    mov     x0, x23
    ldr     x1, [x19, #128]         // kernels[8] = h6_four
    lsl     w2, w28, #5
    mov     w3, #128
    mov     w5, #4
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret
    mov     w8, #1
    strb    w8, [x1, #29]           // parallel = 1

Lscr_cut:
    // push(screen, cut_kernel, 65536, 256, {logits, bounds, hidden, *margin, cut}, 5)
    add     x0, sp, #SCR_ARGS
    add     x1, x19, #232           // logits
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 24)
    add     x1, sp, #SCR_BOUNDS
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 48)
    add     x1, x19, #208           // hidden
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 72)
    ldr     x1, [x19, #40]          // &margin
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 96)
    add     x1, sp, #SCR_CUT
    bl      Lscr_copy_ref
    mov     x0, x22
    ldr     x1, [x19, #88]          // kernels[3] = head_cut / h6_cut
    mov     w2, #65536
    mov     w3, #256
    mov     w5, #5
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

    // push(screen, merge_kernel, 256, 256, {cut, output, hidden, *margin}, exactCut ? 4 : 1)
    add     x0, sp, #SCR_ARGS
    add     x1, sp, #SCR_CUT
    bl      Lscr_copy_ref
    cbz     w27, Lscr_merge_push
    add     x0, sp, #(SCR_ARGS + 24)
    add     x1, x19, #160           // output
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 48)
    add     x1, x19, #208           // hidden
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 72)
    ldr     x1, [x19, #40]          // &margin
    bl      Lscr_copy_ref
Lscr_merge_push:
    mov     x0, x22
    ldr     x1, [x19, #96]          // kernels[4] = head_merge / h6_merge
    mov     w2, #256
    mov     w3, #256
    mov     w8, #1
    mov     w9, #4
    cmp     w27, #0
    csel    w5, w9, w8, ne
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

    // args[0..5] = {cfg, output, hidden, logits, bounds, cut} for head_exact (and head_mask!)
    add     x0, sp, #SCR_ARGS
    add     x1, x19, #184           // cfg
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 24)
    add     x1, x19, #160           // output
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 48)
    add     x1, x19, #208           // hidden
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 72)
    add     x1, x19, #232           // logits
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 96)
    add     x1, sp, #SCR_BOUNDS
    bl      Lscr_copy_ref
    add     x0, sp, #(SCR_ARGS + 120)
    add     x1, sp, #SCR_CUT
    bl      Lscr_copy_ref

    // push(screen, head_exact, 262144, 128, args, 6)
    mov     x0, x22
    ldr     x1, [x19, #104]         // kernels[5] = head_exact
    mov     w2, #262144
    mov     w3, #128
    mov     w5, #6
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

    // if (masked): *ballots = buf(8192); copy screen[0..n-2] -> maskScreen; push head_mask (7 args)
    tbz     w25, #2, Lscr_mirror4

    mov     x1, #8192
    ldr     x8, [x19, #48]          // exports[1] = &ballots
    bl      Lscr_buf
    cbz     w0, Lscr_err_alloc

    // maskScreen->n = screen->n - 1; copy steps[0 .. screen->n - 2]
    add     x8, x22, #0x70, lsl #12
    ldr     w9, [x8]                // screen->n (>= 4)
    sub     w9, w9, #1
    add     x10, x24, #0x70, lsl #12
    str     w9, [x10]               // maskScreen->n = screen->n - 1
    mov     x11, x22                // src = screen->steps
    mov     x12, x24                // dst = maskScreen->steps
    cbz     w9, Lscr_mask_push
Lscr_mask_copy:
    .irp offset,0,32,64,96,128,160,192
    ldp     q0, q1, [x11, #\offset]
    stp     q0, q1, [x12, #\offset]
    .endr
    add     x11, x11, #224
    add     x12, x12, #224
    subs    w9, w9, #1
    b.ne    Lscr_mask_copy

Lscr_mask_push:
    // args[0..5] already hold {cfg, output, hidden, logits, bounds, cut}; append args[6] = *ballots
    add     x0, sp, #(SCR_ARGS + 144)
    ldr     x1, [x19, #48]          // &ballots
    bl      Lscr_copy_ref
    mov     x0, x24
    ldr     x1, [x19, #136]         // kernels[9] = head_mask
    mov     w2, #262144
    mov     w3, #128
    mov     w5, #7
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

Lscr_mirror4:
    // for (j = screen4->n; j < screen->n; j++) { screen4[j] = screen[j]; screen4[j].grid = ROWS(1); }
    // screen4->n = screen->n;
    add     x8, x22, #0x70, lsl #12
    ldr     w9, [x8]                // screen->n
    add     x10, x23, #0x70, lsl #12
    ldr     w11, [x10]              // j = screen4->n
    cmp     w9, #2048
    b.hi    Lscr_err_push
    cmp     w11, w9
    b.hs    Lscr_mirror_done
    mov     w12, #224
    umaddl  x13, w11, w12, x22      // src = &screen->steps[j]
    umaddl  x14, w11, w12, x23      // dst = &screen4->steps[j]
    mov     w15, #1                 // Grid::ROWS == 1
Lscr_mirror_loop:
    .irp offset,0,32,64,96,128,160,192
    ldp     q0, q1, [x13, #\offset]
    stp     q0, q1, [x14, #\offset]
    .endr
    str     w15, [x14, #24]         // grid = ROWS
    add     x13, x13, #224
    add     x14, x14, #224
    add     w11, w11, #1
    cmp     w11, w9
    b.lo    Lscr_mirror_loop
Lscr_mirror_done:
    str     w9, [x10]               // screen4->n = screen->n

    // if (checkHead): *oracle = buf(262144*4); push bf_mv on screen, bf_verify on screen4
    tbz     w25, #3, Lscr_ok

    mov     x1, #1048576            // 262144 * 4
    ldr     x8, [x19, #56]          // exports[2] = &oracle
    bl      Lscr_buf
    cbz     w0, Lscr_err_alloc

    // args[0..3] = {cfg, output, hidden, *oracle} (args[0..2] already hold cfg, output, hidden!)
    add     x0, sp, #(SCR_ARGS + 72)
    ldr     x1, [x19, #56]          // &oracle
    bl      Lscr_copy_ref

    mov     x0, x22
    ldr     x1, [x19, #144]         // kernels[10] = bf_mv
    mov     w2, #8388608            // 262144 * 32
    mov     w3, #128
    mov     w5, #4
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

    mov     x0, x23
    ldr     x1, [x19, #152]         // kernels[11] = bf_verify
    mov     w2, #8388608            // 262144 * 32
    mov     w3, #128
    mov     w5, #4
    bl      Lscr_push
    cmp     w0, #0
    b.lt    Lscr_ret

Lscr_ok:
    mov     w0, #0
    b       Lscr_ret
Lscr_err_alloc:
    mov     w0, #-1
    b       Lscr_ret
Lscr_err_push:
    mov     w0, #-2

Lscr_ret:
    mov     sp, x29
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #96
    ret

// Helper: copy 24-byte Ref from x1 to x0 (leaf).
Lscr_copy_ref:
    ldp     x8, x9, [x1]
    ldr     x10, [x1, #16]
    stp     x8, x9, [x0]
    str     x10, [x0, #16]
    ret

// Helper: allocate x1 words via _nano_buffer into Ref *x8 (uses x20=device).
// Returns w0=1 on success, 0 on nil buffer.
Lscr_buf:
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

// Helper: validate kernel x1 != NULL, call _nano_push(x0, x1, w2, w3, sp+SCR_ARGS, w5, 0),
// clear category, return w0=0 (with x1=Step*), or w0=-3 (nil kernel), or w0=-2 (push fail).
Lscr_push:
    cbz     x1, Lscr_p_nokern
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    add     x4, sp, #(SCR_ARGS + 16)
    mov     w6, #0
    bl      _nano_push
    cbz     x0, Lscr_p_fail
    str     wzr, [x0, #8]           // category = 0
    mov     x1, x0                  // return Step* in x1
    mov     w0, #0
    ldp     x29, x30, [sp], #16
    ret
Lscr_p_fail:
    mov     w0, #-2
    ldp     x29, x30, [sp], #16
    ret
Lscr_p_nokern:
    mov     w0, #-3
    ret
FUNC_END(nano_build_screen)
