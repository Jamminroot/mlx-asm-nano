#include "../asm_macros.h"

// size_t nano_tensor_name(const char *name, int layer, char *dst, size_t capacity)
// Exact ARM64 ASM replacement for lookup() key formatting in src/metal/nano.m:181-182:
//   if (layer < 0) snprintf(dst, capacity, "%s.weight", name);
//   else snprintf(dst, capacity, "blk.%d.%s%s", layer, name, strstr(name, ".bias") ? "" : ".weight");
//
// Returns full untruncated length (excluding NUL), matching snprintf().
// Writes at most capacity-1 content bytes plus NUL when capacity > 0; touches nothing when capacity == 0.
// Pure leaf: 0 stack, 0 callee-saved registers, 0 .rodata, 0 external calls.
// Never reads past name's NUL byte or writes outside dst[0..capacity-1].
FUNC_START(nano_tensor_name)
    mov     x5, #0                  // full_len = 0
    mov     w4, #0                  // has_bias = 0
    mov     x6, #0                  // limit = capacity ? capacity - 1 : 0
    cbz     x3, Ltn_lim_done
    sub     x6, x3, #1
Ltn_lim_done:
    tbnz    w1, #31, Ltn_neg_layer  // signed layer < 0?

    // layer >= 0: emit "blk." + decimal(layer) + "." and enable ".bias" scan.
    mov     w7, #1                  // check_bias = 1
    movz    w15, #0x6c62            // 'b', 'l'
    movk    w15, #0x2e6b, lsl #16   // 'k', '.'
Ltn_emit_blk:
    cmp     x5, x6
    b.hs    1f
    strb    w15, [x2, x5]
1:
    add     x5, x5, #1
    lsr     w15, w15, #8
    cbnz    w15, Ltn_emit_blk

    // Pack reversed decimal digits of layer (0..2147483647 -> <=10 nibbles = 40 bits) in x13.
    mov     x13, #0
    mov     w14, #0
    mov     w10, #10
Ltn_digit_push:
    udiv    w9, w1, w10
    msub    w11, w9, w10, w1        // digit = w1 % 10 (0..9)
    lsl     x13, x13, #4
    orr     x13, x13, x11
    add     w14, w14, #1
    mov     w1, w9
    cbnz    w1, Ltn_digit_push

Ltn_digit_pop:
    and     w11, w13, #15
    add     w11, w11, #'0'
    cmp     x5, x6
    b.hs    1f
    strb    w11, [x2, x5]
1:
    add     x5, x5, #1
    lsr     x13, x13, #4
    subs    w14, w14, #1
    b.ne    Ltn_digit_pop

    // Emit '.' separator after layer number.
    mov     w9, #'.'
    cmp     x5, x6
    b.hs    1f
    strb    w9, [x2, x5]
1:
    add     x5, x5, #1
    b       Ltn_name_loop

Ltn_neg_layer:
    // layer < 0: never checks ".bias"; always appends ".weight".
    mov     w7, #0

Ltn_name_loop:
    ldrb    w8, [x0], #1
    cbz     w8, Ltn_name_done
    cmp     x5, x6
    b.hs    1f
    strb    w8, [x2, x5]
1:
    add     x5, x5, #1
    cbz     w7, Ltn_name_loop
    cmp     w8, #'.'
    b.ne    Ltn_name_loop

    // Short-circuit check for "bias" immediately after '.'; never reads past NUL.
    ldrb    w9, [x0]
    cmp     w9, #'b'
    b.ne    Ltn_name_loop
    ldrb    w9, [x0, #1]
    cmp     w9, #'i'
    b.ne    Ltn_name_loop
    ldrb    w9, [x0, #2]
    cmp     w9, #'a'
    b.ne    Ltn_name_loop
    ldrb    w9, [x0, #3]
    cmp     w9, #'s'
    b.ne    Ltn_name_loop
    mov     w4, #1                  // has_bias = 1
    mov     w7, #0                  // stop scanning
    b       Ltn_name_loop

Ltn_name_done:
    cbnz    w4, Ltn_finish

    // Append ".weight" (7 bytes, little-endian 0x007468676965772e).
    movz    x15, #0x772e            // '.', 'w'
    movk    x15, #0x6965, lsl #16   // 'e', 'i'
    movk    x15, #0x6867, lsl #32   // 'g', 'h'
    movk    x15, #0x0074, lsl #48   // 't', '\0'
Ltn_emit_weight:
    cmp     x5, x6
    b.hs    1f
    strb    w15, [x2, x5]
1:
    add     x5, x5, #1
    lsr     x15, x15, #8
    cbnz    x15, Ltn_emit_weight

Ltn_finish:
    cbz     x3, Ltn_ret
    cmp     x5, x6
    csel    x7, x5, x6, lo
    strb    wzr, [x2, x7]

Ltn_ret:
    mov     x0, x5
    ret
FUNC_END(nano_tensor_name)
