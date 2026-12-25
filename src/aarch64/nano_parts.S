#include "../asm_macros.h"
// Prompt parts sent by the server, replacing encode() over an NSArray.
// unsigned nano_parts(const TekTable *table, const uint8_t classes[0x110000],
//                     const uint8_t *src, size_t bytes, int32_t *ids, unsigned capacity)
// BOS, then records up to exactly src+bytes, unaligned and without padding:
//   LE u32 0x80000000|id           explicit token, id < 262144
//   LE u32 length, UTF-8 bytes     text, control tokens are not recognised
// Returns the number of ids, or 0 for a truncated record, bad id, invalid UTF-8
// (RFC 3629: no overlong forms, surrogates or values above 10FFFF), a failed
// allocation or too many ids; ids is then partly written, never past capacity.
// As in encode(), explicit ids can fill ids completely, text leaves one free,
// and any record, even an empty one, needs a free position. capacity <= 2^22.
//
// x19 table, x20 classes, x21 src, x22 end, x23 ids, w24 capacity, w25 count,
// x26 end of the current text.
FUNC_START(nano_parts)
    cbz     w5, Lparts_empty
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    add     x22, x2, x3
    mov     x23, x4
    mov     w24, w5
    mov     w25, #1
    str     w25, [x23]
Lparts_next:
    subs    x8, x22, x21
    b.eq    Lparts_done
    cmp     w25, w24
    b.hs    Lparts_fail
    subs    x8, x8, #4
    b.lo    Lparts_fail
    ldr     w9, [x21], #4
    tbnz    w9, #31, Lparts_id
    cbz     w9, Lparts_next
    cmp     x9, x8
    b.hi    Lparts_fail
    add     x26, x21, x9

    // Validate [x21,x26). Never reads past x26.
    mov     x10, x21
    mov     w3, #0xc0c0c0c0
    mov     w4, #0x80808080
    mov     w5, #0x8080
    movk    w5, #0xf090, lsl #16    // F0 90 80 80 = U+10000
    mov     w6, #0xbfbf
    movk    w6, #0xf48f, lsl #16    // F4 8F BF BF = U+10FFFF
Lutf_ascii:
    sub     x11, x26, x10
    cmp     x11, #16
    b.lo    Lutf_byte
    ldr     q0, [x10]
    umaxv   b0, v0.16b
    fmov    w12, s0
    tbnz    w12, #7, Lutf_byte
    add     x10, x10, #16
    b       Lutf_ascii
Lutf_byte:
    cmp     x10, x26
    b.eq    Lutf_valid
    ldrb    w12, [x10], #1
    tbnz    w12, #7, Lutf_multi
    tst     x10, #15                // retry vectors at aligned positions
    b.ne    Lutf_byte
    b       Lutf_ascii
Lutf_multi:
    sub     x11, x26, x10           // bytes after the lead
    cmp     w12, #0xc2
    b.lo    Lparts_fail
    cmp     w12, #0xe0
    b.hs    Lutf_three
    cbz     x11, Lparts_fail
    ldrb    w13, [x10], #1
    and     w13, w13, #0xc0
    cmp     w13, #0x80
    b.ne    Lparts_fail
    b       Lutf_byte
Lutf_three:
    cmp     w12, #0xf0
    b.hs    Lutf_four
    cmp     x11, #2
    b.lo    Lparts_fail
    ldrh    w13, [x10], #2
    and     w14, w13, w3, lsr #16
    cmp     w14, w4, lsr #16
    b.ne    Lparts_fail
    bfi     w13, w12, #8, #8        // lead, first continuation
    ubfx    w13, w13, #5, #11
    cmp     w13, #0x704             // E0 80..9F: overlong
    b.eq    Lparts_fail
    cmp     w13, #0x76d             // ED A0..BF: surrogate
    b.eq    Lparts_fail
    b       Lutf_byte
Lutf_four:
    cmp     x11, #3
    b.lo    Lparts_fail
    ldur    w13, [x10, #-1]
    add     x10, x10, #3
    rev     w13, w13
    eor     w14, w13, w4
    and     w14, w14, w3
    tst     w14, #0xffffff
    b.ne    Lparts_fail
    cmp     w13, w5
    b.lo    Lparts_fail
    cmp     w13, w6
    b.ls    Lutf_byte
    b       Lparts_fail
Lutf_valid:
    mov     x0, x19
    mov     x1, x21
    mov     w2, w9
    add     x3, x23, x25, lsl #2
    sub     w4, w24, w25
    sub     w4, w4, #1
    mov     x5, x20
    mov     x21, x26
    bl      _tek_encode
    cbz     w0, Lparts_fail
    add     w25, w25, w0
    b       Lparts_next
Lparts_id:
    and     w9, w9, #0x7fffffff
    lsr     w8, w9, #18
    cbnz    w8, Lparts_fail
    str     w9, [x23, x25, lsl #2]
    add     w25, w25, #1
    b       Lparts_next
Lparts_fail:
    mov     w25, #0
Lparts_done:
    mov     w0, w25
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x29, x30, [sp], #80
    ret
Lparts_empty:
    mov     w0, #0
    ret
FUNC_END(nano_parts)
