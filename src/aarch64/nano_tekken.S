#include "../asm_macros.h"

// Classify valid UTF-8 supplied by NSString. One byte per scalar, plus a
// sentinel. The parallel offset array keeps BPE on the original bytes.
// unsigned tek_classes(bytes, length, lut, classes, offsets)
FUNC_START(tek_classes)
    mov     w5, #0
    mov     w6, #0
Lclass_next:
    str     w5, [x4, x6, lsl #2]
    cmp     w5, w1
    b.hs    Lclass_done
    ldrb    w7, [x0, x5]
    add     w5, w5, #1
    tbz     w7, #7, Lclass_store
    cmp     w7, #0xe0
    b.lo    Lclass_two
    cmp     w7, #0xf0
    b.lo    Lclass_three
    and     w7, w7, #7
    ldrb    w8, [x0, x5]
    add     w5, w5, #1
    and     w8, w8, #63
    orr     w7, w8, w7, lsl #6
    b       Lclass_mid
Lclass_three:
    and     w7, w7, #15
Lclass_mid:
    ldrb    w8, [x0, x5]
    add     w5, w5, #1
    and     w8, w8, #63
    orr     w7, w8, w7, lsl #6
    b       Lclass_last
Lclass_two:
    and     w7, w7, #31
Lclass_last:
    ldrb    w8, [x0, x5]
    add     w5, w5, #1
    and     w8, w8, #63
    orr     w7, w8, w7, lsl #6
Lclass_store:
    ldrb    w7, [x2, x7]
    strb    w7, [x3, x6]
    add     w6, w6, #1
    b       Lclass_next
Lclass_done:
    mov     w7, #255
    strb    w7, [x3, x6]
    mov     w0, w6
    ret
FUNC_END(tek_classes)

// Tekken num3. 0/1 ASCII upper/lower, 2 other letter, 3 mark,
// 4 number, 5 other whitespace, 6 space, 7 CR/LF, 8 punctuation.
// unsigned tek_split(classes, exclusive_scalar_ends)
FUNC_START(tek_split)
    mov     w2, #0
    mov     w3, #0
Lsplit:
    ldrb    w4, [x0, x2]
    cmp     w4, #255
    b.eq    Lsplit_done
    mov     w5, w2
    cmp     w4, #3
    b.lo    Lword
    cmp     w4, #4
    b.eq    Lnumber
    cmp     w4, #7
    b.eq    Lspace
    // Optional single non-letter prefix, excluding numbers and CR/LF.
    add     w5, w2, #1
    ldrb    w6, [x0, x5]
    cmp     w6, #3
    b.ls    Lword
    cmp     w4, #3
    b.eq    Lemit
    cmp     w4, #8
    b.hs    Lpunct
    cmp     w4, #6
    b.ne    Lspace
    sub     w6, w6, #8
    cmp     w6, #1
    b.hi    Lspace
Lpunct:
    ldrb    w6, [x0, x5]
    cmp     w6, #3
    b.eq    Lpunct_advance
    sub     w7, w6, #8
    cmp     w7, #1
    b.hi    Lpunct_tail
Lpunct_advance:
    add     w5, w5, #1
    b       Lpunct
Lpunct_tail:
    // Slash has class 9: it is punctuation AND allowed after newlines.
    cmp     w6, #7
    b.ne    Lemit
Ltail:
    add     w5, w5, #1
    ldrb    w6, [x0, x5]
    cmp     w6, #7
    b.eq    Ltail
    cmp     w6, #9
    b.eq    Ltail
    b       Lemit
Lword:
    // Greedy [LM except a-z]* followed by [LM except A-Z]+.
    // If no lowercase follows, backtrack to the last uncased scalar.
    // An all-uppercase word matches the second alternative.
    // A leading mark can backtrack out of the optional prefix and
    // satisfy the first alternative on its own before an uppercase run.
    cmp     w4, #3
    csel    w7, w5, wzr, eq
Lupper:
    ldrb    w6, [x0, x5]
    cmp     w6, #1
    b.eq    Llower
    cmp     w6, #3
    b.hi    Lword_end
    add     w5, w5, #1
    cmp     w6, #0
    csel    w7, w5, w7, ne
    b       Lupper
Lword_end:
    cmp     w7, #0
    csel    w5, w7, w5, ne
    b       Lemit
Llower:
    add     w5, w5, #1
    ldrb    w6, [x0, x5]
    sub     w6, w6, #1
    cmp     w6, #2
    b.ls    Llower
    b       Lemit
Lspace:
    mov     w5, w2
    mov     w7, #0
Lspaces:
    ldrb    w6, [x0, x5]
    sub     w8, w6, #5
    cmp     w8, #2
    b.hi    Lspaces_end
    add     w5, w5, #1
    cmp     w6, #7
    csel    w7, w5, w7, eq
    b       Lspaces
Lspaces_end:
    cbz     w7, Lno_newline
    mov     w5, w7
    b       Lemit
Lno_newline:
    cmp     w6, #255
    b.eq    Lemit
    sub     w7, w5, #1
    cmp     w7, w2
    csel    w5, w7, w5, hi
    b       Lemit
Lnumber:
    add     w5, w5, #1
    ldrb    w6, [x0, x5]
    cmp     w6, #4
    b.eq    Lnumber
    // Group from the right in a single pass, including non-ASCII digits.
    sub     w6, w5, w2
    sub     w6, w6, #1
    mov     w7, #3
    udiv    w6, w6, w7
    msub    w2, w6, w7, w5
Ldigits:
    str     w2, [x1, x3, lsl #2]
    add     w3, w3, #1
    cmp     w2, w5
    b.eq    Lsplit
    add     w2, w2, #3
    b       Ldigits
Lemit:
    str     w5, [x1, x3, lsl #2]
    add     w3, w3, #1
    mov     w2, w5
    b       Lsplit
Lsplit_done:
    mov     w0, w3
    ret
FUNC_END(tek_split)

// Raw bytes are both the lookup key and the decoder output. CRC is only
// a table index; collisions always compare the complete string.
// tek_lookup(table, bytes, length, split): split=0 returns token (0 miss),
// otherwise returns the GGUF pair rank (UINT_MAX miss). Null table: hash.
FUNC_START(tek_lookup)
    mov     w4, w2
    mov     x5, x1
    mov     w6, w2
    cmp     w2, #1024
    b.hi    Lmiss
Lhash:
    cmp     w6, #8
    b.lo    Lhash_tail
    ldr     x7, [x5], #8
    crc32cx w4, w4, x7
    sub     w6, w6, #8
    b       Lhash
Lhash_tail:
    tbz     w6, #2, Lhash_two
    ldr     w7, [x5], #4
    crc32cw w4, w4, w7
Lhash_two:
    tbz     w6, #1, Lhash_one
    ldrh    w7, [x5], #2
    crc32ch w4, w4, w7
Lhash_one:
    tbz     w6, #0, Lslot
    ldrb    w7, [x5]
    crc32cb w4, w4, w7
Lslot:
    and     w4, w4, #0x7ffff
    cbz     x0, Lhash_result
    ldp     x5, x6, [x0]
    ldr     x7, [x0, #16]
Lprobe_slot:
    ldr     w8, [x7, x4, lsl #2]
    cbz     w8, Lmiss
    add     x9, x6, x8, lsl #2
    ldp     w10, w11, [x9]
    sub     w11, w11, w10
    cmp     w11, w2
    b.ne    Lcollision
    add     x9, x5, x10
    mov     x12, x1
Lcompare:
    cmp     w11, #8
    b.lo    Lcompare_tail
    ldr     x13, [x9], #8
    ldr     x14, [x12], #8
    cmp     x13, x14
    b.ne    Lcollision
    sub     w11, w11, #8
    b       Lcompare
Lcompare_tail:
    cbz     w11, Lmatch
    ldrb    w13, [x9], #1
    ldrb    w14, [x12], #1
    cmp     w13, w14
    b.ne    Lcollision
    sub     w11, w11, #1
    b       Lcompare_tail
Lcollision:
    add     w4, w4, #1
    and     w4, w4, #0x7ffff
    b       Lprobe_slot
Lmatch:
    cbz     w3, Ltoken
    ldp     x9, x10, [x0, #24]
    add     x9, x9, x8, lsl #2
    ldp     w4, w5, [x9]
Lrank:
    cmp     w4, w5
    b.hs    Lmiss
    ldrh    w6, [x10, x4, lsl #1]
    cmp     w6, w3
    b.eq    Lhash_result
    add     w4, w4, #1
    b       Lrank
Ltoken:
    mov     w0, w8
    ret
Lhash_result:
    mov     w0, w4
    ret
Lmiss:
    cmp     w3, #0
    csetm   w0, ne
    ret
FUNC_END(tek_lookup)

// tek_small(table, bytes, n, out, capacity), n=2..32. Cache all live
// pair ranks on the stack. Only the two neighbours change on a merge.
FUNC_START(tek_small)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    sub     sp, sp, #272
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     x22, x3
    mov     w23, w4
    mov     x24, sp
    add     x25, sp, #144
    mov     w26, #0
Linit_off:
    str     w26, [x24, x26, lsl #2]
    add     w26, w26, #1
    cmp     w26, w21
    b.ls    Linit_off
    mov     w26, #0
    sub     w27, w21, #1
Lupdate:
    cmp     w26, w27
    b.hs    Lchoose
    add     x5, x24, x26, lsl #2
    ldp     w6, w3, [x5]
    ldr     w2, [x5, #8]
    sub     w3, w3, w6
    sub     w2, w2, w6
    add     x1, x20, x6
    mov     x0, x19
    bl      _tek_lookup
    str     w0, [x25, x26, lsl #2]
    add     w26, w26, #1
    b       Lupdate
Lchoose:
    mov     w5, #-1
    mov     w6, #0
    sub     w7, w21, #1
Lminimum:
    cmp     w6, w7
    b.hs    Lchosen
    ldr     w8, [x25, x6, lsl #2]
    cmp     w8, w5
    csel    w28, w6, w28, lo
    csel    w5, w8, w5, lo
    add     w6, w6, #1
    b       Lminimum
Lchosen:
    cmn     w5, #1
    b.eq    Loutput
    mov     w21, w7
    add     w6, w28, #1
Lshift:
    add     x7, x24, x6, lsl #2
    ldr     w8, [x7, #4]
    str     w8, [x7]
    cmp     w6, w21
    b.hs    Lneighbours
    add     w6, w6, #1
    cmp     w6, w21
    b.hs    Lshift
    ldr     w8, [x25, x6, lsl #2]
    sub     w9, w6, #1
    str     w8, [x25, x9, lsl #2]
    b       Lshift
Lneighbours:
    subs    w26, w28, #1
    csel    w26, w26, wzr, hs
    add     w27, w28, #1
    sub     w8, w21, #1
    cmp     w27, w8
    csel    w27, w27, w8, lo
    b       Lupdate
Loutput:
    cmp     w21, w23
    b.hi    Loverflow
    mov     w26, #0
Lwrite_token:
    add     x5, x24, x26, lsl #2
    ldp     w6, w2, [x5]
    sub     w2, w2, w6
    mov     x0, x19
    add     x1, x20, x6
    mov     w3, #0
    bl      _tek_lookup
    cbz     w0, Loverflow
    str     w0, [x22, x26, lsl #2]
    add     w26, w26, #1
    cmp     w26, w21
    b.lo    Lwrite_token
    mov     w0, w21
    b       Lsmall_done
Loverflow:
    mov     w0, #0
Lsmall_done:
    add     sp, sp, #272
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret
FUNC_END(tek_small)

// Encode a token's raw bytes directly into the worker's JSON wire format.
// Output holds 4*ceil(n/3)+1 bytes. No allocation or NSString conversion.
FUNC_START(tek_base64)
Lframe_base64: // local entry: only x0..x5 are clobbered
    adrp    x3, Lb64_table@PAGE
    add     x3, x3, Lb64_table@PAGEOFF
Lbase_next:
    cbz     w1, Lbase_done
    ldrb    w4, [x0], #1
    lsr     w5, w4, #2
    ldrb    w5, [x3, x5]
    strb    w5, [x2], #1
    ubfiz   w4, w4, #4, #2
    subs    w1, w1, #1
    b.eq    Lbase_one
    ldrb    w5, [x0], #1
    orr     w4, w4, w5, lsr #4
    ldrb    w4, [x3, x4]
    strb    w4, [x2], #1
    ubfiz   w4, w5, #2, #4
    subs    w1, w1, #1
    b.eq    Lbase_two
    ldrb    w5, [x0], #1
    orr     w4, w4, w5, lsr #6
    and     w5, w5, #63
    ldrb    w4, [x3, x4]
    ldrb    w5, [x3, x5]
    strb    w4, [x2], #1
    strb    w5, [x2], #1
    sub     w1, w1, #1
    b       Lbase_next
Lbase_one:
    ldrb    w4, [x3, x4]
    strb    w4, [x2], #1
    mov     w4, #61
    strb    w4, [x2], #1
    b       Lbase_pad
Lbase_two:
    ldrb    w4, [x3, x4]
    strb    w4, [x2], #1
    mov     w4, #61
Lbase_pad:
    strb    w4, [x2], #1
Lbase_done:
    strb    wzr, [x2]
    mov     x0, x2
    ret
FUNC_END(tek_base64)

// char *tek_frame(const TekTable *table, unsigned id, char *dst)
// Return the next free byte, so verified rows can share one pipe write.
// 6 + 6 + 10 + 1368 + 3 = 1393 bytes at most.
FUNC_START(tek_frame)
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x14, x0
    mov     w16, #1
    b       Lframe_emit
FUNC_END(tek_frame)

// char *tek_frames(table, rows, dst, count, eos). Keep loop state across
// the local base64 routine. Token IDs fit in six decimal digits.
FUNC_START(tek_frames)
    stp     x29, x30, [sp, #-16]!
    mov     x29, sp
    mov     x14, x0
    mov     x15, x1
    mov     w16, w3
    mov     w17, w4
    cbz     w16, Lframes_done
Lframes_next:
    ldr     w1, [x15], #4
    cmp     w1, w17
    b.eq    Lframes_skip
Lframe_emit:
    ldp     x3, x4, [x14]
    add     x4, x4, w1, uxtw #2
    ldp     w5, w6, [x4]
    add     x0, x3, x5
    mov     w7, w1
    sub     w1, w6, w5
    adrp    x8, Lframe_text@PAGE
    add     x8, x8, Lframe_text@PAGEOFF
    ldr     x9, [x8]
    str     x9, [x2], #6
    mov     x10, #0
    mov     w11, #10
Lframe_decimal:
    udiv    w12, w7, w11
    msub    w13, w12, w11, w7
    add     w13, w13, #48
    orr     x10, x13, x10, lsl #8
    mov     w7, w12
    cbnz    w7, Lframe_decimal
Lframe_copy:
    strb    w10, [x2], #1
    lsr     x10, x10, #8
    cbnz    x10, Lframe_copy
    ldur    x9, [x8, #6]
    ldrh    w10, [x8, #14]
    str     x9, [x2], #8
    strh    w10, [x2], #2
    bl      Lframe_base64
    mov     w3, #0x7d22
    strh    w3, [x2], #2
    mov     w3, #10
    strb    w3, [x2], #1
Lframes_skip:
    subs    w16, w16, #1
    b.ne    Lframes_next
Lframes_done:
    mov     x0, x2
    ldp     x29, x30, [sp], #16
    ret
FUNC_END(tek_frames)
.section __TEXT,__const
Lframe_text:
    .ascii "{\"id\":,\"bytes\":\""
Lb64_table:
    .ascii "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
