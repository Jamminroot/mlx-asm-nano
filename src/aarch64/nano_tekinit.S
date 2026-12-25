#include "../asm_macros.h"

// Build Nano's pinned Tekken tables. Same steps, checks and check order as the
// C tekInit(), Darwin arm64. Calls malloc, calloc, free and
// tek_lookup (as the hash function).
//
// int tek_init(TekTable *table, uint8_t classes[0x110000],
//              const gguf_file_t *g, const TekRange *ranges, unsigned count)
// TekRange is {unsigned lo, hi, kind}, from tekken_classes.inc. Returns zero, or
// one of the codes at the FAIL lines with all tables released and *table zeroed.

#define VOCAB 0x40000
#define RAW_BYTES 2140770
#define MERGES 532391
#define G_VOCAB 92
#define G_TOKENS 96         /* pointers, then lengths */
#define G_TYPES 112
#define G_NMERGES 120
#define G_MERGES 128        /* pointers, then lengths */
#define G_BOS 144
#define T_OFFSET 8
#define T_SLOTS 16
#define T_FIRST 24
#define T_SPLIT 32

// Next code point below 0x800 from [\p,\end), \p < \end.
.macro DECODE cp, p, end, t, u
    ldrb    \cp, [\p], #1
    tbz     \cp, #7, 9f
    cmp     \p, \end
    b.hs    Lfail_alphabet
    and     \t, \cp, #224
    cmp     \t, #192
    b.ne    Lfail_alphabet
    ldrb    \t, [\p], #1
    and     \u, \t, #192
    cmp     \u, #128
    b.ne    Lfail_alphabet
    and     \t, \t, #63
    ubfiz   \cp, \cp, #6, #5
    orr     \cp, \cp, \t
9:
.endm
.macro ALLOC field
    cbz     x0, Lfail_memory
    str     x0, [x19, #\field]
.endm

FUNC_START(tek_init)
    .cfi_startproc
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    .cfi_def_cfa x29, 96
    .cfi_offset x29, -96
    .cfi_offset x30, -88
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    .cfi_offset x19, -80
    .cfi_offset x20, -72
    .cfi_offset x21, -64
    .cfi_offset x22, -56
    .cfi_offset x23, -48
    .cfi_offset x24, -40
    .cfi_offset x25, -32
    .cfi_offset x26, -24
    .cfi_offset x27, -16
    .cfi_offset x28, -8
    sub     sp, sp, #1024           // int16 inverse[512]: code point to byte
    mov     x19, x0
    mov     x20, x2
    mov     x21, x1
    mov     x22, x3
    mov     w23, w4
    stp     xzr, xzr, [x0]
    stp     xzr, xzr, [x0, #16]
    str     xzr, [x0, #32]

    mov     x0, x1
    mov     w1, #8
    mov     w2, #0x110000
    bl      _nano_fill
    adrp    x25, Lascii@PAGE
    add     x25, x25, Lascii@PAGEOFF
    mov     w26, #8
    bl      Lranges
    mov     x25, x22
    mov     w26, w23
    bl      Lranges

    ldr     w9, [x20, #G_VOCAB]
    cmp     w9, #VOCAB
    b.ne    Lfail_vocabulary
    ldr     w9, [x20, #G_NMERGES]
    ldr     w10, =MERGES
    cmp     w9, w10
    b.ne    Lfail_vocabulary
    ldr     x9, [x20, #G_TYPES]
    cbz     x9, Lfail_vocabulary
    ldr     w9, [x20, #G_BOS]
    cmp     w9, #1
    b.ne    Lfail_vocabulary

    // Tokens 1000..1255 spell the 256 bytes in the GPT alphabet.
    movi    v0.16b, #255
    mov     x9, sp
    mov     w10, #32
Lclear:
    stp     q0, q0, [x9], #32
    subs    w10, w10, #1
    b.ne    Lclear
    mov     x9, sp
    ldp     x10, x11, [x20, #G_TOKENS]
    mov     w12, #1000
    add     x10, x10, x12, lsl #3
    add     x11, x11, x12, lsl #2
    mov     w12, #0
Lbyte:
    ldr     w13, [x11], #4
    ldr     x14, [x10], #8
    cbz     w13, Lfail_empty
    add     x13, x14, x13
    DECODE  w15, x14, x13, w0, w1
    cmp     x14, x13
    b.ne    Lfail_map
    cmp     w15, #512
    b.hs    Lfail_map
    ldrsh   w0, [x9, x15, lsl #1]
    tbz     w0, #31, Lfail_map
    strh    w12, [x9, x15, lsl #1]
    add     w12, w12, #1
    cmp     w12, #256
    b.ne    Lbyte

    ldr     w0, =RAW_BYTES
    bl      _malloc
    ALLOC   0
    mov     x21, x0
    ldr     w0, =(VOCAB+1)*4
    bl      _malloc
    ALLOC   T_OFFSET
    mov     w0, #1<<19
    mov     w1, #4
    bl      _calloc
    ALLOC   T_SLOTS
    ldr     w0, =VOCAB+1
    mov     w1, #4
    bl      _calloc
    ALLOC   T_FIRST
    ldr     w0, =MERGES*2
    bl      _malloc
    ALLOC   T_SPLIT

    // x21 raw, x22 used, x23 rank, x24 id, x25 token, x26 its length,
    // x27 first raw byte of the token, x28 first rank of the token
    mov     x22, #0
    mov     x23, #0
    mov     x24, #0
Ltoken:
    ldp     x9, x10, [x20, #G_TOKENS]
    ldr     x25, [x9, x24, lsl #3]
    ldr     w26, [x10, x24, lsl #2]
    ldr     x9, [x19, #T_OFFSET]
    str     w22, [x9, x24, lsl #2]
    mov     x27, x22
    ldr     x9, [x20, #G_TYPES]
    ldr     w9, [x9, x24, lsl #2]
    cmp     w24, #1000
    mov     w10, #3
    csinc   w10, w10, wzr, lo       // 3 for control tokens, otherwise 1
    cmp     w9, w10
    b.ne    Lfail_type
    ldr     w12, =RAW_BYTES
    cmp     w24, #1000
    b.hs    Lordinary
    cmp     w26, #1024
    b.hi    Lfail_control
    sub     w12, w12, w22
    cmp     w26, w12
    b.hi    Lfail_control
    add     x0, x21, x22
    mov     x1, x25
    mov     x2, x26
    bl      _nano_copy
    add     x22, x22, x26
    b       Ltoken_next

Lordinary:
    mov     x9, sp
    add     x10, x21, x22           // output
    add     x12, x21, x12           // its end
    mov     x13, x25
    add     x14, x25, x26
Ldecode:
    cmp     x13, x14
    b.hs    Ldecoded
    DECODE  w15, x13, x14, w0, w1
    cmp     w15, #512
    b.hs    Lfail_encoding
    ldrsh   w0, [x9, x15, lsl #1]
    tbnz    w0, #31, Lfail_encoding
    cmp     x10, x12
    b.hs    Lfail_encoding
    strb    w0, [x10], #1
    b       Ldecode
Ldecoded:
    sub     x22, x10, x21
    sub     x2, x22, x27
    sub     x9, x2, #1
    cmp     x9, #1024
    b.hs    Lfail_size
    mov     x0, #0
    add     x1, x21, x27
    mov     w3, #0
    bl      _tek_lookup             // hash of the raw bytes
    ldr     x9, [x19, #T_SLOTS]
Lslot:
    ldr     w10, [x9, w0, uxtw #2]
    cbz     w10, Lslot_free
    add     w0, w0, #1
    and     w0, w0, #0x7ffff
    b       Lslot
Lslot_free:
    str     w24, [x9, w0, uxtw #2]
    ldr     x9, [x19, #T_FIRST]
    str     w23, [x9, x24, lsl #2]
    cmp     w24, #1256
    b.lo    Ltoken_next

    // The splits of a token are consecutive merges "left right". Keep their
    // order; store the raw length of left (code points, not bytes).
    mov     x28, x23
    ldp     x9, x10, [x20, #G_MERGES]
    ldr     x11, [x19, #T_SPLIT]
    ldr     w12, =MERGES
    add     w13, w26, #1
Lmerge:
    cmp     w23, w12
    b.hs    Lmerged
    ldr     w14, [x10, x23, lsl #2]
    cmp     w14, w13
    b.ne    Lmerged
    ldr     x15, [x9, x23, lsl #3]
    mov     x0, #0                  // position
    mov     w1, #0                  // code points
    mov     w2, #0                  // difference
Lleft:
    cmp     x0, x26
    b.hs    Lfail_separator
    ldrb    w3, [x15, x0]
    cmp     w3, #32
    b.eq    Lright
    ldrb    w4, [x25, x0]
    add     x0, x0, #1
    eor     w4, w4, w3
    orr     w2, w2, w4
    and     w3, w3, #192
    cmp     w3, #128
    cinc    w1, w1, ne
    b       Lleft
Lright:
    cbz     x0, Lfail_separator
    cbnz    w2, Lmerged
    add     x15, x15, #1
Lright_byte:
    ldrb    w3, [x15, x0]
    ldrb    w4, [x25, x0]
    cmp     w3, w4
    b.ne    Lmerged
    add     x0, x0, #1
    cmp     x0, x26
    b.lo    Lright_byte
    strh    w1, [x11, x23, lsl #1]
    add     x23, x23, #1
    b       Lmerge
Lmerged:
    cmp     x23, x28
    b.eq    Lfail_order
Ltoken_next:
    add     x24, x24, #1
    cmp     x24, #VOCAB
    b.ne    Ltoken

    ldr     x9, [x19, #T_OFFSET]
    str     w22, [x9, x24, lsl #2]
    ldr     x9, [x19, #T_FIRST]
    str     w23, [x9, x24, lsl #2]
    ldr     w9, =RAW_BYTES
    ldr     w10, =MERGES
    cmp     w22, w9
    ccmp    w23, w10, #0, eq
    b.ne    Lfail_length
    mov     w0, #0
Lreturn:
    mov     sp, x29
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret

.macro FAIL name, code
Lfail_\name:
    mov     w20, #\code
    b       Lrelease
.endm
    FAIL    vocabulary, -1
    FAIL    empty, -2               // byte token without text
    FAIL    alphabet, -3            // not a one or two byte code point
    FAIL    map, -4                 // byte tokens are not a permutation
    FAIL    memory, -5
    FAIL    type, -6
    FAIL    control, -7             // control token too long
    FAIL    encoding, -8            // unknown code point, or too many raw bytes
    FAIL    size, -9
    FAIL    separator, -10
    FAIL    order, -11              // token without a merge
    FAIL    length, -12
Lrelease:
    mov     x21, #0
Lrelease_next:
    ldr     x0, [x19, x21]
    str     xzr, [x19, x21]
    bl      _free
    add     x21, x21, #8
    cmp     x21, #40
    b.ne    Lrelease_next
    mov     w0, w20
    b       Lreturn

// classes[lo..hi]=kind for w26 records at x25. Uses x24 for the return.
Lranges:
    mov     x24, x30
Lrange_next:
    cbz     w26, Lranges_done
    sub     w26, w26, #1
    ldp     w9, w10, [x25], #8
    ldr     w1, [x25], #4
    add     x0, x21, x9
    sub     w2, w10, w9
    add     w2, w2, #1
    bl      _nano_fill
    b       Lrange_next
Lranges_done:
    ret     x24
    .cfi_endproc
    .ltorg
FUNC_END(tek_init)

    .section __TEXT,__const
    .p2align 2
Lascii:
    .long   'A', 'Z', 0
    .long   'a', 'z', 1
    .long   '0', '9', 4
    .long   9, 13, 5
    .long   ' ', ' ', 6
    .long   10, 10, 7
    .long   13, 13, 7
    .long   '/', '/', 9
