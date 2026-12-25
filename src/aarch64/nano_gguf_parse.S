#include "../asm_macros.h"

// GGUF v2/v3 header parser, Darwin arm64. ABI and codes: nano_gguf_asm.h.
// Heap ownership follows gguf_close. Copy only exact-length mapped spans.
// x19 file, x20 cursor, x21 end, x22 items left, x23 tensor count,
// x24 alignment, x25 token_type count or -1, x26-x28 scratch across calls.
// Errors branch to Lfail_* from any depth: x29 restores the stack.

#define F_SIZE 8
#define F_DATA 16
#define F_ARCH 24
#define F_EMBD 60
#define F_HEADS 68
#define F_HEAD_DIM 76
#define F_ROPE 84
#define F_VOCAB 92
#define F_BOS 144
#define F_TENSORS 184   /* count, then pointer */
#define F_BYTES 200
#define T_NDIMS 8
#define T_DIMS 16
#define T_TYPE 48
#define T_OFFSET 56
#define T_BYTES 64

#define A_WORD 0
#define A_TEXT 1
#define A_ALIGN 2
#define A_STRINGS 3
#define A_INTS 4

// All bounds checks compare against end-cursor, which cannot wrap. x9 is lost.
.macro U32 reg
    sub     x9, x21, x20
    cmp     x9, #4
    b.lo    Lfail_short
    ldr     \reg, [x20], #4
.endm
.macro U64 reg
    sub     x9, x21, x20
    cmp     x9, #8
    b.lo    Lfail_short
    ldr     \reg, [x20], #8
.endm
.macro STRING ptr, len
    U64     \len
    sub     x9, x21, x20
    cmp     \len, x9
    b.hi    Lfail_short
    lsr     x9, \len, #32
    cbnz    x9, Lfail_count
    mov     \ptr, x20
    add     x20, x20, \len
.endm

FUNC_START(nano_gguf_parse)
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
    mov     x19, x0
    mov     x20, x1
    add     x21, x1, x2
    stp     x1, x2, [x0], #16
    mov     w9, #F_BYTES-16
Lclear:
    str     xzr, [x0], #8
    subs    w9, w9, #8
    b.ne    Lclear
    ldr     w9, =0x49742400         // rope_theta 1e6f
    ldr     w10, =0x358637bd        // rms_eps 1e-6f
    stp     w9, w10, [x19, #F_ROPE]
    ldr     w9, =151643
    add     w10, w9, #2
    stp     w9, w10, [x19, #F_BOS]  // bos, eos

    cmp     x2, #24
    b.lo    Lfail_short
    ldp     w9, w10, [x20], #8
    ldp     x23, x22, [x20], #16
    ldr     w11, =0x46554747        // "GGUF"
    cmp     w9, w11
    b.ne    Lfail_magic
    sub     w10, w10, #2
    cmp     w10, #1
    b.hi    Lfail_version
    mov     w24, #32
    mov     x25, #-1

Lkv:
    cbz     x22, Lkv_done
    sub     x22, x22, #1
    STRING  x26, x27
    U32     w28
    adrp    x10, Lkeys@PAGE
    add     x10, x10, Lkeys@PAGEOFF
Lkey:
    ldrb    w11, [x10]              // length of the name to match
    cbz     w11, Lkey_other
    ldrb    w12, [x10, #1]
    cmp     w12, w28
    b.ne    Lkey_next
    subs    x13, x27, x11           // bytes of the key before a suffix
    b.lo    Lkey_next
    ldrb    w12, [x10, #3]
    cbz     w12, Lkey_compare
    cbnz    x13, Lkey_next          // exact name
Lkey_compare:
    add     x13, x26, x13
    add     x14, x10, #8
Lkey_byte:
    ldrb    w15, [x13], #1
    ldrb    w12, [x14], #1
    cmp     w15, w12
    b.ne    Lkey_next
    subs    w11, w11, #1
    b.ne    Lkey_byte
    ldrb    w12, [x10, #2]
    ldrh    w28, [x10, #4]
    ldrh    w27, [x10, #6]
    add     x28, x19, x28           // destination
    add     x27, x19, x27           // element count
    cmp     w12, #A_TEXT
    b.eq    Lkey_text
    b.hi    Lkey_wide
    U32     w9
    str     w9, [x28]
    b       Lkv
Lkey_next:
    add     x10, x10, #48
    b       Lkey
Lkey_other:
    mov     w0, w28
    mov     w1, #0
    bl      Lskip
    b       Lkv
Lkey_text:                          // char[32], cut and terminated
    STRING  x10, x11
    mov     w12, #31
    cmp     x11, x12
    csel    x11, x11, x12, lo
    strb    wzr, [x28, x11]
Ltext_byte:
    cbz     x11, Lkv
    sub     x11, x11, #1
    ldrb    w12, [x10, x11]
    strb    w12, [x28, x11]
    b       Ltext_byte
Lkey_wide:
    cmp     w12, #A_STRINGS
    b.eq    Lkey_strings
    b.hi    Lkey_ints
    U32     w24                     // zero-extends into x24
    cbz     w24, Lfail_align
    sub     w9, w24, #1
    tst     w9, w24
    b.ne    Lfail_align
    b       Lkv

Lkey_strings:                       // views: pointers and u32 lengths
    U32     w10
    cmp     w10, #8
    b.ne    Lfail_type
    U64     x26
    ldr     x9, [x28]
    cbnz    x9, Lfail_repeat
    sub     x9, x21, x20
    cmp     x26, x9, lsr #3
    b.hi    Lfail_count
    lsr     x9, x26, #32
    cbnz    x9, Lfail_count
    str     w26, [x27]
    lsl     x0, x26, #3
    bl      _malloc
    cbz     x0, Lfail_memory
    str     x0, [x28]
    lsl     x0, x26, #2
    bl      _malloc
    cbz     x0, Lfail_memory
    str     x0, [x28, #8]
    ldr     x10, [x28]
Lstrings:
    cbz     x26, Lkv
    STRING  x11, x12
    str     x11, [x10], #8
    str     w12, [x0], #4
    sub     x26, x26, #1
    b       Lstrings

Lkey_ints:
    U32     w10
    cmp     w10, #5
    b.ne    Lfail_type
    U64     x25
    ldr     x9, [x28]
    cbnz    x9, Lfail_repeat
    sub     x9, x21, x20
    cmp     x25, x9, lsr #2
    b.hi    Lfail_count
    lsl     x26, x25, #2
    mov     x0, x26
    bl      _malloc
    cbz     x0, Lfail_memory
    str     x0, [x28]
    mov     x1, x20
    mov     x2, x26
    add     x20, x20, x26
    bl      Lggcopy
    b       Lkv

Lkv_done:
    cmn     x25, #1
    b.eq    Lhead_dim
    ldr     w9, [x19, #F_VOCAB]
    cmp     x25, x9
    b.ne    Lfail_tokens
Lhead_dim:
    ldr     w9, [x19, #F_HEAD_DIM]
    ldr     w10, [x19, #F_HEADS]
    cbnz    w9, Ltensors
    cbz     w10, Ltensors
    ldr     w9, [x19, #F_EMBD]
    udiv    w9, w9, w10
    str     w9, [x19, #F_HEAD_DIM]
Ltensors:
    sub     x9, x21, x20
    mov     w10, #24                // smallest tensor record
    udiv    x9, x9, x10
    cmp     x23, x9
    b.hi    Lfail_count
    mov     x0, x23
    mov     w1, #T_BYTES
    bl      _calloc
    cbz     x0, Lfail_memory
    stp     x23, x0, [x19, #F_TENSORS]
    mov     x26, x0
    mov     x22, x23
Ltensor:
    cbz     x22, Ldata
    STRING  x27, x28
    add     x0, x28, #1
    bl      _malloc
    cbz     x0, Lfail_memory
    str     x0, [x26]
    strb    wzr, [x0, x28]
    mov     x1, x27
    mov     x2, x28
    bl      Lggcopy
    U32     w10
    cmp     w10, #4
    b.hi    Lfail_ndims
    str     w10, [x26, #T_NDIMS]
    add     x11, x26, #T_DIMS
Ldim:
    cbz     w10, Ldims_done
    U64     x12
    str     x12, [x11], #8
    sub     w10, w10, #1
    b       Ldim
Ldims_done:
    U32     w10
    U64     x11
    str     w10, [x26, #T_TYPE]
    str     x11, [x26, #T_OFFSET]
    add     x26, x26, #T_BYTES
    sub     x22, x22, #1
    b       Ltensor

Ldata:
    ldp     x9, x10, [x19]          // base, size
    sub     x9, x20, x9
    add     x9, x9, x24
    sub     x9, x9, #1
    neg     x11, x24
    and     x9, x9, x11
    str     x9, [x19, #F_DATA]
    mov     w0, #0
    cbz     x23, Lreturn
    subs    x10, x10, x9            // bytes of tensor data
    b.lo    Lfail_range
    ldr     x11, [x19, #F_TENSORS+8]
Lrange:
    ldr     x12, [x11, #T_OFFSET]
    cmp     x12, x10
    b.hi    Lfail_range
    add     x11, x11, #T_BYTES
    subs    x23, x23, #1
    b.ne    Lrange
Lreturn:
    mov     sp, x29
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret

Lggcopy:
    cmp x2,#32
    b.lo Lggbytes
Lggchunk:
    ldp q0,q1,[x1],#32
    stp q0,q1,[x0],#32
    sub x2,x2,#32
    cmp x2,#32
    b.hs Lggchunk
Lggbytes:
    cbz x2,Lggdone
Lggbyte:
    ldrb w9,[x1],#1
    strb w9,[x0],#1
    subs x2,x2,#1
    b.ne Lggbyte
Lggdone:
    ret
.macro FAIL name, code
Lfail_\name:
    mov     w0, #\code
    b       Lreturn
.endm
    FAIL    magic, -1
    FAIL    version, -2
    FAIL    short, -3
    FAIL    type, -4
    FAIL    count, -5
    FAIL    ndims, -6
    FAIL    align, -7
    FAIL    depth, -8
    FAIL    repeat, -9
    FAIL    tokens, -10
    FAIL    range, -11
    FAIL    memory, -12

// Skip a value of type w0 inside w1 arrays. Changes x0-x15 and the cursor.
Lskip:
    cmp     w0, #12
    b.hi    Lfail_type
    cmp     w0, #8
    b.eq    Lskip_string
    cmp     w0, #9
    b.eq    Lskip_array
    adrp    x10, Lsizes@PAGE
    add     x10, x10, Lsizes@PAGEOFF
    ldrb    w10, [x10, w0, uxtw]
    sub     x9, x21, x20
    cmp     x9, x10
    b.lo    Lfail_short
    add     x20, x20, x10
    ret
Lskip_string:
    STRING  x10, x11
    ret
Lskip_array:
    cmp     w1, #8
    b.hs    Lfail_depth
    U32     w2
    U64     x3
    cmp     w2, #12
    b.hi    Lfail_type
    adrp    x10, Lsizes@PAGE
    add     x10, x10, Lsizes@PAGEOFF
    ldrb    w10, [x10, w2, uxtw]    // size, or the least size of a string/array
    sub     x9, x21, x20
    udiv    x9, x9, x10
    cmp     x3, x9
    b.hi    Lfail_count
    cmp     w2, #8
    b.eq    Lskip_strings
    cmp     w2, #9
    b.eq    Lskip_nested
    madd    x20, x3, x10, x20
    ret
Lskip_strings:
    cbz     x3, Lskip_return
    STRING  x10, x11
    sub     x3, x3, #1
    b       Lskip_strings
Lskip_nested:
    stp     x30, x3, [sp, #-32]!
    str     w1, [sp, #16]
Lskip_inner:
    ldr     x3, [sp, #8]
    cbz     x3, Lskip_unnest
    sub     x3, x3, #1
    str     x3, [sp, #8]
    ldr     w1, [sp, #16]
    add     w1, w1, #1
    bl      Lskip_array
    b       Lskip_inner
Lskip_unnest:
    ldr     x30, [sp], #32
Lskip_return:
    ret
    .cfi_endproc
    .ltorg
FUNC_END(nano_gguf_parse)

    .section __TEXT,__const
Lsizes:
    .byte   1, 1, 2, 2, 4, 4, 4, 1, 8, 12, 8, 8, 8
// length, value type, action, exact match, destination, element count, name[40]
.macro KEY type, action, exact, dest, count, name
    .p2align 3
8:  .byte   7f-6f, \type, \action, \exact
    .short  \dest, \count
6:  .ascii  "\name"
7:  .space  48-(7b-8b)
.endm
    .p2align 3
Lkeys:
    KEY 8, A_TEXT,    1, F_ARCH, 0, "general.architecture"
    KEY 4, A_ALIGN,   1, 0,   0,   "general.alignment"
    KEY 4, A_WORD,    0, 56,  0,   ".block_count"
    KEY 4, A_WORD,    0, 60,  0,   ".embedding_length"
    KEY 4, A_WORD,    0, 64,  0,   ".feed_forward_length"
    KEY 4, A_WORD,    0, 68,  0,   ".attention.head_count"
    KEY 4, A_WORD,    0, 72,  0,   ".attention.head_count_kv"
    KEY 4, A_WORD,    0, 76,  0,   ".attention.key_length"
    KEY 4, A_WORD,    0, 80,  0,   ".context_length"
    KEY 6, A_WORD,    0, 84,  0,   ".rope.freq_base"
    KEY 6, A_WORD,    0, 88,  0,   ".attention.layer_norm_rms_epsilon"
    KEY 8, A_TEXT,    1, 152, 0,   "tokenizer.ggml.pre"
    KEY 4, A_WORD,    1, 148, 0,   "tokenizer.ggml.eos_token_id"
    KEY 4, A_WORD,    1, 144, 0,   "tokenizer.ggml.bos_token_id"
    KEY 9, A_STRINGS, 1, 96,  92,  "tokenizer.ggml.tokens"
    KEY 9, A_INTS,    1, 112, 0,   "tokenizer.ggml.token_type"
    KEY 9, A_STRINGS, 1, 128, 120, "tokenizer.ggml.merges"
    .byte   0
