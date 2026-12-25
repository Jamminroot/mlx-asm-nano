#include "../asm_macros.h"

// Single-sequence worker: reserve demand-paged scratch, no allocation in
// the common path. Oversized text and oversized heap spans are independent.
.zerofill __DATA,__bss,Ltek_chunks,589840,7
.zerofill __DATA,__bss,Ltek_heap,2359296,7

// tek_heap_span(table, bytes, n, output, capacity)
FUNC_START(tek_heap_span)
    cmp w2,#16,lsl #12
    b.hi Lheap_dynamic
    adrp x6,Ltek_heap@PAGE
    add x6,x6,Ltek_heap@PAGEOFF
    add x5,x2,x2,lsl #1
    add x5,x6,x5,lsl #3
    b _tek_long
Lheap_dynamic:
    stp x29,x30,[sp,#-64]!
    mov x29,sp
    stp x0,x1,[sp,#16]
    stp x2,x3,[sp,#32]
    str x4,[sp,#48]
    mov w8,#36
    umull x0,w2,w8
    bl _malloc
    cbz x0,Lheap_exit
    str x0,[sp,#56]
    mov x6,x0
    ldp x0,x1,[sp,#16]
    ldp x2,x3,[sp,#32]
    ldr x4,[sp,#48]
    add x5,x2,x2,lsl #1
    add x5,x6,x5,lsl #3
    bl _tek_long
    str w0,[sp,#16]
    ldr x0,[sp,#56]
    bl _free
    ldr w0,[sp,#16]
Lheap_exit:
    ldp x29,x30,[sp],#64
    ret
FUNC_END(tek_heap_span)

// tek_encode(table, validated UTF8, n, output, capacity, class_lut)
FUNC_START(tek_encode)
    cbz w2,Lencode_empty
    cmp w2,w4,lsl #10
    b.hi Lencode_empty
    stp x29,x30,[sp,#-112]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    mov x20,x1
    mov w21,w2
    mov x22,x3
    mov w23,w4
    mov x28,x5
    str xzr,[sp,#96]
    adrp x24,Ltek_chunks@PAGE
    add x24,x24,Ltek_chunks@PAGEOFF
    cmp w21,#16,lsl #12
    b.ls Lencode_class
    add x0,x21,#1
    add x0,x0,x0,lsl #3
    bl _malloc
    cbz x0,Lencode_exit
    str x0,[sp,#96]
    mov x24,x0
Lencode_class:
    add x8,x21,#1
    add x25,x24,x8,lsl #2
    add x27,x25,x8,lsl #2
    mov x0,x20
    mov w1,w21
    mov x2,x28
    mov x3,x27
    mov x4,x24
    bl _tek_classes
    mov x0,x27
    mov x1,x25
    bl _tek_split
    mov w26,w0
    mov w27,#0                     // end of previous span
    mov w28,#0                     // token count
    cbz w26,Lencode_finish
Lencode_next:
    cmp w28,w23
    b.hs Lencode_fail
    ldr w8,[x25],#4
    ldr w9,[x24,x8,lsl #2]
    add x1,x20,x27
    sub w21,w9,w27
    mov w27,w9
    cmp w21,#1
    b.ne Lencode_lookup
    ldrb w0,[x1]
    add w0,w0,#1000
    b Lencode_token
Lencode_lookup:
    mov x0,x19
    mov w2,w21
    mov w3,#0
    bl _tek_lookup
    cbz w0,Lencode_merge
Lencode_token:
    str w0,[x22,x28,lsl #2]
    add w28,w28,#1
    b Lencode_advance
Lencode_merge:
    mov x0,x19
    sub w8,w27,w21
    add x1,x20,x8
    mov w2,w21
    add x3,x22,x28,lsl #2
    sub w4,w23,w28
    cmp w21,#32
    b.hi Lencode_long
    bl _tek_small
    b Lencode_size
Lencode_long:
    bl _tek_heap_span
Lencode_size:
    cbz w0,Lencode_fail
    add w28,w28,w0
Lencode_advance:
    subs w26,w26,#1
    b.ne Lencode_next
    b Lencode_finish
Lencode_fail:
    mov w28,#0
Lencode_finish:
    ldr x0,[sp,#96]
    cbz x0,Lencode_count
    bl _free
Lencode_count:
    mov w0,w28
Lencode_exit:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#112
    ret
Lencode_empty:
    mov w0,#0
    ret
FUNC_END(tek_encode)

// unsigned tek_long(const TekTable *table, const uint8_t *s, unsigned n,
//                   int32_t *out, unsigned cap, TekNode *nodes, uint64_t *heap)
// BPE of one span. nodes holds n entries {prev, next, rank}, heap 3*n keys
// (rank << 32 | position), one-based. Merges leave their neighbours' old keys
// in the heap; a key is stale once its node holds another rank. Keys order
// completely, so the merge sequence is independent of how the heap is built.
// Returns the token count, or 0 without writing past cap.
//
// x19 table, x20 s, w21 n, x22 out, w23 cap, x24 nodes, x25 heap, w26 count,
// w27 merged position, w28 position whose pair is being ranked.

// \reg = &nodes[\index], both 64 bit
.macro NODE reg, index
    add     \reg, \index, \index, lsl #1
    add     \reg, x24, \reg, lsl #2
.endm

FUNC_START(tek_long)
    stp     x29, x30, [sp, #-96]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     x22, x3
    mov     w23, w4
    mov     x24, x5
    mov     x25, x6
    mov     w26, #0
    cbz     w21, Llong_fail
    // Rank all byte pairs. A run of one byte repeats the previous lookup.
    mov     w27, #0
    mov     w28, #-1
    mov     w0, #-1
Llong_init:
    add     w10, w27, #1
    cmp     w10, w21
    b.hs    Llong_last
    ldrh    w9, [x20, x27]
    cmp     w9, w28
    b.eq    Llong_ranked
    mov     w28, w9
    mov     x0, x19
    add     x1, x20, x27
    mov     w2, #2
    mov     w3, #1
    bl      _tek_lookup
    add     w10, w27, #1
Llong_ranked:
    NODE    x11, x27
    sub     w9, w27, #1
    stp     w9, w10, [x11]
    str     w0, [x11, #8]
    cmn     w0, #1
    b.eq    Llong_init_next
    add     w26, w26, #1
    orr     x9, x27, x0, lsl #32
    str     x9, [x25, x26, lsl #3]
Llong_init_next:
    mov     w27, w10
    b       Llong_init
Llong_last:
    NODE    x11, x27
    sub     w9, w27, #1
    mov     w12, #-1
    stp     w9, w10, [x11]
    str     w12, [x11, #8]
    // Order the initial keys bottom-up in linear time.
    lsr     w15, w26, #1
Llong_heapify:
    cbz     w15, Llong_pop
    mov     w9, w15
    ldr     x10, [x25, x9, lsl #3]
    bl      Llong_sift
    sub     w15, w15, #1
    b       Llong_heapify

Llong_pop:
    cbz     w26, Llong_output
    ldr     x27, [x25, #8]
    ldr     x10, [x25, x26, lsl #3]
    sub     w26, w26, #1
    mov     w9, #1
    bl      Llong_sift
    lsr     x9, x27, #32
    mov     w27, w27
    NODE    x10, x27
    ldp     w11, w12, [x10, #4]
    cmp     w12, w9
    b.ne    Llong_pop
    // Absorb the right node.
    NODE    x13, x11
    ldr     w14, [x13, #4]
    mov     w12, #-1
    str     w12, [x13, #8]
    str     w14, [x10, #4]
    cmp     w14, w21
    b.hs    Llong_joined
    NODE    x13, x14
    str     w27, [x13]
Llong_joined:
    mov     w28, w27
    cbz     w27, Llong_pair
    ldr     w28, [x10]
    // Rank the pair starting at w28: first the left neighbour, then w27.
Llong_pair:
    NODE    x9, x28
    ldr     w10, [x9, #4]
    mov     w0, #-1
    cmp     w10, w21
    b.hs    Llong_store
    NODE    x11, x10
    ldr     w2, [x11, #4]
    mov     x0, x19
    add     x1, x20, x28
    sub     w2, w2, w28
    sub     w3, w10, w28
    bl      _tek_lookup
Llong_store:
    NODE    x9, x28
    str     w0, [x9, #8]
    cmn     w0, #1
    b.eq    Llong_paired
    orr     x10, x28, x0, lsl #32
    add     w26, w26, #1
    mov     w9, w26
Llong_rise:
    lsr     w11, w9, #1
    cbz     w11, Llong_risen
    ldr     x12, [x25, x11, lsl #3]
    cmp     x10, x12
    b.hs    Llong_risen
    str     x12, [x25, x9, lsl #3]
    mov     w9, w11
    b       Llong_rise
Llong_risen:
    str     x10, [x25, x9, lsl #3]
Llong_paired:
    cmp     w28, w27
    b.eq    Llong_pop
    mov     w28, w27
    b       Llong_pair

Llong_output:
    mov     w27, #0
    mov     w28, #0
Llong_token:
    NODE    x9, x27
    ldr     w26, [x9, #4]
    mov     x0, x19
    add     x1, x20, x27
    sub     w2, w26, w27
    mov     w3, #0
    bl      _tek_lookup
    cbz     w0, Llong_fail
    cmp     w28, w23
    b.hs    Llong_fail
    str     w0, [x22, x28, lsl #2]
    add     w28, w28, #1
    mov     w27, w26
    cmp     w27, w21
    b.lo    Llong_token
    mov     w0, w28
    b       Llong_done
Llong_fail:
    mov     w0, #0
Llong_done:
    ldp     x19, x20, [sp, #16]
    ldp     x21, x22, [sp, #32]
    ldp     x23, x24, [sp, #48]
    ldp     x25, x26, [sp, #64]
    ldp     x27, x28, [sp, #80]
    ldp     x29, x30, [sp], #96
    ret

// Sink key x10 from slot w9. Clobbers x9, x11-x14 only.
Llong_sift:
    lsl     w11, w9, #1
    cmp     w11, w26
    b.hi    Llong_sunk
    ldr     x12, [x25, x11, lsl #3]
    b.eq    Llong_child
    add     w13, w11, #1
    ldr     x14, [x25, x13, lsl #3]
    cmp     x14, x12
    csel    x12, x14, x12, lo
    csel    w11, w13, w11, lo
Llong_child:
    cmp     x12, x10
    b.hs    Llong_sunk
    str     x12, [x25, x9, lsl #3]
    mov     w9, w11
    b       Llong_sift
Llong_sunk:
    str     x10, [x25, x9, lsl #3]
    ret
FUNC_END(tek_long)
