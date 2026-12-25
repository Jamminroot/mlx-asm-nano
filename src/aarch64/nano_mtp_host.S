#include "../asm_macros.h"

.macro host reg
    adrp \reg,_nano_mtp_host@PAGE
    add \reg,\reg,_nano_mtp_host@PAGEOFF
.endm

// Resolve the two choice kernels from the current committed shortlist.
// The rows context owns the sole KV watermark. Never advance it on error.
FUNC_START(nano_mtp_encode)
    stp x29,x30,[sp,#-32]!
    mov x29,sp
    mov w3,w2
    mov w2,w1
    host x8
    ldr x1,[x8,#96]
    str x1,[sp,#16]
    ldr x9,[x8,#48]
    ldr x9,[x9]
    str x9,[x1,#48]
    ldr x9,[x8,#32]
    ldr w9,[x9]
    ldr w10,[x8,#136]
    cmp w9,#0
    csel w10,w10,wzr,eq
    add x11,x8,#16
    csel x8,x8,x11,eq
    ldp x11,x12,[x8,#104]
    stp x11,x12,[x1,#32]
    add w9,w9,#3
    lsr w9,w9,#2
    str w10,[x1,#456]
    str w9,[x1,#460]
    bl _nano_mtp_rows
    tbnz w0,#31,Lencode_bad
    ldr x8,[sp,#16]
    str w0,[x8,#440]
    mov w0,#1
    ldp x29,x30,[sp],#32
    ret
Lencode_bad:
    mov w0,#0
    ldp x29,x30,[sp],#32
    ret
FUNC_END(nano_mtp_encode)

// Publish only the accepted part of a linear read or a gathered tree.
// w0=start, w1=accepted, w2=number of physical writes.
FUNC_START(nano_mtp_accept)
    host x8
    ldr w9,[x8,#4]
    cmp w0,w9
    b.ne Laccept_bad
    cbz w1,Laccept_bad
    cmp w1,w2
    b.hi Laccept_bad
    add w10,w0,w2
    cmp w10,#65536
    b.hi Laccept_bad
    ldr x11,[x8,#16]
    ldr w11,[x11]
    sub w10,w10,w11
    cmp w10,#1024
    b.hi Laccept_bad
    add w9,w9,w1
    str w9,[x8,#4]
    mov w0,#1
    ret
Laccept_bad:
    mov w0,#0
    ret
FUNC_END(nano_mtp_accept)

// Before planning the next step, reserve space for a full 512-row batch.
FUNC_START(nano_mtp_flush)
    host x8
    ldr w9,[x8,#4]
    cmp w9,w0
    b.ne Lflush_bad
    ldr x10,[x8,#16]
    ldr w10,[x10]
    sub w10,w9,w10
    cmp w10,#1024
    b.hi Lflush_bad
    cmp w10,#512
    b.hs Lflush_submit
    mov w0,#1
    ret
Lflush_bad:
    mov w0,#0
    ret
Lflush_submit:
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    str x21,[sp,#32]
    mov w21,w9
    adrp x8,_nano_runtime@PAGE
    add x8,x8,_nano_runtime@PAGEOFF
    ldr x0,[x8,#64]
    bl "_objc_msgSend$commandBufferWithUnretainedReferences"
    mov x19,x0
    bl "_objc_msgSend$computeCommandEncoder"
    cbz x0,Lflush_exit
    mov x20,x0
    mov w1,w21
    mov w2,#0
    bl _nano_mtp_encode
    mov w21,w0
    mov x0,x20
    bl "_objc_msgSend$endEncoding"
    mov w0,w21
    cbz w0,Lflush_exit
    mov x0,x19
    bl "_objc_msgSend$commit"
    mov x0,x19
    bl "_objc_msgSend$waitUntilCompleted"
    mov x0,x19
    bl "_objc_msgSend$status"
    cmp x0,#4
    cset w0,eq
Lflush_exit:
    ldr x21,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#48
    ret
FUNC_END(nano_mtp_flush)

// x0=command, w1=end, w2=width. Prepared decode slices never touch
// the prompt ring. Copy the readout descriptor, splitting at most once.
FUNC_START(nano_mtp_prompt)
    host x8
    ldp w9,w10,[x8]
    ldr w11,[x8,#140]
    cbnz w11,Lread_skip
    cmp w1,w9
    b.hi Lread_skip
    sub w11,w1,w2
    cmp w11,w10
    b.ne Lread_bad
    ldr x11,[x8,#16]
    ldr w11,[x11]
    sub w11,w1,w11
    cmp w11,#1024
    b.hi Lread_bad
    stp x29,x30,[sp,#-304]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    mov x19,x8
    mov w20,w1
    mov w21,w2
    mov w22,w10
    add x23,sp,#80
    bl "_objc_msgSend$computeCommandEncoder"
    cbz x0,Lread_exit
    mov x24,x0
    mov x0,x23
    ldr x1,[x19,#56]
    mov w2,#224
    bl _nano_copy
    ldr x8,[x19,#72]
    str x8,[x23,#104]
    mov w25,#0
Lread_chunk:
    add w8,w22,w25
    and w8,w8,#1023
    mov w9,#1024
    sub w9,w9,w8
    sub w26,w21,w25
    cmp w26,w9
    csel w26,w26,w9,lo
    mov w9,#12288
    mul x8,x8,x9
    str x8,[x23,#112]
    ldr x8,[x19,#56]
    ldp x9,x10,[x8,#40]
    madd x9,x25,x10,x9
    str x9,[x23,#40]
    mov x0,x24
    mov x1,x23
    mov w2,w26
    mov w3,#0
    mov w4,#0
    mov x5,#0
    mov x6,#0
    mov w7,#1
    bl _nano_dispatch
    add w25,w25,w26
    cmp w25,w21
    b.lo Lread_chunk
    str w20,[x19,#4]
    mov x0,x24
    mov w1,w20
    mov w2,#0
    bl _nano_mtp_encode
    mov w20,w0
    mov x0,x24
    bl "_objc_msgSend$endEncoding"
    mov w0,w20
Lread_exit:
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#304
    ret
Lread_skip:
    mov w0,#1
    ret
Lread_bad:
    mov w0,#0
    ret
FUNC_END(nano_mtp_prompt)

// Generate the 957 topology. CDF may subsequently move the last leaf.
FUNC_START(nano_mtp_propose)
    host x8
    ldr w9,[x8,#4]
    cmp w9,w1
    b.ne Lpropose_bad
    add w9,w1,#3
    cmp w9,#65536
    b.hi Lpropose_bad
    ldr x9,[x8,#16]
    ldr w9,[x9]
    cmp w9,w1
    b.hs Lpropose_bad
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    str x21,[sp,#32]
    mov x19,x8
    mov x20,x0
    mov w21,w1
    ldp x9,x10,[x19,#80]
    add w11,w1,#1
    add w12,w1,#2
    add w13,w1,#3
    str w1,[x9,#4]
    str w11,[x9,#12]
    str w12,[x9,#20]
    str w13,[x9,#28]
    mov x11,#0x100000000
    mov x12,#1
    movk x12,#2,lsl #32
    stp xzr,x11,[x9,#128]
    stp x12,x11,[x9,#144]
    mov w11,#4
    mov w12,#36
    mov w13,#12
    stp xzr,x11,[x9,#160]
    stp x12,x13,[x9,#176]
    mov w12,#2
    str w11,[x9,#4096]
    str w12,[x9,#4100]
    mov w11,#1
    str w11,[x10,#108]
    ldr w5,[x19,#12]
    cbz w5,Lpropose_rows
    ldp x0,x1,[x19,#32]
    ldr x2,[x19,#48]
    ldr x2,[x2]
    ldr w3,[x19,#8]
    add w4,w21,#1
    str w4,[x19,#8]
    bl _nano_recent
    ldr x8,[x19,#24]
    str w0,[x8]
Lpropose_rows:
    mov x0,x20
    mov w1,w21
    mov w2,#1
    bl _nano_mtp_encode
    ldr x21,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#48
    ret
Lpropose_bad:
    mov w0,#0
    ret
FUNC_END(nano_mtp_propose)

// Encode the next sparse layer while the preceding one executes, but never
// commit two fault-heavy transposes at once. Dense and head use one range
// each. The shared source is released only after the final GPU read.
// int nano_mtp_pack(queue, Step *steps, unsigned n, unsigned sparse, StageRead *)
FUNC_START(nano_mtp_pack)
    stp x29,x30,[sp,#-112]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x28,x4
    mov x19,x0
    mov x20,x1
    mov w8,#224
    uxtw x2,w2
    madd x21,x2,x8,x1
    mov w22,w3
    mov x23,#0
Lpack_next:
    cmp x20,x21
    b.hs Lpack_finish
    cbz x28,Lpack_command
    // The previous GPU command reads the other slot. A failed or short
    // file read can never publish a partially populated buffer.
    mov w0,#8
    mov x1,#0
    mov x2,x28
    adrp x3,Lpack_read@PAGE
    add x3,x3,Lpack_read@PAGEOFF
    bl _dispatch_apply_f
Lpack_command:
    mov x0,x19
    bl "_objc_msgSend$commandBufferWithUnretainedReferences"
    mov x24,x0
    bl "_objc_msgSend$computeCommandEncoder"
    cbz x0,Lpack_fail
    mov x25,x0
    mov x26,x20
    mov x1,x20
    cbz x28,Lpack_step
    ldr w9,[x28,#36]
    cbnz w9,Lpack_step
    sub sp,sp,#224
    mov x0,sp
    mov w2,#224
    bl _nano_copy
    ldr x9,[x28]
    str x9,[sp,#32]
    mov x1,sp
Lpack_step:
    mov x0,x25
    mov w2,#1
    mov w3,#0
    mov w4,#0
    mov x5,#0
    mov x6,#0
    mov w7,#1
    bl _nano_dispatch
    cbz x28,Lpack_advance
    mov sp,x29
    add x28,x28,#40
Lpack_advance:
    add x20,x20,#224
    mov x1,x20
    cbnz w22,Lpack_submit
    cmp x20,x21
    b.lo Lpack_step
Lpack_submit:
    mov x0,x25
    bl "_objc_msgSend$endEncoding"
    cbz x23,Lpack_commit
    bl Lpack_wait
    cbz w0,Lpack_failed
Lpack_commit:
    mov x23,x24
    mov x27,x26
    mov x0,x23
    bl "_objc_msgSend$commit"
    b Lpack_next
Lpack_finish:
    mov w0,#1
    cbz x23,Lpack_exit
    bl Lpack_wait
    b Lpack_exit
Lpack_fail:
    cbz x23,Lpack_failed
    bl Lpack_wait
Lpack_failed:
    mov w0,#0
Lpack_exit:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#112
    ret
Lpack_wait:
    stp x29,x30,[sp,#-16]!
    mov x0,x23
    bl "_objc_msgSend$waitUntilCompleted"
    mov x0,x23
    bl "_objc_msgSend$status"
    cmp x0,#4
    cset w0,eq
    b.ne Lpack_wait_done
    cbz w22,Lpack_wait_done
    ldr x0,[x27,#32]
    str xzr,[x27,#32]
    bl _objc_release
    mov w0,#1
Lpack_wait_done:
    ldp x29,x30,[sp],#16
    ret
FUNC_END(nano_mtp_pack)

// Eight readers, disjoint 8 MiB blocks. All lanes join before binding.
.p2align 2
Lpack_read:
    stp x29,x30,[sp,#-64]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    mov x19,x0
    lsl x20,x1,#23
    ldp x21,x22,[x19,#8]
    ldr x23,[x19,#24]
Lread_block:
    subs x24,x23,x20
    b.ls Lread_end
    mov x8,#0x800000
    cmp x24,x8
    csel x24,x24,x8,lo
Lread_more:
    ldr w0,[x19,#32]
    add x1,x21,x20
    mov x2,x24
    add x3,x22,x20
    bl _pread
    tbnz x0,#63,Lread_errno
    cbz x0,Lread_fallback
    add x20,x20,x0
    subs x24,x24,x0
    b.ne Lread_more
    mov x8,#0x3800000
    add x20,x20,x8
    b Lread_block
Lread_errno:
    bl ___error
    ldr w8,[x0]
    cmp w8,#4
    b.eq Lread_more
Lread_fallback:
    mov w8,#1
    add x9,x19,#36
    stlr w8,[x9]
Lread_end:
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#64
    ret
