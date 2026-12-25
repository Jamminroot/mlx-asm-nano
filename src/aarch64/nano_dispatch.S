#include "../asm_macros.h"

// Walk a contiguous graph slice and its optional replacement head. Keep
// pending barriers across elided index kernels and the head transition.
FUNC_START(nano_range)
    stp x29,x30,[sp,#-96]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    mov x20,x1
    ldp x21,x22,[x20]
    ldr x23,[x20,#16]
    ldp w24,w25,[x20,#48]
    mov w26,#0
    ldr w27,[x20,#56]
    ldr x28,[x20,#32]
#ifdef NANO_NATIVE_MTP
    mov x27,#0                  // last pipeline on this encoder, local to range
#endif
Lrange_loop:
    cmp x21,x22
    b.lo Lrange_step
    cbz x23,Lrange_ok
    mov x21,x23
    ldr x22,[x20,#24]
    mov x23,#0
    b Lrange_loop
Lrange_step:
    ldr w8,[x21,#12]
    cbz w8,Lrange_next
    ldrb w8,[x21,#29]
#ifdef NANO_NATIVE_MTP
    ldr w10,[x20,#56]
    cmp w8,#0
    csel w26,w10,w26,eq
#else
    cmp w8,#0
    csel w26,w27,w26,eq
#endif
    ldr x9,[x21]
    mov w3,#0
    cmp w24,#2048
    b.hi Lrange_long
    cmp x9,x28
    b.eq Lrange_next
    ldrb w8,[x21,#28]
    cbz w8,Lrange_tap
    ldr w8,[x20,#60]
    cbnz w8,Lrange_next
    b Lrange_tap
Lrange_long:
    add w8,w24,#3
    lsr w8,w8,#2
    cmp x9,x28
    csel w3,w8,wzr,eq
Lrange_tap:
    mov x6,#0
    ldr w8,[x20,#64]
    cbz w8,Lrange_send
    ldr x10,[x20,#40]
    cmp x9,x10
    b.ne Lrange_send
#ifdef NANO_NATIVE_MTP
    cmn w8,#1
    b.eq Lrange_next
#endif
    subs w8,w24,w8
    b.lo Lrange_bad
    cmp w8,#512
    b.hi Lrange_bad
    subs w8,w8,w25
    b.lo Lrange_bad
    ldr w10,[x21,#20]
    cmp w10,#3
    b.lo Lrange_bad
    mov w10,#30720
    mul w6,w8,w10
Lrange_send:
    mov x0,x19
    mov x1,x21
    mov w2,w25
    mov w4,w26
    mov x5,#0
    mov w7,#1
    ldr w8,[x20,#68]
    cbz w8,Lrange_call
#ifdef NANO_NATIVE_MTP
    cmn w8,#1
    b.ne Lrange_probe
    ldr x9,[x20,#80]
    cmp x21,x9
    b.ne Lrange_call
    adrp x8,_nano_mtp_host@PAGE
    add x8,x8,_nano_mtp_host@PAGEOFF
    ldr x1,[x8,#64]
    b Lrange_call
Lrange_probe:
#endif
    ldr w9,[x21,#8]
    cmp w8,w9
    cinc w7,w7,eq
Lrange_call:
#ifdef NANO_NATIVE_MTP
    // Barriers preserve state. Compare after substituting the linear head.
    ldr x8,[x1]
    cmp w7,#1
    ccmp x8,x27,#0,eq
    mov x27,x8
    csel w7,wzr,w7,eq
#endif
    bl _nano_dispatch
    mov w26,#0
Lrange_next:
    add x21,x21,#224
    b Lrange_loop
Lrange_bad:
    mov w0,#0
    b Lrange_out
Lrange_ok:
    mov w0,#1
Lrange_out:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#96
    ret
FUNC_END(nano_range)

// nano_dispatch(encoder, step, width, scoreGroups, barrierScope,
//               firstOffset, tapOffset, repeats). The encoder retains its
// bindings; the caller owns buffers until the command completes. Use one
// ranged binding instead of a selector call per argument.
FUNC_START(nano_dispatch)
    stp x29,x30,[sp,#-64]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    sub sp,sp,#176
    mov x19,x0
    mov x20,x1
    mov w21,w2
    mov w22,w3
    mov w23,w7
    ldr w24,[x20,#20]
    add x8,x20,#32
    mov x9,sp
    add x10,sp,#64
    mov w11,w24
    cbz w11,Ldispatch_barrier
Ldispatch_args:
    ldp x12,x13,[x8],#24
    str x12,[x9],#8
    str x13,[x10],#8
    subs w11,w11,#1
    b.ne Ldispatch_args
    ldr x8,[sp,#64]
    add x8,x8,x5
    str x8,[sp,#64]
    cbz x6,Ldispatch_barrier
    ldr x8,[sp,#80]
    add x8,x8,x6
    str x8,[sp,#80]
Ldispatch_barrier:
    cbz w4,Ldispatch_pipeline
    mov w2,w4
    bl "_objc_msgSend$memoryBarrierWithScope:"
Ldispatch_pipeline:
#ifdef NANO_NATIVE_MTP
    // Internal repeat=0 means dispatch once with the already bound pipeline.
    cbnz w23,Ldispatch_new
    mov w23,#1
    b Ldispatch_buffers
Ldispatch_new:
#endif
    mov x0,x19
    ldr x2,[x20]
    bl "_objc_msgSend$setComputePipelineState:"
Ldispatch_buffers:
    cbz w24,Ldispatch_grid
    mov x0,x19
    mov x2,sp
    add x3,sp,#64
    mov x4,#0
    mov w5,w24
    bl "_objc_msgSend$setBuffers:offsets:withRange:"
Ldispatch_grid:
    ldp w8,w10,[x20,#12]          // threads, group
    udiv w8,w8,w10
    cmp w22,#0
    csel w8,w8,w22,eq
    mov w9,#1
    ldr w11,[x20,#24]
    cbz w11,Ldispatch_run
    cmp w11,#1
    b.ne Ldispatch_dense
    mov w9,w21
    b Ldispatch_run
Ldispatch_dense:
    cmp w11,#2
    b.ne Ldispatch_expert
    add w9,w21,#31
    lsr w9,w9,#5
    b Ldispatch_run
Ldispatch_expert:
    mov w12,#10
    mul w12,w21,w12
    cmp w11,#3
    b.ne Ldispatch_draft
    mov w9,#512
    cmp w12,w9
    csel w9,w12,w9,lo
    add w9,w9,w12,lsr #4
    b Ldispatch_run
Ldispatch_draft:
    cmp w11,#4
    b.ne Ldispatch_four
    add w9,w21,#15
    lsr w9,w9,#4
    b Ldispatch_run
Ldispatch_four:
    cmp w11,#5
    b.ne Ldispatch_route
    mov w9,#4
    b Ldispatch_run
Ldispatch_route:
    cmp w11,#6
    b.ne Ldispatch_rows
    mov w10,w12
    b Ldispatch_run
Ldispatch_rows:
    lsr w8,w8,#3
    mul w8,w8,w21
Ldispatch_run:
    // Darwin passes both 24-byte MTLSize arguments indirectly. A callee
    // may overwrite their storage, so rebuild for the optional profile pass.
    mov x11,#1
    stp x8,x9,[sp,#128]
    stp x11,x10,[sp,#144]
    stp x11,x11,[sp,#160]
    mov x0,x19
    add x2,sp,#128
    add x3,sp,#152
    bl "_objc_msgSend$dispatchThreadgroups:threadsPerThreadgroup:"
    subs w23,w23,#1
    b.ne Ldispatch_grid
    mov sp,x29
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#64
    ret
FUNC_END(nano_dispatch)

// nano_emit(tek, rows, wire, n, eos, binary): one framed batch per write.
// Respect positive short writes and retry only Darwin EINTR.
FUNC_START(nano_emit)
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    str x21,[sp,#32]
    mov x19,x2
    mov w21,#0
    cbnz w5,Lemit_binary
    bl _tek_frames
    b Lemit_write
Lemit_binary:
    bl _nano_raw_frames
Lemit_write:
    mov x20,x0
Lemit_more:
    subs x2,x20,x19
    b.eq Lemit_done
    b.lo Lemit_fail
    mov w0,#1
    mov x1,x19
    add w21,w21,#1
    bl _write
    cmp x0,#0
    b.eq Lemit_fail
    b.lt Lemit_errno
    add x19,x19,x0
    b Lemit_more
Lemit_errno:
    bl ___error
    ldr w8,[x0]
    cmp w8,#4
    b.eq Lemit_more
Lemit_fail:
    mov w21,#-1
Lemit_done:
    mov w0,w21
    ldr x21,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#48
    ret
FUNC_END(nano_emit)

// Same short-write handling for the 8-byte control records.
FUNC_START(nano_control)
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    str x21,[sp,#32]
    stp w0,w1,[sp,#40]
    add x19,sp,#40
    add x20,sp,#48
    mov w21,#0
    b Lemit_more
FUNC_END(nano_control)

// nano_waves(dst, snapshot, count, route, shared, latent, initial).
// Merge the attention/shared and expert chains in dependency waves.
// Offsets are relative to Q. A zero-thread placeholder must never reappear
// as a dispatch. x0..x6 are inputs; x7/x8/x9 index main/expert/output.
FUNC_START(nano_waves)
    mov w7,#0
    mov w8,#0
    mov w9,#0
    mov w10,#224
    sub w11,w4,w3
Lwave_start:
    mov w12,w9
Lwave_scan:
    cmp w7,w3
    csel w7,w4,w7,eq
    cmp w7,w2
    b.hs Lwave_expert
    umaddl x13,w7,w10,x1
    ldr w14,[x13,#12]
    cbz w14,Lwave_skip
    sub w14,w9,w12
    cmp w14,w6
    b.lo Lwave_main
    ldrb w14,[x13,#29]
    cbz w14,Lwave_expert
Lwave_main:
    mov w15,#0
    b Lwave_copy
Lwave_skip:
    add w7,w7,#1
    b Lwave_scan
Lwave_expert:
    cmp w8,w11
    b.hs Lwave_end
    // Expert order: router, latent, selection, [group], up, down...
    mov w14,w8
    cbz w8,Lwave_slot
    sub w16,w8,#1
    cmp w8,w5
    csel w14,w16,w8,ls
    cmp w8,#1
    csel w14,w5,w14,eq
Lwave_slot:
    add w14,w14,w3
    umaddl x13,w14,w10,x1
    mov w15,#1
Lwave_copy:
    umaddl x14,w9,w10,x0
    .irp offset,0,32,64,96,128,160,192
    ldp q0,q1,[x13,#\offset]
    stp q0,q1,[x14,#\offset]
    .endr
    cmp w9,w12
    b.eq Lwave_first
    mov w16,#1
    strb w16,[x14,#29]
Lwave_first:
    add w9,w9,#1
    cbnz w15,Lwave_routed
    add w7,w7,#1
    b Lwave_scan
Lwave_routed:
    add w8,w8,#1
    cmp w8,#1
    b.eq Lwave_expert
Lwave_end:
    mov w6,#1
    cmp w7,w2
    b.lo Lwave_start
    cmp w8,w11
    b.lo Lwave_start
Lwave_clear:
    cmp w9,w2
    b.hs Lwave_done
    umaddl x13,w9,w10,x0
    str wzr,[x13,#12]
    add w9,w9,#1
    b Lwave_clear
Lwave_done:
    ret
FUNC_END(nano_waves)
