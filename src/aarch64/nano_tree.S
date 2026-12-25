#include "../asm_macros.h"

// nano_tree_run(queue, ranges[7], position, cycles, flags).
// Each range has the same bindings for this request. Only the context
// bound changes per cycle. Keep command objects in the caller's pool.
// Flags: early draft commit, concurrent verifier, concurrent compaction.
#ifdef NANO_NATIVE_MTP
// {retained command or 0, largest context end it can serve, on, used, made}
.globl _nano_tree_next
.zerofill __DATA,__bss,_nano_tree_next,24,3
.macro next reg
    adrp \reg,_nano_tree_next@PAGE
    add \reg,\reg,_nano_tree_next@PAGEOFF
.endm
// The request is over; its prepared command was never committed.
FUNC_START(nano_tree_forget)
    next x8
    ldr x0,[x8]
    str xzr,[x8]
    b _objc_release             // nil is fine
FUNC_END(nano_tree_forget)
#endif

FUNC_START(nano_tree_run)
    stp x29,x30,[sp,#-128]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    mov x20,x1
    mov w21,w2
    mov w22,w3
    mov w23,w4
    sub w8,w22,#1
    cmp w8,#1
    b.hi Ltree_fail
    add x28,sp,#96
Ltree_cycle:
    add w21,w21,#4
    mov w24,#0
    mov x25,x20
#ifdef NANO_NATIVE_MTP
    // Everything after the proposal may be encoded already.
    next x8
    ldr x26,[x8]
    cbz x26,Ltree_cmd
    str xzr,[x8]
    ldp w9,w10,[x8,#8]
    cbz w10,Ltree_stale
    cmp w22,#1
    b.ne Ltree_stale
    cmp w21,w9                  // the bound covers this end
    b.hi Ltree_stale
    mov w10,#2048               // and lies on the same side of the index
    cmp w9,w10
    ccmp w21,w10,#2,hi
    b.hi Ltree_ready
Ltree_stale:
    mov x0,x26
    bl _objc_release
    b Ltree_cmd
Ltree_ready:
    ldr w9,[x8,#16]
    add w9,w9,#1
    str w9,[x8,#16]
    mov x0,x26
    bl _objc_autorelease
    mov x25,x26                 // prepared
    mov x0,x19
    bl "_objc_msgSend$commandBufferWithUnretainedReferences"
    cbz x0,Ltree_fail
    mov x26,x0
    bl "_objc_msgSend$computeCommandEncoder"
    cbz x0,Ltree_fail
    mov x27,x0
    sub w1,w21,#4
    bl _nano_mtp_propose
    cbz w0,Ltree_fail
    mov x0,x27
    bl "_objc_msgSend$endEncoding"
    mov x0,x26
    bl "_objc_msgSend$commit"
    mov x0,x25
    bl "_objc_msgSend$commit"
    stp x26,x25,[x28],#16
    mov w22,#0
    b Ltree_ahead
#endif
Ltree_cmd:
    mov x0,x19
    bl "_objc_msgSend$commandBufferWithUnretainedReferences"
    cbz x0,Ltree_fail
    mov x26,x0
    str x26,[x28],#8
    cbz w24,Ltree_serial
    tbnz w23,#1,Ltree_concurrent
Ltree_serial:
    mov x0,x26
    bl "_objc_msgSend$computeCommandEncoder"
    b Ltree_encoder
Ltree_concurrent:
    mov x0,x26
    mov x2,#1
    bl "_objc_msgSend$computeCommandEncoderWithDispatchType:"
Ltree_encoder:
#ifdef NANO_NATIVE_MTP
    cbz x0,Ltree_unopened
#else
    cbz x0,Ltree_fail
#endif
    mov x27,x0
#ifdef NANO_NATIVE_MTP
    cbnz w24,Ltree_range
    sub w1,w21,#4
    bl _nano_mtp_propose
    cbz w0,Ltree_fail
    add x25,x20,#144
    mov w24,#2
    b Ltree_verify
#endif
Ltree_range:
    str w21,[x25,#48]
    mov x0,x27
    mov x1,x25
    bl _nano_range
#ifdef NANO_NATIVE_MTP
    cbz w0,Ltree_unfinished
#else
    cbz w0,Ltree_fail
#endif
    add x25,x25,#72
    add w24,w24,#1
    cmp w24,#2
    b.lo Ltree_range
    b.eq Ltree_verify
    cmp w24,#3
    b.eq Ltree_draw
    cmp w24,#4
    b.eq Ltree_compact
    cmp w24,#5
    b.eq Ltree_context
    cmp w24,#7
    b.lo Ltree_range
    b Ltree_submit
Ltree_verify:
    tbnz w23,#0,Ltree_submit
    tbz w23,#1,Ltree_range
    b Ltree_to_concurrent
Ltree_draw:
    tbz w23,#1,Ltree_range
    b Ltree_to_serial
Ltree_compact:
    tbz w23,#2,Ltree_range
Ltree_to_concurrent:
    mov x0,x27
    bl "_objc_msgSend$endEncoding"
    b Ltree_concurrent
Ltree_context:
    tbz w23,#2,Ltree_range
Ltree_to_serial:
    mov x0,x27
    bl "_objc_msgSend$endEncoding"
    b Ltree_serial
Ltree_submit:
    mov x0,x27
    bl "_objc_msgSend$endEncoding"
#ifdef NANO_NATIVE_MTP
    cbz w22,Ltree_keep
#endif
    mov x0,x26
    bl "_objc_msgSend$commit"
    cmp w24,#2
    b.eq Ltree_cmd
    subs w22,w22,#1
    b.ne Ltree_cycle
#ifdef NANO_NATIVE_MTP
Ltree_ahead:
    // The GPU is busy with this cycle. The next one starts one to four rows
    // further, so it ends at w21+1..w21+4. Its command is not committed here.
    next x8
    ldr w9,[x8,#12]
    cbz w9,Ltree_wait
    and w9,w23,#3
    cmp w9,#2                   // one command, concurrent verifier
    b.ne Ltree_wait
    add w9,w21,#4
    cmp w9,#16,lsl #12
    b.hi Ltree_wait
    mov w21,w9
    mov x0,x19
    bl "_objc_msgSend$commandBufferWithUnretainedReferences"
    cbz x0,Ltree_wait           // optional: the next cycle encodes it all
    mov x26,x0
    add x25,x20,#144
    mov w24,#2
    b Ltree_concurrent          // back at Ltree_submit with w22=0
Ltree_keep:
    mov x0,x26
    bl _objc_retain
    next x8
    str x0,[x8]
    ldr w9,[x8,#20]
    add w9,w9,#1
    str w21,[x8,#8]
    str w9,[x8,#20]
    b Ltree_wait
    // w22 is zero only while preparing. Drop that command, uncommitted and
    // with its encoder closed, and wait for the current cycle as usual.
Ltree_unfinished:
    cbnz w22,Ltree_fail
    mov x0,x27
    bl "_objc_msgSend$endEncoding"
Ltree_unopened:
    cbnz w22,Ltree_fail
Ltree_wait:
#endif
    // Wait on the newest submission first. Earlier completions are usually
    // visible already, but inspect every status before accepting any rows.
    add x20,sp,#96
Ltree_check:
    ldr x26,[x28,#-8]!
    mov x0,x26
    bl "_objc_msgSend$waitUntilCompleted"
    mov x0,x26
    bl "_objc_msgSend$status"
    cmp x0,#4
    b.ne Ltree_fail
    cmp x28,x20
    b.hi Ltree_check
    mov w0,#1
    b Ltree_exit
Ltree_fail:
    mov w0,#0
Ltree_exit:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#128
    ret
FUNC_END(nano_tree_run)
