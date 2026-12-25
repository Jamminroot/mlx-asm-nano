#include "../asm_macros.h"

// NAS1, private single-worker channel. A short header or bad length loses
// framing: close the channel rather than treating payload bytes as a request.
#ifdef NANO_NATIVE_MTP
// The Rust frontend writes header and parts together. Read them in one
// operation when available. Retain any next frame in place until the
// consumer releases the previous request by calling nano_receive again.
.zerofill __DATA,__bss,Lwire_tail,16,3
#endif
.zerofill __DATA,__bss,Lwire_input,33554496,7
FUNC_START(nano_receive)
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    adrp x19,Lwire_input@PAGE
    add x19,x19,Lwire_input@PAGEOFF
    add x19,x19,#4                // 64-bit seed at offset 12
#ifdef NANO_NATIVE_MTP
    adrp x8,Lwire_tail@PAGE
    add x8,x8,Lwire_tail@PAGEOFF
    ldp x1,x20,[x8]
    cbz x20,Lwire_header
    stp xzr,xzr,[x8]
    // Forward copy to the aligned request base (ranges may overlap).
    mov x9,x19
    mov x10,x20
Lwire_shift:
    cmp x10,#16
    b.lo Lwire_bytes
    ldr q0,[x1],#16
    str q0,[x9],#16
    sub x10,x10,#16
    b Lwire_shift
Lwire_bytes:
    cbz x10,Lwire_header
    ldrb w11,[x1],#1
    strb w11,[x9],#1
    sub x10,x10,#1
    b Lwire_bytes
Lwire_header:
    cmp x20,#44
    b.hs Lwire_parse
    mov w21,#16384
    mov w22,#0
    b Lwire_read
Lwire_parse:
    ldp w8,w9,[x19]
    mov w10,#0x414e
    movk w10,#0x3153,lsl #16
    cmp w8,w10
    b.ne Lwire_stop
    mov w10,#0x2000000
    cmp w9,w10
    b.hi Lwire_stop
    add w21,w9,#44
    mov w22,#1
Lwire_body:
    cmp x20,x21
    b.lo Lwire_read
    b.eq Lwire_ready
    adrp x8,Lwire_tail@PAGE
    add x8,x8,Lwire_tail@PAGEOFF
    add x9,x19,x21
    sub x10,x20,x21
    stp x9,x10,[x8]
    b Lwire_ready
Lwire_read:
    mov w0,#0
    add x1,x19,x20
    sub x2,x21,x20
    bl _read
    cbz x0,Lwire_stop
    tbnz x0,#63,Lwire_errno
    add x20,x20,x0
    cbz w22,Lwire_header
    b Lwire_body
#else
    mov x20,x19
    mov w21,#44
    mov w22,#0
Lwire_read:
    mov w0,#0
    mov x1,x20
    mov w2,w21
    bl _read
    cbz x0,Lwire_stop
    tbnz x0,#63,Lwire_errno
    add x20,x20,x0
    subs w21,w21,w0
    b.ne Lwire_read
    cbnz w22,Lwire_ready
    ldp w8,w21,[x19]
    mov w9,#0x414e
    movk w9,#0x3153,lsl #16
    cmp w8,w9
    b.ne Lwire_stop
    mov w9,#0x2000000
    cmp w21,w9
    b.hi Lwire_stop
    mov w22,#1
    cbnz w21,Lwire_read
#endif
Lwire_ready:
    mov x0,x19
    b Lwire_return
Lwire_errno:
    bl ___error
    ldr w8,[x0]
    cmp w8,#4
    b.eq Lwire_read
Lwire_stop:
    mov x0,#0
Lwire_return:
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#48
    ret
FUNC_END(nano_receive)

// A batch of up to 8 raw token frames, no UTF-8 conversion. A token may
// end halfway through a scalar; the Rust decoder carries the partial bytes.
FUNC_START(nano_raw_frames)
    ldp x5,x6,[x0]
    cbz w3,Lraw_done
Lraw_next:
    ldr w7,[x1],#4
    cmp w7,w4
    b.eq Lraw_skip
    add x8,x6,w7,uxtw #2
    ldp w9,w10,[x8]
    sub w10,w10,w9
    stp w7,w10,[x2],#8
    add x8,x5,x9
    cmp w10,#16
    b.lo Lraw_tail
Lraw_vec:
    ldr q0,[x8],#16
    str q0,[x2],#16
    sub w10,w10,#16
    cmp w10,#16
    b.hs Lraw_vec
Lraw_tail:
    tbz w10,#3,1f
    ldr x11,[x8],#8
    str x11,[x2],#8
1:  tbz w10,#2,2f
    ldr w11,[x8],#4
    str w11,[x2],#4
2:  tbz w10,#1,3f
    ldrh w11,[x8],#2
    strh w11,[x2],#2
3:  tbz w10,#0,Lraw_skip
    ldrb w11,[x8]
    strb w11,[x2],#1
Lraw_skip:
    subs w3,w3,#1
    b.ne Lraw_next
Lraw_done:
    mov x0,x2
    ret
FUNC_END(nano_raw_frames)
