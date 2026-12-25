#include "../src/asm_macros.h"

// void nano_autoload_lane(Autoload *c, size_t lane), a dispatch_apply_f body.
// Takes chunks in order until none are left, c->stop is set, or a read fails.
// A chunk whose four sampled pages are resident is skipped, otherwise it is
// read through the page cache into this lane's scratch buffer. A chunk is
// never abandoned halfway on stop, so next always counts finished ones once
// all lanes have joined. Layout: nano_autoload.inc.
.equ AL_CHUNKS, 0
.equ AL_N,      8
.equ AL_NEXT,   12
.equ AL_STOP,   16
.equ AL_FAILED, 20
.equ AL_READ,   24
.equ AL_WARM,   32
.equ AL_BUFFER, 40
.equ AL_ROOM,   48
FUNC_START(nano_autoload_lane)
    stp x29,x30,[sp,#-96]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    mov x19,x0
    ldr x20,[x19,#AL_BUFFER]
    add x20,x20,x1,lsl #22
Lauto_next:
    add x9,x19,#AL_STOP
    ldar w8,[x9]
    cbnz w8,Lauto_exit
    add x9,x19,#AL_FAILED
    ldar w8,[x9]
    cbnz w8,Lauto_exit
    add x9,x19,#AL_NEXT
    mov w8,#1
Lauto_take:
    ldaxr w21,[x9]
    ldr w10,[x19,#AL_N]
    cmp w21,w10
    b.hs Lauto_none
    add w10,w21,w8
    stlxr w11,w10,[x9]
    cbnz w11,Lauto_take
    // Every 64th chunk asks whether memory is still plentiful.
    tst w21,#63
    b.ne Lauto_probe
    ldr x8,[x19,#AL_ROOM]
    blr x8
    cbnz w0,Lauto_probe
    mov w8,#2
    b Lauto_stop
Lauto_probe:
    ldr x8,[x19,#AL_CHUNKS]
    add x21,x8,x21,lsl #5
    ldp x22,x23,[x21]                   // mapping, file offset
    ldr x24,[x21,#16]                   // bytes
    mov w25,#0
Lauto_page:
    sub x8,x24,#1
    mul x8,x8,x25
    mov x9,#3
    udiv x8,x8,x9
    add x8,x8,x23
    and x8,x8,#-16384
    add x0,x22,x8
    mov x1,#16384
    add x2,sp,#80
    bl _mincore
    cbnz w0,Lauto_cold
    ldrb w8,[sp,#80]
    tbz w8,#0,Lauto_cold
    add w25,w25,#1
    cmp w25,#4
    b.lo Lauto_page
    add x9,x19,#AL_WARM
    b Lauto_count
Lauto_cold:
    mov x25,#0
Lauto_read:
    ldr w0,[x21,#24]
    add x1,x20,x25
    sub x2,x24,x25
    add x3,x23,x25
    bl _pread
    tbnz x0,#63,Lauto_errno
    cbz x0,Lauto_error
    add x25,x25,x0
    cmp x25,x24
    b.lo Lauto_read
    add x9,x19,#AL_READ
Lauto_count:
    ldxr x8,[x9]
    add x8,x8,x24
    stxr w10,x8,[x9]
    cbnz w10,Lauto_count
    b Lauto_next
Lauto_errno:
    bl ___error
    ldr w8,[x0]
    cmp w8,#4                           // EINTR
    b.eq Lauto_read
Lauto_error:
    mov w8,#1
Lauto_stop:
    add x9,x19,#AL_FAILED
    stlr w8,[x9]
    b Lauto_exit
Lauto_none:
    clrex
Lauto_exit:
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#96
    ret
FUNC_END(nano_autoload_lane)
