// Darwin file boundary for Nano. Private writable mappings preserve
// Metal's no-copy buffer contract without modifying either GGUF shard.
#include "../asm_macros.h"
#ifdef NANO_NATIVE_MTP
// Use the descriptor of the mapping itself for direct sparse reads.
// A second open by name could silently read a replacement file.
FUNC_START(nano_gguf_keep)
    b Lgg_open
FUNC_END(nano_gguf_keep)
#endif
FUNC_START(gguf_open)
    mov x2,#0
Lgg_open:
    stp x29,x30,[sp,#-64]!
    str x2,[sp,#48]
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    mov x19,x0
    bl Lgg_clear
    mov x0,x1
    mov w1,#0
    bl _open
    tbnz w0,#31,Lgg_error
    mov w20,w0
    mov x1,#0
    mov w2,#2                      // SEEK_END
    bl _lseek
    cmp x0,#24
    b.lt Lgg_short
    mov x21,x0
    mov x0,#0
    mov x1,x21
    mov w2,#3                      // PROT_READ | PROT_WRITE
    mov w3,#2                      // MAP_PRIVATE
    mov w4,w20
    mov x5,#0
    bl _mmap
    mov x22,x0
    cmn x22,#1
    b.eq Lgg_short
    ldr x8,[sp,#48]
    cbnz x8,Lgg_parse
    mov w0,w20
    bl _close
Lgg_parse:
    mov x0,x19
    mov x1,x22
    mov x2,x21
    bl _nano_gguf_parse
    cbz w0,Lgg_ok
    mov x0,x19
    bl _gguf_close
    ldr x8,[sp,#48]
    cbnz x8,Lgg_short
    b Lgg_error
Lgg_ok:
    ldr x8,[sp,#48]
    cbz x8,Lgg_return
    str w20,[x8]
    b Lgg_return
Lgg_short:
    mov w0,w20
    bl _close
Lgg_error:
    mov w0,#-1
Lgg_return:
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#64
    ret
FUNC_END(gguf_open)

FUNC_START(gguf_close)
    cbz x0,Lgg_null
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    mov x19,x0
    ldp x20,x21,[x19,#184]
    cbz x21,Lgg_tables
    cbz x20,Lgg_array
Lgg_names:
    sub x20,x20,#1
    add x8,x21,x20,lsl #6
    ldr x0,[x8]
    cbz x0,Lgg_next
    bl _free
Lgg_next:
    cbnz x20,Lgg_names
Lgg_array:
    mov x0,x21
    bl _free
Lgg_tables:
    mov x22,#96
Lgg_table:
    ldr x0,[x19,x22]
    cbz x0,Lgg_advance
    bl _free
Lgg_advance:
    add x22,x22,#8
    cmp x22,#120                   // n_merges is not a pointer
    b.ne Lgg_more
    add x22,x22,#8
Lgg_more:
    cmp x22,#144
    b.lo Lgg_table
    ldp x0,x1,[x19]
    cbz x0,Lgg_clear_file
    cmn x0,#1
    b.eq Lgg_clear_file
    bl _munmap
Lgg_clear_file:
    mov x0,x19
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#48
Lgg_clear:
    movi v0.16b,#0
    .rept 6
    stp q0,q0,[x0],#32
    .endr
    str xzr,[x0]
Lgg_null:
    ret
FUNC_END(gguf_close)

FUNC_START(gguf_find_tensor)
    ldp x2,x3,[x0,#184]
    cbz x2,Lgg_missing
Lgg_find:
    ldr x4,[x3]
    mov x5,x1
Lgg_compare:
    ldrb w6,[x4],#1
    ldrb w7,[x5],#1
    cmp w6,w7
    b.ne Lgg_skip
    cbnz w6,Lgg_compare
    mov x0,x3
    ret
Lgg_skip:
    add x3,x3,#64
    subs x2,x2,#1
    b.ne Lgg_find
Lgg_missing:
    mov x0,#0
    ret
FUNC_END(gguf_find_tensor)

FUNC_START(gguf_tensor_data)
    ldr x2,[x0,#16]
    ldr x3,[x1,#56]
    ldr x0,[x0]
    add x0,x0,x2
    add x0,x0,x3
    ret
FUNC_END(gguf_tensor_data)
