#include "../asm_macros.h"

// Assemble the selected Metal sources once, from the executable's read-only
// image. The embedded include is replaced before the Metal API sees it.
FUNC_START(nano_shaders)
    stp x29,x30,[sp,#-80]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    and w19,w0,#127
    adrp x20,Lmetal_data@PAGE
    add x20,x20,Lmetal_data@PAGEOFF
    adrp x21,Lmetal_end@PAGE
    add x21,x21,Lmetal_end@PAGEOFF
    sub x8,x21,x20
    cmp x8,#48,lsl #12
    b.hs Lmetal_error
    adrp x22,Lmetal_out@PAGE
    add x22,x22,Lmetal_out@PAGEOFF
    mov x23,x22
    mov x24,x20
    adrp x9,Lmetal_include@PAGE
    add x9,x9,Lmetal_include@PAGEOFF
    ldp x10,x11,[x9]
    ldur x12,[x9,#11]
    ldur x13,[x9,#19]
    adrp x9,Lmetal_fp4@PAGE
    add x9,x9,Lmetal_fp4@PAGEOFF
    sub x9,x9,#27
Lmetal_scan:
    cmp x24,x9
    b.hi Lmetal_error
    ldr x8,[x24]
    cmp x8,x10
    b.ne Lmetal_next
    ldr x8,[x24,#8]
    cmp x8,x11
    b.ne Lmetal_next
    ldur x8,[x24,#11]
    cmp x8,x12
    b.ne Lmetal_next
    ldur x8,[x24,#19]
    cmp x8,x13
    b.eq Lmetal_match
Lmetal_next:
    add x24,x24,#1
    b Lmetal_scan
Lmetal_match:
    mov x0,x22
    mov x1,x20
    sub x2,x24,x20
    add x22,x22,x2
    bl _nano_copy
    adrp x21,Lmetal_offsets@PAGE
    add x21,x21,Lmetal_offsets@PAGEOFF
    ldp w8,w9,[x21]
    add x20,x21,w8,sxtw
    mov x1,x20
    mov x0,x22
    sub w2,w9,w8
    add x22,x22,x2
    bl _nano_copy
    add x1,x24,#27
    sub x2,x20,x1
    mov x0,x22
    add x22,x22,x2
    bl _nano_copy
    add x20,x21,#4
Lmetal_flags:
    cbz w19,Lmetal_done
    tbz w19,#0,Lmetal_skip
    ldp w8,w9,[x20]
    add x1,x21,w8,sxtw
    sub w2,w9,w8
    mov x0,x22
    add x22,x22,x2
    bl _nano_copy
Lmetal_skip:
    add x20,x20,#4
    lsr w19,w19,#1
    b Lmetal_flags
Lmetal_done:
    strb wzr,[x22]
    mov x0,x23
    b Lmetal_return
Lmetal_error:
    mov x0,#0
Lmetal_return:
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#80
    ret
FUNC_END(nano_shaders)
.section __TEXT,__const
Lmetal_include: .ascii "#include \"nano_mxfp4.metal\""
Lmetal_data:
    .ascii "#define MAX_BATCH 512\n"
    .incbin "src/metal/nano.metal"
Lmetal_fp4:
    .incbin "src/metal/nano_mxfp4.metal"
Lmetal_mqa:
    .byte 10
    .incbin "src/metal/nano_mqa.metal"
Lmetal_expert:
    .byte 10
    .incbin "src/metal/nano_expert.metal"
Lmetal_dense:
    .byte 10
    .incbin "src/metal/nano_dense.metal"
Lmetal_escape:
    .byte 10
    .incbin "src/metal/nano_escape.metal"
Lmetal_draft:
    .byte 10
    .incbin "src/metal/nano_draft.metal"
    .byte 10
    .incbin "src/metal/nano_gqa.metal"
#ifdef NANO_MTP_EMBED
    .byte 10
    .incbin "bench/nano_mtp.metal"
    .byte 10
    .incbin "bench/nano_mtp_sync.metal"
    .byte 10
    .incbin "bench/nano_fork_select.metal"
    .byte 10
    .incbin "bench/nano_fork_high.metal"
    .byte 10
    .incbin "bench/nano_yield957.metal"
    .byte 10
    .incbin "bench/nano_long41.metal"
#ifdef NANO_NATIVE_MTP
    .byte 10
    .incbin "bench/nano_fast43.metal"
    .byte 10
    .incbin "bench/nano_quant43.metal"
#endif
#endif
Lmetal_sparse:
    .byte 10
    .incbin "src/metal/nano_sparse.metal"
Lmetal_head:
    .byte 10
    .incbin "src/metal/nano_head6.metal"
#ifdef NANO_NATIVE_MTP
    .byte 10
    .incbin "bench/nano_vhead.metal"
#endif
Lmetal_end:
.p2align 2
Lmetal_offsets:
    .long Lmetal_fp4-Lmetal_offsets,Lmetal_mqa-Lmetal_offsets
    .long Lmetal_expert-Lmetal_offsets
    .long Lmetal_dense-Lmetal_offsets,Lmetal_escape-Lmetal_offsets
    .long Lmetal_draft-Lmetal_offsets,Lmetal_sparse-Lmetal_offsets
    .long Lmetal_head-Lmetal_offsets,Lmetal_end-Lmetal_offsets
.zerofill __DATA,__bss,Lmetal_out,196608,4
