#include "../asm_macros.h"

// Slots 0..20 are the immutable scratch set. Slots 21/22 are K and V
// views into QKV, 23..25 are transient weights, 26/27 are layer state.
// Arg copies are required: Darwin passes a 24-byte Ref by indirect value.
.macro LREF slot, index
    add x9,x20,#(\slot)*24
    ldp x10,x11,[x9]
    ldr x12,[x9,#16]
    add x\index,x26,#(\index)*24
    stp x10,x11,[x\index]
    str x12,[x\index,#16]
.endm
.macro LCALL offset
    ldr x8,[x19,#\offset]
    blr x8
.endm
.macro LWEIGHT slot,key,k,n
    adr x0,\key
    mov w1,#0
    mov w2,#\k
    mov w3,#\n
    mov w4,#1
    add x8,x20,#(\slot)*24
    ldr x9,[x19,#48]
    blr x9
.endm
.macro LMAT key,src,dst,k,n
    adr x0,\key
    LREF \src,1
    LREF \dst,2
    mov w3,#\k
    mov w4,#\n
    LCALL 56
.endm
.macro LSTEP op,threads,group,count,kind
    ldr x1,[x19,#128+(\op)*8]
    mov w2,#\threads
    mov w3,#\group
    mov w5,#\count
    mov w6,#\kind
    bl Lcompile_step
.endm
.macro LSPAN offset
    ldr x8,[x21,#32]
    ldr x9,[x21,#16]
    add x8,x8,#0x70,lsl #12
    add x9,x9,#0x70,lsl #12
    ldr w8,[x8]
    ldr w9,[x9]
    str w8,[x27,#\offset]
    str w9,[x27,#960+\offset]
.endm
FUNC_START(nano_layers)
    stp x29,x30,[sp,#-304]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    mov x19,x0
    ldp x20,x21,[x19]
    mov w22,#0
    mov w25,#0
    add x26,sp,#96
    ldr x27,[x19,#24]
    ldr w28,[x19,#120]
    ldr x8,[x19,#16]
    mov w9,#-1
    str w9,[x8]
    adr x23,Lcompile_buffers
    bl Lcompile_alloc
    ldr w8,[x19,#348]
    str w8,[x20,#1032]
    cbnz w8,Lcompile_sparse
    add x9,x20,#912
    stp xzr,xzr,[x9]
    stp xzr,xzr,[x9,#16]
    stp xzr,xzr,[x9,#32]
    stp xzr,xzr,[x9,#48]
    str xzr,[x9,#64]
    b Lcompile_embedding
Lcompile_sparse:
    bl Lcompile_alloc
    ldr x0,[x20,#960]
    bl "_objc_msgSend$contents"
    mov w8,#0
Lcompile_identity:
    str w8,[x0,x8,lsl #2]
    add w8,w8,#1
    cmp w8,#10
    b.lo Lcompile_identity
Lcompile_embedding:
    adr x0,Lname_embedding
    add x8,x20,#672
    bl Lcompile_vocab
    adr x0,Lname_output
    add x8,x20,#696
    bl Lcompile_vocab
    mov w0,#3
    add x8,x20,#720
    ldr x9,[x19,#96]
    blr x9
    tbz w28,#2,Lcompile_embed
    LREF 28,0
    LREF 29,1
    LCALL 264
    ldr w8,[x19,#124]
    cbz w8,Lcompile_embed
    mov w0,#48
    ldr x8,[x19,#320]
    ldr x9,[x19,#96]
    blr x9
Lcompile_embed:
    ldr x0,[x20,#720]
    bl "_objc_msgSend$contents"
    mov w8,#3072
    mov w9,#262144
    stp w8,w9,[x0]
    str w9,[x0,#8]
    LREF 28,0
    LREF 0,1
    LREF 20,2
    LSTEP 14,3072,256,3,0
    adr x23,Lcompile_attn_buffers
    bl Lcompile_alloc
    ldr x0,[x20,#336]
    str x0,[x20,#984]
    str x0,[x20,#1008]
    ldr x8,[x20,#352]
    str x8,[x20,#1000]
    str x8,[x20,#1024]
    str xzr,[x20,#1016]
    ldr w8,[x19,#344]
    mov w9,#983040
    umull x10,w8,w9
    str x10,[x20,#992]
    mov w9,#5120
    umaddl x24,w8,w9,x10
    bl "_objc_msgSend$length"
    cmp x0,x24
    b.lo Lcompile_error
    bl Lcompile_alloc
Lcompile_layer:
    ldr x8,[x19,#16]
    str w22,[x8]
    tbz w28,#2,Lcompile_lookup
    cmp w22,#1
    ccmp w22,#11,#4,ne
    ccmp w22,#20,#4,ne
    ccmp w22,#30,#4,ne
    b.ne Lcompile_lookup
    LWEIGHT 23,Lname_read,3,1
    adr x0,Lname_norm
    bl Lcompile_tap
    add w25,w25,#1
Lcompile_lookup:
    adr x0,Lname_moe
    mov x1,#0
    LCALL 40
    cmp x0,#0
    cset w23,ne
    adr x0,Lname_a
    mov x1,#0
    LCALL 40
    cmp x0,#0
    cset w24,ne
    LWEIGHT 23,Lname_read,3,1
    LWEIGHT 24,Lname_norm,3072,1
    LREF 0,0
    LREF 23,1
    LREF 24,2
    LREF 1,3
    LSTEP 0,256,256,4,0
    cbz w23,Lcompile_qkv
    LWEIGHT 23,Lname_moe,3,1
    LWEIGHT 24,Lname_pre,3072,1
    LREF 0,0
    LREF 23,1
    LREF 24,2
    LREF 2,3
    LSTEP 0,256,256,4,0
Lcompile_qkv:
    stp xzr,xzr,[x27]
    add x8,x27,#960
    stp xzr,xzr,[x8]
    stp w24,w23,[x27,#16]
    stp w24,w23,[x8,#16]
    LSPAN 0
    ldr x8,[x20,#72]
    ldr x9,[x20,#88]
    mov w10,#12288
    mov w11,#49152
    cbnz w24,Lcompile_views
    mov w10,#16384
    mov w11,#17408
Lcompile_views:
    add x12,x20,#504
    stp x8,x10,[x12]
    stp x9,x8,[x12,#16]
    stp x11,x9,[x12,#32]
    cbz w24,Lcompile_attn
    LMAT Lname_q,1,3,3072,3072
    LMAT Lname_k,1,21,3072,9216
    LMAT Lname_v,1,22,3072,4608
    LREF 1,0
    LREF 5,1
    LREF 6,2
    LREF 7,3
    LCALL 64
    LWEIGHT 23,Lname_conv,4,16896
    mov w0,#50688
    add x8,x20,#624
    ldr x9,[x19,#88]
    blr x9
    LREF 3,0
    LREF 23,1
    LREF 26,2
    LREF 20,3
    LSTEP 1,16896,256,4,4
    LWEIGHT 23,Lname_dt,24,1
    LWEIGHT 24,Lname_a,24,1
    mov w0,#196608
    add x8,x20,#648
    ldr x9,[x19,#88]
    blr x9
    LREF 3,0
    LREF 6,1
    LREF 7,2
    LREF 23,3
    LREF 24,4
    LREF 27,5
    LREF 16,6
    LREF 20,7
    LSTEP 2,49152,128,8,5
    LWEIGHT 23,Lname_ssm,1536,1
    LREF 16,0
    LREF 5,1
    LREF 23,2
    LSTEP 3,768,128,3,0
    LMAT Lname_out,16,4,1536,3072
    b Lcompile_write
Lcompile_attn:
    LMAT Lname_q,1,3,3072,4096
    LMAT Lname_k,1,21,3072,256
    LMAT Lname_v,1,22,3072,256
    mov w0,#16777216
    add x8,x20,#624
    ldr x9,[x19,#96]
    blr x9
    LREF 21,0
    LREF 22,1
    LREF 26,2
    LREF 20,3
    LSTEP 4,256,256,4,0
    mov w0,#4194304
    add x8,x20,#648
    ldr x9,[x19,#96]
    blr x9
    ldr w8,[x19,#124]
    cbz w8,Lcompile_index
    mov w1,#256
    add x0,x20,#624
    bl Lcompile_cache
    mov w1,#64
    add x0,x20,#648
    bl Lcompile_cache
Lcompile_index:
    LMAT Lname_ik,1,10,3072,128
    LWEIGHT 23,Lname_kn,128,1
    LWEIGHT 24,Lname_kb,128,1
    LREF 10,0
    LREF 23,1
    LREF 24,2
    LREF 27,3
    LREF 20,4
    LSTEP 5,128,128,5,0
    LWEIGHT 23,Lname_qn,3072,1
    LWEIGHT 24,Lname_qb,3072,1
    LREF 1,0
    LREF 23,1
    LREF 24,2
    LREF 11,3
    LSTEP 6,256,256,4,0
    LMAT Lname_iq,11,12,3072,512
    LWEIGHT 23,Lname_proj,3072,4
    LREF 1,0
    LREF 23,1
    LREF 13,2
    LSTEP 7,128,128,3,0
    LREF 12,0
    LREF 27,1
    LREF 13,2
    LREF 14,3
    LREF 20,4
    LSTEP 8,2097152,128,5,0
    LREF 14,0
    LREF 15,1
    LREF 20,2
    LSTEP 9,256,256,3,0
    ldr x0,[x19,#176]
    ldr x8,[x21,#64]
    blr x8
    mov x8,#0
    mov w9,#224
Lcompile_mark:
    ldr x10,[x21,x8,lsl #3]
    add x11,x10,#0x70,lsl #12
    ldr w11,[x11]
    cbz w11,Lcompile_mark_next
    subs w11,w11,#5
    b.lo Lcompile_error
    madd x10,x11,x9,x10
    ldr x11,[x10]
    cmp x11,x0
    b.ne Lcompile_error
    mov w11,#1
    .rept 5
    strb w11,[x10,#28]
    add x10,x10,#224
    .endr
Lcompile_mark_next:
    add x8,x8,#1
    cmp x8,#5
    b.lo Lcompile_mark
    LREF 3,0
    LREF 26,1
    LREF 17,2
    LREF 20,3
    LREF 15,4
    orr w28,w28,#16
    LSTEP 10,4096,256,5,0
    bic w28,w28,#16
    LREF 3,0
    LREF 26,1
    LREF 14,2
    LREF 20,3
    LREF 15,4
    LREF 14,5
    LREF 17,6
    // Single, verifier and copy graphs. Only batched dispatches use ROWS.
    str wzr,[sp,#296]
Lcompile_mqa:
    ldr x0,[x19,#112]
    ldr x8,[x21,#64]
    blr x8
    mov x1,x0
    mov w2,#16384
    mov x4,x26
    mov w5,#5
    bl Lcompile_mqa_push
    ldr x0,[x19,#232]
    ldr x8,[x21,#64]
    blr x8
    mov x1,x0
    mov w2,#4096
    add x4,x26,#120
    mov w5,#2
    bl Lcompile_mqa_push
    tbz w28,#2,Lcompile_mqa_end
    ldr w8,[sp,#296]
    add w8,w8,#1
    str w8,[sp,#296]
    cmp w8,#3
    b.lo Lcompile_mqa
Lcompile_mqa_end:
    LMAT Lname_out,17,4,4096,3072
Lcompile_write:
    LWEIGHT 23,Lname_mix,3,3
    LWEIGHT 24,Lname_write,3,1
    LREF 0,0
    LREF 23,1
    LREF 24,2
    LREF 4,3
    LREF 8,4
    LSTEP 11,3072,256,5,0
    adr x0,Lname_ffn
    mov x1,#0
    LCALL 40
    cbz x0,Lcompile_next
    LWEIGHT 23,Lname_ffnr,3,1
    LWEIGHT 24,Lname_ffn,3072,1
    LREF 0,0
    LREF 23,1
    LREF 24,2
    LREF 1,3
    LSTEP 0,256,256,4,0
    cbz w23,Lcompile_dense
    LSPAN 4
    ldr x0,[x19,#32]
    LREF 2,1
    LREF 9,2
    LCALL 80
    LSPAN 8
    LMAT Lname_su,1,18,3072,4096
    LREF 18,0
    LSTEP 12,4096,256,1,0
    LMAT Lname_sd,18,4,4096,3072
    b Lcompile_ffn_write
Lcompile_dense:
    LSPAN 8
    LMAT Lname_up,1,19,3072,12288
    LREF 19,0
    LSTEP 12,12288,256,1,0
    LMAT Lname_down,19,4,12288,3072
Lcompile_ffn_write:
    LSPAN 12
    LWEIGHT 23,Lname_fmix,3,3
    LWEIGHT 24,Lname_fw,3,1
    LREF 0,0
    LREF 23,1
    LREF 24,2
    LREF 4,3
    LREF 8,4
    cbz w23,Lcompile_add
    LREF 9,4
Lcompile_add:
    LSTEP 11,3072,256,5,0
Lcompile_next:
    add x27,x27,#24
    add w22,w22,#1
    cmp w22,#40
    b.lo Lcompile_layer
    ldr x8,[x19,#16]
    mov w9,#-1
    str w9,[x8]
    tbz w28,#2,Lcompile_head
    LWEIGHT 23,Lname_head,3,1
    adr x0,Lname_final
    bl Lcompile_tap
Lcompile_head:
    adr x23,Lcompile_hidden
    bl Lcompile_alloc
    ldr x8,[x21]
    add x8,x8,#0x70,lsl #12
    ldr w8,[x8]
    ldr x9,[x19,#336]
    str w8,[x9]
    LWEIGHT 23,Lname_head,3,1
    LWEIGHT 24,Lname_final,3072,1
    LREF 0,0
    LREF 23,1
    LREF 24,2
    LREF 31,3
    LSTEP 0,256,256,4,0
    LREF 30,0
    LREF 29,1
    LREF 31,2
    LREF 32,3
    LSTEP 15,8388608,128,4,1
    ldr w8,[x19,#124]
    cbz w8,Lcompile_screen
    LCALL 272
Lcompile_screen:
    LREF 29,0
    LREF 30,1
    LCALL 280
    mov w0,#1
    b Lcompile_exit
Lcompile_tap:
    str x30,[sp,#288]
    ldr w8,[x19,#368]
    cbz w8,Lcompile_tap_cfg
    mov w1,#0
    mov w2,#3072
    mov w3,#1
    mov w4,#1
    add x8,x20,#576
    ldr x9,[x19,#48]
    blr x9
    LREF 24,4
Lcompile_tap_cfg:
    add x8,x26,#72
    mov w0,w25
    mov w1,#0
    ldr x9,[x19,#72]
    blr x9
    LREF 0,0
    LREF 23,1
    ldr x8,[x19,#376]
    ldr q0,[x8]
    ldr x9,[x8,#16]
    str q0,[x26,#48]
    str x9,[x26,#64]
    ldr w8,[x19,#368]
    add w5,w8,#4
    mov w3,#256
    mov w2,#3072
    cmp w8,#0
    csel w2,w2,w3,eq
    ldr x1,[x19,#352]
    mov w6,#0
    ldr x30,[sp,#288]
    b Lcompile_step
Lcompile_cache:
    str x30,[sp,#288]
    str w1,[sp,#296]
    ldr q0,[x0]
    ldr x8,[x0,#16]
    str q0,[x26]
    str x8,[x26,#16]
    mov w0,w1
    mov w1,#1
    add x8,x26,#72
    ldr x9,[x19,#72]
    blr x9
    ldr x0,[x19,#360]
    ldr x8,[x21,#64]
    blr x8
    LREF 20,1
    ldr x8,[x19,#320]
    ldr q0,[x8]
    ldr x9,[x8,#16]
    str q0,[x26,#48]
    str x9,[x26,#64]
    mov x1,x0
    ldr x0,[x19,#104]
    ldr w2,[sp,#296]
    mov w3,w2
    mov x4,x26
    mov w5,#4
    mov w6,#0
    bl _nano_push
    cbz x0,Lcompile_error
    ldr x30,[sp,#288]
    ret
Lcompile_vocab:
    mov w1,#30
    mov w2,#3072
    mov w3,#262144
    mov w4,#1
    ldr x9,[x19,#48]
    br x9
Lcompile_alloc:
    str x30,[sp,#288]
Lcompile_alloc_next:
    ldp w0,w24,[x23],#8
    cbz w0,Lcompile_alloc_done
    and w8,w24,#255
    mov w9,#24
    madd x8,x8,x9,x20
    ldr x9,[x19,#96]
    tbz w24,#8,Lcompile_plain
    ldr x9,[x19,#256]
Lcompile_plain:
    blr x9
    lsr w8,w24,#16
    cbz w8,Lcompile_alloc_next
    add x9,x19,#280
    ldr x9,[x9,x8,lsl #3]
    and w8,w24,#255
    mov w10,#24
    madd x8,x8,x10,x20
    ldr q0,[x8]
    ldr x10,[x8,#16]
    str q0,[x9]
    str x10,[x9,#16]
    b Lcompile_alloc_next
Lcompile_alloc_done:
    ldr x30,[sp,#288]
    ret
Lcompile_mqa_push:
    str x30,[sp,#288]
    ldr w8,[sp,#296]
    cmp w8,#0
    cset w6,ne
    add w8,w8,#1
    mov w9,#4
    csel w8,w9,w8,eq
    ldr x0,[x21,x8,lsl #3]
    mov w3,#128
    bl _nano_push
    cbz x0,Lcompile_error
    ldr x30,[sp,#288]
    ret
Lcompile_step:
    str x30,[sp,#288]
    mov x0,x21
    mov x4,x26
    mov w7,w28
    bl _nano_append
    cbz w0,Lcompile_error
    ldr x30,[sp,#288]
    ret
Lcompile_error:
    mov w0,#0
Lcompile_exit:
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#304
    ret
FUNC_END(nano_layers)
// Word count, slot | scratch bit 8 | one-based export index in bits 16+.
Lcompile_buffers:
    .long 1026,20+65536,2097152,32+2*65536,160,21+3*65536,8452,22+4*65536
    .long 9216,256,3072,257,3072,258,16896,259,3072,260
    .long 1536,261,24,262,72,263,1572864,8,3072,265
    .long 512,289,20,290,768,291,40960,292,7680,293,0,0
    .long 10240,38,1966080,39,10,40,0,0
Lcompile_attn_buffers:
    .long 128,266,3072,267,512,268,4,269,65536,270,2048,271,0,0
    .long 1536,272,4096,273,4096,274,12288,275,0,0
Lcompile_hidden:
    .long 3072,287+6*65536,0,0
Lname_embedding: .asciz "token_embd"
Lname_output: .asciz "output"
Lname_head: .asciz "hc_head_read"
Lname_final: .asciz "output_norm"
Lname_moe:   .asciz "hc_moe_read"
Lname_a:     .asciz "ssm_a"
Lname_read:  .asciz "hc_attn_read"
Lname_norm:  .asciz "attn_norm"
Lname_pre:   .asciz "ffn_pre_exp_norm"
Lname_q:     .asciz "attn_q"
Lname_k:     .asciz "attn_k"
Lname_v:     .asciz "attn_v"
Lname_conv:  .asciz "ssm_conv1d"
Lname_dt:    .asciz "ssm_dt.bias"
Lname_ssm:   .asciz "ssm_norm"
Lname_ik:    .asciz "indexer.attn_k"
Lname_kn:    .asciz "indexer.k_norm"
Lname_kb:    .asciz "indexer.k_norm.bias"
Lname_qn:    .asciz "indexer.q_norm"
Lname_qb:    .asciz "indexer.q_norm.bias"
Lname_iq:    .asciz "indexer.attn_q_b"
Lname_proj:  .asciz "indexer.proj"
Lname_out:   .asciz "attn_output"
Lname_mix:   .asciz "hc_attn_mix"
Lname_write: .asciz "hc_attn_write"
Lname_ffn:   .asciz "ffn_norm"
Lname_ffnr:  .asciz "hc_ffn_read"
Lname_su:    .asciz "ffn_up_shexp"
Lname_sd:    .asciz "ffn_down_shexp"
Lname_up:    .asciz "ffn_up"
Lname_down:  .asciz "ffn_down"
Lname_fmix:  .asciz "hc_ffn_mix"
Lname_fw:    .asciz "hc_ffn_write"
.p2align 2
