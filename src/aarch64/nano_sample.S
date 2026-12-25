// Darwin arm64. Single worker, one sampler at a time. Keep list and p
// immutable until tie resolution. The two radix buffers alias Candidate[].
#include "../asm_macros.h"
#include "nano_span.inc"
.zerofill __DATA,__bss,Lsample_data,4227072,7

// unsigned nano_sample(z, ids, count, sampling, logMinP, rng, best, mass, masks)
// x0..x7 are the integer arguments; logMinP arrives in s0. Invalid logits
// return UINT_MAX, outside the vocabulary, before advancing the RNG.
FUNC_START(nano_sample)
    stp x29,x30,[sp,#-144]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    stp x25,x26,[sp,#64]
    stp x27,x28,[sp,#80]
    stp d8,d9,[sp,#96]
    stp d10,d11,[sp,#112]
    mov x19,x0
    mov x20,x3
    mov x21,x4
    mov x22,x5
    mov x23,x6
    mov x24,x7
    fmov s8,s0
    adrp x3,Lsample_data@PAGE
    add x3,x3,Lsample_data@PAGEOFF
    add x25,x3,#8,lsl #12       // list
    add x26,x25,#256,lsl #12    // p
    add x27,x26,#256,lsl #12    // radix scratch
    ldr s0,[x20,#12]
    fcmp s0,#0.0
    b.le Ls_peak
    fmov s1,#1.0
    fcmp s0,s1
    b.eq Ls_peak
    ldr w8,[x20,#20]
    cmp w2,w8
    csel w8,w8,w2,hi
    sub w9,w2,w8
    add x1,x1,x9,lsl #2
    mov w2,w8
    bl _nano_penalty
Ls_peak:
    mov x0,x19
    ldr s9,[x20]
    cbz x24,Ls_dense
    mov x1,x24
    mov x2,x25
    mov x3,x22
    add x4,sp,#128
    fmov s0,s9
    fcmp s9,#0.0
    fmov s1,wzr
    fcsel s1,s8,s1,gt
    bl _nano_masked
    mov w28,w0
    ldr s10,[sp,#128]
    b Ls_check
Ls_dense:
    bl _nano_peak
    fmov s10,s0
Ls_check:
    fmov w8,s10
    ubfx w8,w8,#23,#8
    cmp w8,#255
    b.eq Ls_invalid
    cbnz x24,Ls_temp
    mov x0,x19
    fmov s0,s10
    bl _nano_first
    str w0,[x22]
Ls_temp:
    fmov s1,#1.0
    str s1,[x23]
    fcmp s9,#0.0
    b.le Ls_best
    fmadd s11,s9,s8,s10          // full min-p cutoff, single rounding
    fmov s0,s11
    ldr s2,[x20,#8]
    fcmp s2,s1
    b.ge Ls_filter
    fmov s3,#17.0
    fmsub s3,s3,s9,s10          // peak - 17*temp
    fmax s0,s0,s3
Ls_filter:
    str s0,[sp,#132]
    cbz x24,Ls_candidates
    fcmp s0,s11
    b.eq Ls_exp
Ls_candidates:
    mov x0,x19
    mov x1,x25
    bl _nano_candidates
    mov w28,w0
Ls_exp:
    mov x0,x19
    mov x1,x25
    mov x2,x26
    mov w3,w28
    fmov s0,s10
    fmov s1,s9
    bl _nano_exp
    mov x24,x26
    ldr w8,[x20,#16]
    cbnz w8,Ls_topk
    ldr s0,[x20,#8]
    fmov s1,#1.0
    fcmp s0,s1
    b.ge Ls_pick
    b Ls_sort
Ls_topk:
    cmp w28,#8192
    b.lo Ls_sort
    cmp w8,w28,lsr #8
    b.hi Ls_sort
    add x24,x27,#256,lsl #12
    mov x0,x26
    mov x1,x27
    lsr w2,w28,#6
    bl _nano_block_max
    mov x0,x27
    mov x1,x27
    mov x2,x24
    lsr w3,w28,#6
    bl _nano_sort
    mov x0,x26
    mov x1,x27
    mov w2,w28
    ldr w3,[x20,#16]
    sub w8,w3,#1
    ldr s0,[x24,x8,lsl #2]
    bl _nano_above
    mov w3,w0
    mov x0,x27
    b Ls_radix
Ls_sort:
    add x24,x27,#256,lsl #12
    mov x0,x26
    mov w3,w28
Ls_radix:
    mov x1,x27
    mov x2,x24
    bl _nano_sort
Ls_pick:
    mov x0,x24
    ldr w1,[x20,#16]
    cmp w1,#0
    ccmp w1,w28,#2,ne
    csel w1,w1,w28,lo
    ldr s0,[x20,#8]
    mov x2,x21
    mov x3,x23
    bl _nano_choose
    cmn w0,#1
    b.eq Ls_best
    cmp x24,x26
    b.eq Ls_index
    str w0,[sp,#136]
    ldr s0,[x24,w0,uxtw #2]
    mov x0,x26
    mov w1,w28
    bl _nano_match
    cmn w0,#1
    b.ne Ls_index
    ldr s0,[sp,#132]
    fcmp s0,s11
    b.eq Ls_ties
    // Restore the omitted top-p tail before reproducing Darwin tie order.
    mov x0,x19
    mov x1,x25
    fmov s0,s11
    bl _nano_candidates
    mov w28,w0
    mov w3,w0
    mov x0,x19
    mov x1,x25
    mov x2,x26
    fmov s0,s10
    fmov s1,s9
    bl _nano_exp
Ls_ties:
    mov x0,x25
    mov x1,x26
    mov x2,x27
    mov w3,w28
    bl _nano_zip
    mov x0,x27
    mov w1,w28
    ldr w2,[sp,#136]
    bl _nano_ties
    b Ls_return
Ls_index:
    ldr w0,[x25,w0,uxtw #2]
    b Ls_return
Ls_best:
    ldr w0,[x22]
    b Ls_return
Ls_invalid:
    mov w0,#-1
Ls_return:
    ldp d10,d11,[sp,#112]
    ldp d8,d9,[sp,#96]
    ldp x27,x28,[sp,#80]
    ldp x25,x26,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#144
    ret
FUNC_END(nano_sample)

// nano_linear(context, pos, path, rows, masks). Return number emitted.
// Sample the next row only after its parent proposal matched. This makes
// penalties see the accepted prefix and keeps RNG advancement causal.
FUNC_START(nano_linear)
    stp x29,x30,[sp,#-80]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    stp x23,x24,[sp,#48]
    str x25,[sp,#64]
    mov x19,x0
    mov w20,w1
    mov x21,x2
    mov w22,w3
    mov x23,x4
    mov w24,#0
    ldr x25,[x19,#8]
Llinear_row:
    ldr x0,[x19]
    add x0,x0,x24,lsl #20
    mov x1,x25
    mov w2,w20
    ldp x3,x4,[x19,#16]
    add x5,x19,#48
    add x6,x19,#52
    mov x7,x23
    ldr s0,[x19,#44]
    bl _nano_sample
    cmp w0,#64,lsl #12
    b.hs Llinear_bad
    str w0,[x25,x20,lsl #2]
    add w24,w24,#1
    ldr w8,[x19,#40]
    cmp w0,w8
    b.eq Llinear_done
    cmp w24,w22
    b.hs Llinear_done
    ldr w8,[x21,x24,lsl #2]
    cmp w0,w8
    b.ne Llinear_done
    ldr x8,[x19,#32]
    ldr w8,[x8]
    cbnz w8,Llinear_done
    add w20,w20,#1
    b Llinear_row
Llinear_bad:
    mov w24,#0
Llinear_done:
    mov w0,w24
    ldr x25,[sp,#64]
    ldp x23,x24,[sp,#48]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#80
    ret
FUNC_END(nano_linear)

// nano_commit_ids(dst, ctl, limit, rng-or-null, seeds). Reject malformed
// GPU output before mutating history or advancing the random stream.
FUNC_START(nano_commit_ids)
    ldr w5,[x1]
    cbz w5,Lcommit_bad
    cmp w5,w2
    b.hi Lcommit_bad
    cmp w5,#8
    b.hi Lcommit_bad
    add x1,x1,#48
    mov w6,w5
Lcommit_check:
    subs w6,w6,#1
    ldr w7,[x1,x6,lsl #2]
    cmp w7,#64,lsl #12
    b.hs Lcommit_bad
    cbnz w6,Lcommit_check
    cbz x3,Lcommit_copy
    ldr x7,[x4,x5,lsl #3]
    str x7,[x3]
Lcommit_copy:
    ldr w7,[x1],#4
    str w7,[x0],#4
    add w6,w6,#1
    cmp w6,w5
    b.lo Lcommit_copy
    mov w0,w5
    ret
Lcommit_bad:
    mov w0,#0
    ret
FUNC_END(nano_commit_ids)

// nano_params(dst, tokens, position, width, speculative). Interleaved
// uint2 rows for the GPU. Never read padding past a tail or 8-ID path.
FUNC_START(nano_params)
    add x5,x0,#4096
    stp w3,w4,[x5]
    cmp w3,#4
    b.lo Lparams_tail
    mov x5,#1
    movk x5,#2,lsl #16
    movk x5,#3,lsl #32
    lsl x5,x5,#16
    fmov d1,x5
    uxtl v1.4s,v1.4h
    dup v2.4s,w2
    add v1.4s,v1.4s,v2.4s
    movi v2.4s,#4
Lparams_vec:
    ldr q0,[x1],#16
    st2 {v0.4s,v1.4s},[x0],#32
    add v1.4s,v1.4s,v2.4s
    add w2,w2,#4
    sub w3,w3,#4
    cmp w3,#4
    b.hs Lparams_vec
Lparams_tail:
    cbz w3,Lparams_done
Lparams_one:
    ldr w5,[x1],#4
    stp w5,w2,[x0],#8
    add w2,w2,#1
    subs w3,w3,#1
    b.ne Lparams_one
Lparams_done:
    ret
FUNC_END(nano_params)

// nano_plan(ids, pos, end, width, flags, result). end is the exclusive
// bound for target input rows, not the requested number of output IDs.
// flags: draft available, drafting, tree, queue, ahead, prompt, tail.
FUNC_START(nano_plan)
    stp x29,x30,[sp,#-48]!
    mov x29,sp
    stp x19,x20,[sp,#16]
    stp x21,x22,[sp,#32]
    mov x19,x5
    mov w20,w4
    mov w21,w3
    sub w22,w2,w1
    mov w8,#0
    tbz w20,#4,Lplan_ahead
    tbnz w20,#1,Lplan_ahead
    mov w8,w2
Lplan_ahead:
    str w8,[x19,#44]
    ldr w8,[x0,w1,uxtw #2]
    str w8,[x19]
    tbz w20,#0,Lplan_plain
    tbnz w20,#5,Lplan_plain
    cmp w22,#4
    b.lo Lplan_plain
    mov x2,x19
    mov w3,w22
    bl _nano_suffix
    cbnz w0,Lplan_copy
    tbz w20,#1,Lplan_plain
    mov w21,#4
    mov w9,#0
    tbz w20,#2,Lplan_spec
    mov w9,#1
    tbz w20,#3,Lplan_spec
    cmp w22,#8
    cinc w9,w9,hs
    b Lplan_spec
Lplan_copy:
    mov w21,w0
    mov w9,#0
Lplan_spec:
    mov w8,#1
    mov w10,#3                     // verify
    cmp w21,#8
    cinc w10,w10,eq                // copyBlock
    mov w11,w21
    b Lplan_save
Lplan_plain:
    mov w0,#0
    mov w8,#0
    mov w9,#0
    mov w11,#1
    cmp w21,#8
    cset w10,eq                    // single or shortBlock
    mov w12,#2
    cmp w21,#32
    csel w10,w12,w10,hs            // block
    tbz w20,#6,Lplan_save
    mov w10,#4                     // copyBlock for prompt tail
Lplan_save:
    stp w0,w8,[x19,#32]
    str w9,[x19,#40]
    stp w10,w21,[x19,#48]
    str w11,[x19,#56]
    ldp x21,x22,[sp,#32]
    ldp x19,x20,[sp,#16]
    ldp x29,x30,[sp],#48
    ret
FUNC_END(nano_plan)

// Policy bits: tree allowed, draft present, valid draft prefix, adaptive.
// Return bit 0: use tree, bit 1: consult draft KV. Suffix copies are
// independent. In particular greedy ignores both top-k and top-p.
FUNC_START(nano_policy)
    ldr s0,[x0]
    mov w8,#0
    tbz w1,#0,Lpolicy_draft
    fcmp s0,#0.0
    b.le Lpolicy_tree
    ldr w9,[x0,#16]
    cbnz w9,Lpolicy_draft
    ldr s1,[x0,#8]
    fmov s2,#1.0
    fcmp s1,s2
    b.ne Lpolicy_draft
Lpolicy_tree:
    mov w8,#1
Lpolicy_draft:
    tbz w1,#1,Lpolicy_done
    tbz w1,#2,Lpolicy_done
    tbz w1,#3,Lpolicy_on
    cmp w2,#32
    b.lo Lpolicy_done
    cmp w3,#2,lsl #12
    b.hs Lpolicy_done
    cbz w8,Lpolicy_linear
    fmov s1,#1.0
    fcmp s0,s1
    b.hi Lpolicy_done
    b Lpolicy_on
Lpolicy_linear:
    mov w9,#0xcccd
    movk w9,#0x3f4c,lsl #16
    fmov s1,w9
    fcmp s0,s1
    b.ge Lpolicy_done
Lpolicy_on:
    orr w8,w8,#2
Lpolicy_done:
    mov w0,w8
    ret
FUNC_END(nano_policy)
