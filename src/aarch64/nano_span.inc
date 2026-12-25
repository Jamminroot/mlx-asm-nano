#include "../asm_macros.h"

// unsigned nano_history_span(const int32_t *ids, unsigned start,
//                            unsigned prompt, unsigned eos_id, int *assistant)
// Exact ARM64/NEON equivalent of historySpan() in src/metal/nano.m:1641-1653.
// Leaf function: 0 stack bytes, 0 callee-saved registers.
// Never reads before ids[start] or at/past ids[prompt].
FUNC_START(nano_history_span)
Lnano_history_span_entry:
    mov     w5, w1                  // j = start
    cmp     w5, w2                  // start >= prompt?
    b.hs    Lhs_ret_prompt
    ldr     w6, [x4]                // asst = *assistant

    // Prepare NEON constants once if at least 4 tokens remain.
    sub     w7, w2, w5
    cmp     w7, #4
    b.lo    Lhs_tail_init
    mov     w7, #4
    dup     v4.4s, w7               // {4, 4, 4, 4}
    mov     w7, #8
    dup     v5.4s, w7               // {8, 8, 8, 8}
    dup     v6.4s, w3               // {eos_id, ...}
    mov     w7, #36
    dup     v7.4s, w7               // {36, 36, 36, 36}

Lhs_vec:
    sub     w7, w2, w5
    cmp     w7, #4
    b.lo    Lhs_tail_init
    add     x8, x0, w5, uxtw #2
    ldr     q0, [x8]
    cbnz    w6, Lhs_vec_asst

    // assistant == 0: only 4 or 8 can terminate a span.
    cmeq    v1.4s, v0.4s, v4.4s
    cmeq    v2.4s, v0.4s, v5.4s
    orr     v1.16b, v1.16b, v2.16b
    umaxv   s1, v1.4s
    fmov    w9, s1
    cbnz    w9, Lhs_vec_hit
    add     w5, w5, #4
    b       Lhs_vec

Lhs_vec_asst:
    // assistant != 0: delimiters are {eos_id, 3, 4, 7, 8, 17, 36}.
    // Unsigned <= 36 catches all fixed delimiters in one instruction.
    cmeq    v1.4s, v0.4s, v6.4s
    cmhs    v2.4s, v7.4s, v0.4s
    orr     v1.16b, v1.16b, v2.16b
    umaxv   s1, v1.4s
    fmov    w9, s1
    cbnz    w9, Lhs_vec_hit
    add     w5, w5, #4
    b       Lhs_vec

Lhs_vec_hit:
    add     w10, w5, #4             // scalar window end = j + 4
    b       Lhs_scalar_loop

Lhs_tail_init:
    mov     w10, w2                 // scalar window end = prompt

Lhs_scalar_loop:
    cmp     w5, w10
    b.hs    Lhs_scalar_done
    ldr     w8, [x0, w5, uxtw #2]   // tok = ids[j]
    cbz     w6, Lhs_check_end

    // if (*assistant && (tok==eos_id || tok==3 || tok==7 || tok==17 || tok==36))
    cmp     w8, w3
    b.eq    Lhs_asst_hit
    cmp     w8, #36
    ccmp    w8, #17, #4, ne
    ccmp    w8, #7, #4, ne
    ccmp    w8, #3, #4, ne
    b.ne    Lhs_check_end

Lhs_asst_hit:
    cmp     w5, w1                  // j > start?
    b.hi    Lhs_ret_j
    mov     w6, #0
    str     wzr, [x4]               // *assistant = 0; fall through to 4/8 check

Lhs_check_end:
    // if (tok==4 || (tok==8 && (j+1==prompt || ids[j+1]!=7)))
    cmp     w8, #4
    b.eq    Lhs_ret_j1
    cmp     w8, #8
    b.ne    Lhs_scalar_next
    add     w9, w5, #1
    cmp     w9, w2                  // j + 1 == prompt?
    b.eq    Lhs_ret_j1
    ldr     w11, [x0, w9, uxtw #2]  // ids[j + 1] (safe: w9 < prompt)
    cmp     w11, #7
    b.ne    Lhs_ret_j1

Lhs_scalar_next:
    add     w5, w5, #1
    b       Lhs_scalar_loop

Lhs_scalar_done:
    cmp     w5, w2
    b.lo    Lhs_vec

Lhs_ret_prompt:
    mov     w0, w2
    ret
Lhs_ret_j:
    mov     w0, w5
    ret
Lhs_ret_j1:
    add     w0, w5, #1
    ret
FUNC_END(nano_history_span)

// unsigned nano_prompt_width(unsigned remain, unsigned batch_tail, unsigned *tail_out)
// Exact ARM64 equivalent of width/tail selection (BATCH=512).
// Leaf function: 0 stack bytes, 0 callee-saved registers.
FUNC_START(nano_prompt_width)
    mov     w9, #512
    cmp     w0, #32
    b.lo    Lpw_lt32
    cmp     w0, w9
    csel    w0, w0, w9, lo
    mov     w3, #0
    b       Lpw_done
Lpw_lt32:
    cmp     w0, #8
    b.hi    Lpw_gt8
    mov     w3, #0
    cbz     w1, Lpw_one
    cmp     w0, #2
    b.lo    Lpw_one
    mov     w3, #1
    b       Lpw_done
Lpw_one:
    mov     w0, #1
    b       Lpw_done
Lpw_gt8:
    mov     w0, #8
    mov     w3, #0
Lpw_done:
    cbz     x2, Lpw_ret
    str     w3, [x2]
Lpw_ret:
    ret
FUNC_END(nano_prompt_width)

// typedef struct {
//     unsigned span;        // +0  in/out
//     int      assistant;   // +4  in/out
//     unsigned eos_id;      // +8  in
//     unsigned historyTile; // +12 in
//     unsigned remain;      // +16 out
//     unsigned width;       // +20 out
//     unsigned tail;        // +24 out
//     unsigned activeTile;  // +28 out
// } NanoSpanState;
//
// unsigned nano_prompt_step(const int32_t *ids, unsigned pos, unsigned prompt,
//                           NanoSpanState *st, unsigned flags)
// flags: bit0=batchTail, bit1=exactHistory, bit2=dense8 (denseMode==2).
// Fast path (pos >= prompt, !exactHistory, or span > pos) uses 0 stack bytes.
FUNC_START(nano_prompt_step)
    cmp     w1, w2                  // pos < prompt?
    b.lo    Lps_has_remain
    // Decode step (pos >= prompt): remain=0, width=1, tail=0, activeTile=0.
    mov     w0, #1
    stp     wzr, w0, [x3, #16]
    stp     wzr, wzr, [x3, #24]
    ret

Lps_has_remain:
    sub     w5, w2, w1              // remain = prompt - pos (> 0)
    tst     w4, #2                  // exactHistory?
    b.eq    Lps_no_exact

    ldp     w6, w7, [x3]            // w6 = st->span, w7 = st->assistant
    cmp     w6, w1                  // span > pos?
    b.hi    Lps_have_span

    // Slow path: advance span until span > pos.
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x29, x30, [sp, #48]
    add     x29, sp, #48

    mov     x19, x0                 // ids
    mov     w20, w1                 // pos
    mov     w21, w2                 // prompt
    mov     x22, x3                 // st
    mov     w23, w4                 // flags
    ldr     w24, [x22, #8]          // eos_id

Lps_span_loop:
    // assistant = span && (ids[span-1] == 4 || ids[span-1] == 8);
    mov     w7, #0
    cbz     w6, Lps_store_asst
    sub     w8, w6, #1
    ldr     w9, [x19, w8, uxtw #2]
    cmp     w9, #4
    ccmp    w9, #8, #4, ne
    cset    w7, eq
Lps_store_asst:
    str     w7, [x22, #4]

    mov     x0, x19
    mov     w1, w6                  // start = span
    mov     w2, w21                 // prompt
    mov     w3, w24                 // eos_id
    add     x4, x22, #4             // &st->assistant
    bl      Lnano_history_span_entry
    mov     w6, w0
    str     w6, [x22]               // st->span = span
    cmp     w6, w20                 // span <= pos?
    b.ls    Lps_span_loop

    mov     w1, w20                 // restore pos
    mov     x3, x22                 // restore st
    mov     w4, w23                 // restore flags
    ldr     w7, [x3, #4]            // reload updated st->assistant

    ldp     x29, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64

Lps_have_span:
    sub     w5, w6, w1              // remain = span - pos
    cbz     w7, Lps_after_exact

    // Assistant span tiling cap (src/metal/nano.m:2200-2207):
    // if (cap>=32 && remain>cap && remain<cap+32 && remain>=64) cap=(remain-32)&~7u;
    // remain = MIN(remain, remain>=32 ? cap : 8u);
    ldr     w8, [x3, #12]           // cap = st->historyTile
    cmp     w8, #32
    b.lo    Lps_cap_apply
    cmp     w5, w8
    b.ls    Lps_cap_apply
    sub     w9, w5, w8              // remain - cap (overflow-safe)
    cmp     w9, #32
    b.hs    Lps_cap_apply
    cmp     w5, #64
    b.lo    Lps_cap_apply
    sub     w8, w5, #32
    and     w8, w8, #~7
Lps_cap_apply:
    mov     w9, #8
    cmp     w5, #32
    csel    w9, w8, w9, hs
    cmp     w5, w9
    csel    w5, w5, w9, lo
    b       Lps_after_exact

Lps_no_exact:
    mov     w7, #0                  // exactHistory==0 -> activeTile=0

Lps_after_exact:
    // Optional denseMode==2 cap (remain = MIN(8u, remain))
    tst     w4, #4
    b.eq    Lps_width
    mov     w9, #8
    cmp     w5, w9
    csel    w5, w5, w9, lo

Lps_width:
    // activeTile = (exactHistory && assistant && remain) ? historyTile : 0
    ldr     w10, [x3, #12]
    cmp     w7, #0
    ccmp    w5, #0, #4, ne
    csel    w10, w10, wzr, ne

    // width = remain >= 32 ? MIN(512, remain) : remain > 8 ? 8 : 1;
    // tail  = batchTail && remain >= 2 && remain <= 8;
    // if (tail) width = remain;
    mov     w9, #512
    cmp     w5, #32
    b.lo    Lps_lt32
    cmp     w5, w9
    csel    w0, w5, w9, lo
    mov     w11, #0
    b       Lps_store
Lps_lt32:
    cmp     w5, #8
    b.hi    Lps_gt8
    mov     w0, #1
    mov     w11, #0
    tst     w4, #1
    b.eq    Lps_store
    cmp     w5, #2
    b.lo    Lps_store
    mov     w11, #1
    mov     w0, w5
    b       Lps_store
Lps_gt8:
    mov     w0, #8
    mov     w11, #0
Lps_store:
    stp     w5, w0, [x3, #16]       // remain, width
    stp     w11, w10, [x3, #24]     // tail, activeTile
    ret
FUNC_END(nano_prompt_step)
