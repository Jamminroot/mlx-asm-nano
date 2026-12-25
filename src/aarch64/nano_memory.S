#include "../asm_macros.h"
// Private routines, not interposed on Foundation or Metal. Never read
// a cache line past the requested interval, including mapped GGUF tails.
FUNC_START(nano_copy)
    mov x3,x0
    cmp x2,#64
    b.lo Lcopy16
Lcopy64:
    ldp q0,q1,[x1],#32
    ldp q2,q3,[x1],#32
    stp q0,q1,[x3],#32
    stp q2,q3,[x3],#32
    sub x2,x2,#64
    cmp x2,#64
    b.hs Lcopy64
Lcopy16:
    cmp x2,#16
    b.lo Lcopy_tail
    ldr q0,[x1],#16
    str q0,[x3],#16
    sub x2,x2,#16
    b Lcopy16
Lcopy_tail:
    tbz x2,#3,1f
    ldr x4,[x1],#8
    str x4,[x3],#8
1:  tbz x2,#2,2f
    ldr w4,[x1],#4
    str w4,[x3],#4
2:  tbz x2,#1,3f
    ldrh w4,[x1],#2
    strh w4,[x3],#2
3:  tbz x2,#0,4f
    ldrb w4,[x1]
    strb w4,[x3]
4:  ret
FUNC_END(nano_copy)

#ifdef NANO_BOOT_PROFILE
// Claim dense tensors independently, excluding the cold 48 GB expert bank.
// Only read mapped BF16/F32 pages, without pinning or dirtying them.
FUNC_START(nano_page_in)
    ldp x1,x3,[x0,#8]
    ldr x5,[x0,#24]
    cbz x5,Lpage_end
    ldr x2,[x1,#184]
    ldr x4,[x3,#184]
Lpage_claim:
    ldxr x7,[x0]
    add x8,x7,#1
    stxr w9,x8,[x0]
    cbnz w9,Lpage_claim
    cmp x7,x2
    mov x6,x1
    b.lo Lpage_tensor
    sub x7,x7,x2
    cmp x7,x4
    b.hs Lpage_end
    mov x6,x3
Lpage_tensor:
    ldr x8,[x6,#192]
    add x8,x8,x7,lsl #6
    ldr w9,[x8,#48]
    cmp w9,#30
    ccmp w9,#0,#4,ne
    b.ne Lpage_claim
    ldr w10,[x8,#8]
    cmp w10,#2
    b.ne Lpage_claim
    ldp x10,x11,[x8,#16]
    umulh x12,x10,x11
    cbnz x12,Lpage_claim
    mul x10,x10,x11
    lsr x12,x10,#62
    cbnz x12,Lpage_claim
    cbnz w9,Lpage_bf
    lsl x10,x10,#1
Lpage_bf:
    lsl x10,x10,#1
    cmp x10,x5
    b.lo Lpage_claim
    ldr x7,[x6,#16]
    ldr x9,[x8,#56]
    adds x7,x7,x9
    b.cs Lpage_claim
    adds x9,x7,x10
    b.cs Lpage_claim
    ldp x11,x12,[x6]
    cmp x9,x12
    b.hi Lpage_claim
Lpage_touch:
    ldrb wzr,[x11,x7]
    add x7,x7,x5
    cmp x7,x9
    b.lo Lpage_touch
    b Lpage_claim
Lpage_end:
    ret
FUNC_END(nano_page_in)
#endif

FUNC_START(nano_fill)
    mov x3,x0
    dup v0.16b,w1
    cmp x2,#32
    b.lo Lfill_tail
Lfill32:
    stp q0,q0,[x3],#32
    sub x2,x2,#32
    cmp x2,#32
    b.hs Lfill32
Lfill_tail:
    tbz x2,#4,1f
    str q0,[x3],#16
1:  tbz x2,#3,2f
    str d0,[x3],#8
2:  tbz x2,#2,3f
    str s0,[x3],#4
3:  tbz x2,#1,4f
    str h0,[x3],#2
4:  tbz x2,#0,5f
    str b0,[x3]
5:  ret
FUNC_END(nano_fill)
