// unsigned nano_prefix(const int32_t *a,const int32_t *b,unsigned n)
// Number of equal leading tokens, 0..n. Reads exactly a[0..n) and b[0..n) at
// most; four-byte alignment suffices. Leaf, no stack, no callee-saved registers.
FUNC_START(nano_prefix)
    mov w8,w2               // tokens left; w2 keeps n
    subs w9,w8,#32
    b.lo 2f
// 32 tokens at a time: any differing bit survives the OR.
1:  ldp q0,q1,[x0]
    ldp q2,q3,[x0,#32]
    ldp q4,q5,[x0,#64]
    ldp q6,q7,[x0,#96]
    ldp q16,q17,[x1]
    ldp q18,q19,[x1,#32]
    ldp q20,q21,[x1,#64]
    ldp q22,q23,[x1,#96]
    eor v0.16b,v0.16b,v16.16b
    eor v1.16b,v1.16b,v17.16b
    eor v2.16b,v2.16b,v18.16b
    eor v3.16b,v3.16b,v19.16b
    eor v4.16b,v4.16b,v20.16b
    eor v5.16b,v5.16b,v21.16b
    eor v6.16b,v6.16b,v22.16b
    eor v7.16b,v7.16b,v23.16b
    orr v0.16b,v0.16b,v1.16b
    orr v2.16b,v2.16b,v3.16b
    orr v4.16b,v4.16b,v5.16b
    orr v6.16b,v6.16b,v7.16b
    orr v0.16b,v0.16b,v2.16b
    orr v4.16b,v4.16b,v6.16b
    orr v0.16b,v0.16b,v4.16b
    umaxp v0.4s,v0.4s,v0.4s
    fmov x10,d0
    cbnz x10,2f             // the block below locates it
    add x0,x0,#128
    add x1,x1,#128
    mov w8,w9
    subs w9,w9,#32
    b.hs 1b
2:  subs w9,w8,#4
    b.lo 4f
3:  ldr q0,[x0],#16
    ldr q1,[x1],#16
    cmeq v0.4s,v0.4s,v1.4s
    xtn v0.4h,v0.4s         // 16 bits per token, all ones when equal
    fmov x10,d0
    mvn x10,x10
    cbnz x10,6f
    mov w8,w9
    subs w9,w9,#4
    b.hs 3b
4:  cbz w8,5f
    ldr w10,[x0],#4
    ldr w11,[x1],#4
    cmp w10,w11
    b.ne 5f
    sub w8,w8,#1
    b 4b
5:  sub w0,w2,w8
    ret
6:  rbit x10,x10
    clz x10,x10
    sub w0,w2,w8
    add w0,w0,w10,lsr #4
    ret
FUNC_END(nano_prefix)
