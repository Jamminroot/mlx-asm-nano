// void nano_zip(const unsigned *ids,const float *p,Candidate *out,unsigned n)
// out[j] = {ids[j],p[j]}. Copies bits; out must not overlap the inputs.
// Leaf, no stack; reads and writes exactly n elements.
.text
.p2align 4
.globl _nano_zip
_nano_zip:
    subs w3,w3,#8
    b.lo 2f
    add x4,x2,#32
    mov x5,#64
1:  ldp q0,q2,[x0],#32
    ldp q1,q3,[x1],#32
    st2 {v0.4s,v1.4s},[x2],x5
    st2 {v2.4s,v3.4s},[x4],x5
    subs w3,w3,#8
    b.hs 1b
2:  ands w3,w3,#7               // the low three bits of n survive
    b.eq 4f
3:  ldr w4,[x0],#4
    ldr w5,[x1],#4
    stp w4,w5,[x2],#8
    subs w3,w3,#1
    b.ne 3b
4:  ret
