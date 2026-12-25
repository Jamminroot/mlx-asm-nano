// unsigned nano_ties(Candidate *c,unsigned n,unsigned rank)
// Darwin 26C62, 0 <= rank < n <= 262144. The ID at position rank
// after macOS qsort(c,n,8,descending). The array is scrambled. Candidate is
// {uint32 id; float p}, p >= +0, not NaN. Leaf, no stack.
//
// Libc's two scans stop only at keys strictly on the wrong side; keys equal
// to the pivot are swapped to the outer ends and never change where a scan
// stops. So the k-th wrong key from the left always trades places with the
// k-th from the right, which NEON masks find 64 at a time, and the equal
// keys can be moved afterwards, in the same order. When rank lies on the
// left, the right side needs no finishing.
//
// Libc: depth limit 2*fls(n)-2, then heapsort; insertion sort for n <= 7;
// median of 3 or, from 41 elements, of 9; a partition without swaps tries an
// insertion sort that gives up after 2+n/4 swaps.
.text
.p2align 4
.globl _nano_ties
// out = Libc med3 of three pointers under the descending comparison
.macro MED3 out,a,b,c
    ldr w9,[\a,#4]
    ldr w10,[\b,#4]
    ldr w11,[\c,#4]
    cmp w9,w11
    csel x12,\c,\a,hi
    csel x13,\a,\c,hi
    cmp w9,w10
    csel x12,x12,x13,hi
    cset w13,hi
    cmp w10,w11
    cset w14,hi
    cset w15,lo
    cmp w13,#0
    csel w14,w14,w15,ne
    cmp w14,#0
    csel \out,\b,x12,ne
.endm
// Compare the keys of 64 candidates at p with the pivot in v30; first
// candidate in bit 0. Uses v0-v7, v20-v23.
.macro MASK64 out,p,op
    .irp k,20,21,22,23
    ldp q0,q1,[\p,#(\k-20)*128]
    ldp q2,q3,[\p,#(\k-20)*128+32]
    ldp q4,q5,[\p,#(\k-20)*128+64]
    ldp q6,q7,[\p,#(\k-20)*128+96]
    uzp2 v0.4s,v0.4s,v1.4s
    uzp2 v2.4s,v2.4s,v3.4s
    uzp2 v4.4s,v4.4s,v5.4s
    uzp2 v6.4s,v6.4s,v7.4s
    \op v0
    \op v2
    \op v4
    \op v6
    uzp1 v0.8h,v0.8h,v2.8h
    uzp1 v4.8h,v4.8h,v6.8h
    uzp1 v0.16b,v0.16b,v4.16b
    and.16b v\k,v0,v31
    .endr
    addp v20.16b,v20.16b,v21.16b
    addp v22.16b,v22.16b,v23.16b
    addp v20.16b,v20.16b,v22.16b
    addp v20.16b,v20.16b,v20.16b
    fmov \out,d20
.endm
.macro BELOW v
    cmhi \v\().4s,v30.4s,\v\().4s
.endm
.macro ABOVE v
    cmhi \v\().4s,\v\().4s,v30.4s
.endm
.macro EQUAL v
    cmeq \v\().4s,\v\().4s,v30.4s
.endm
// swap x11 bytes at x9 and x10, upwards
.macro VECSWAP
    cbz x11,2f
1:  ldr x12,[x9]
    ldr x13,[x10]
    str x13,[x9],#8
    str x12,[x10],#8
    subs x11,x11,#8
    b.ne 1b
2:
.endm
// x0 array, x1 n, x2 rank, w3 depth left
_nano_ties:
    mov w1,w1
    mov w2,w2
    clz w3,w1
    mov w4,#62
    sub w3,w4,w3,lsl #1
Lpart:
    cmp x1,#1
    b.ls Lanswer
    cmp w3,#0
    b.le Lheap
    add x17,x0,x1,lsl #3        // end
    mov x15,#0                  // swaps left; 0 = no limit
    cmp x1,#7
    b.ls Linsert
    lsr x5,x1,#1
    add x5,x0,x5,lsl #3         // middle
    sub x6,x17,#8               // last
    mov x4,x0
    cmp x1,#41
    b.lo 1f
    lsr x7,x1,#3
    lsl x7,x7,#3                // n/8 elements
    add x8,x0,x7
    add x16,x8,x7
    MED3 x4,x0,x8,x16
    sub x8,x5,x7
    add x16,x5,x7
    MED3 x5,x8,x5,x16
    sub x8,x6,x7
    sub x16,x8,x7
    MED3 x6,x16,x8,x6
1:  MED3 x5,x4,x5,x6
    ldr x9,[x0]
    ldr x10,[x5]
    str x10,[x0]
    str x9,[x5]
    lsr x8,x10,#32              // pivot key
    mov w16,#0                  // any swap
    cmp x1,#256
    b.hs Lblocks
    add x4,x0,#8                // equal so far on the left
    mov x5,x4
    sub x6,x17,#8
    mov x7,x6                   // equal so far on the right
Lup:
    cmp x5,x6
    b.hi Lsplit
    ldr x9,[x5]
    lsr x10,x9,#32
    cmp w10,w8
    b.lo Ldown
    b.ne 1f
    ldr x11,[x4]
    str x9,[x4],#8
    str x11,[x5]
    mov w16,#1
1:  add x5,x5,#8
    b Lup
Ldown:
    ldr x12,[x6]
    lsr x10,x12,#32
    cmp w10,w8
    b.hi 2f
    b.ne 1f
    ldr x11,[x7]
    str x12,[x7],#-8
    str x11,[x6]
    mov w16,#1
1:  sub x6,x6,#8
    cmp x5,x6
    b.ls Ldown
    b Lsplit
2:  str x12,[x5],#8
    str x9,[x6],#-8
    mov w16,#1
    b Lup
Lsplit:
    sub x9,x4,x0
    sub x4,x5,x4                // bytes before the pivot
    cmp x9,x4
    csel x11,x9,x4,lo
    mov x9,x0
    sub x10,x5,x11
    VECSWAP
    sub x6,x7,x6                // bytes after the pivot
    sub x9,x17,x7
    sub x9,x9,#8
    cmp x6,x9
    csel x11,x6,x9,lo
    mov x9,x5
    sub x10,x17,x11
    VECSWAP
    cbnz w16,Lside
    lsr x15,x1,#2
    add x15,x15,#2
Linsert:
    add x8,x0,#8
1:  cmp x8,x17
    b.hs Lanswer
    ldr x9,[x8]
    lsr x10,x9,#32
    mov x13,x8
2:  ldr x11,[x13,#-8]
    lsr x12,x11,#32
    cmp w10,w12
    b.ls 3f
    str x11,[x13],#-8
    subs x15,x15,#1
    b.eq Lgiveup
    cmp x13,x0
    b.hi 2b
3:  str x9,[x13]
    add x8,x8,#8
    b 1b
Lgiveup:
    str x9,[x13]
Lside:
    sub w3,w3,#1
    lsl x9,x2,#3
    cmp x9,x4
    b.hs 1f
    lsr x1,x4,#3
    b Lpart
1:  sub x10,x17,x6              // start of the right side
    add x9,x0,x9
    subs x9,x9,x10
    b.lo Lanswer                // equal to the pivot: already in place
    mov x0,x10
    lsr x1,x6,#3
    lsr x2,x9,#3
    b Lpart
// x13, x14 current blocks, x9, x10 their wrong keys still to be swapped;
// x5 to x6 is unread.
Lblocks:
    dup v30.4s,w8
    ldr q31,Lbits
    add x5,x0,#8
    mov x6,x17
    mov x10,#0
1:  sub x11,x6,x5
    mov x9,#0
    cmp x11,#512
    b.lo 5f
    mov x13,x5
    add x5,x5,#512
    MASK64 x9,x13,BELOW
    cbz x9,1b
    cbnz x10,3f
2:  sub x11,x6,x5
    cmp x11,#512
    b.lo 5f
    sub x6,x6,#512
    mov x14,x6
    MASK64 x10,x14,ABOVE
    cbz x10,2b
3:  mov w16,#1
    mov x15,#0x8000000000000000
4:  rbit x11,x9
    clz x11,x11                 // lowest on the left
    clz x12,x10                 // highest on the right
    sub x7,x9,#1
    and x9,x9,x7
    lsr x7,x15,x12
    bic x10,x10,x7
    eor x12,x12,#63
    ldr x4,[x13,x11,lsl #3]
    ldr x7,[x14,x12,lsl #3]
    str x7,[x13,x11,lsl #3]
    str x4,[x14,x12,lsl #3]
    cbz x9,1b
    cbnz x10,4b
    b 2b
5:  // Resume one by one at the first wrong key not swapped yet.
    cbz x9,1f
    rbit x11,x9
    clz x11,x11
    add x5,x13,x11,lsl #3
1:  sub x6,x6,#8
    cbz x10,2f
    clz x12,x10
    eor x12,x12,#63
    add x6,x14,x12,lsl #3
2:  cmp x5,x6
    b.hi 5f
    ldr x9,[x5]
    lsr x10,x9,#32
    cmp w10,w8
    b.lo 3f
    add x5,x5,#8
    b 2b
3:  ldr x12,[x6]
    lsr x10,x12,#32
    cmp w10,w8
    b.hi 4f
    sub x6,x6,#8
    cmp x5,x6
    b.ls 3b
    b 5f
4:  str x12,[x5],#8
    str x9,[x6],#-8
    mov w16,#1
    b 2b
5:  // Keys equal to the pivot, left of x5 upwards, to the front.
    add x4,x0,#8
    mov x13,x4
1:  sub x11,x5,x13
    cmp x11,#512
    b.lo 3f
    MASK64 x9,x13,EQUAL
    cbz x9,4f
    cmp x4,x13                  // all equal so far: nothing to move
    ccmn x9,#1,#0,eq
    b.ne 2f
    add x4,x4,#512
    b 4f
2:  rbit x11,x9
    clz x11,x11
    sub x7,x9,#1
    and x9,x9,x7
    ldr x10,[x13,x11,lsl #3]
    ldr x12,[x4]
    str x12,[x13,x11,lsl #3]
    str x10,[x4],#8
    cbnz x9,2b
4:  add x13,x13,#512
    b 1b
3:  cmp x13,x5
    b.hs 6f
    ldr x10,[x13]
    lsr x12,x10,#32
    cmp w12,w8
    b.ne 5f
    ldr x12,[x4]
    str x12,[x13]
    str x10,[x4],#8
5:  add x13,x13,#8
    b 3b
6:  add x9,x0,#8
    cmp x4,x9
    csinc w16,w16,wzr,eq
    cbz w16,Lright
    sub x12,x5,x4               // bytes before the pivot
    lsl x9,x2,#3
    cmp x9,x12
    b.hs Lright
    // Only the left side matters: fill the front from its end.
    sub x9,x4,x0
    cmp x9,x12
    csel x11,x9,x12,lo
    sub x10,x5,x11
    mov x9,x0
1:  ldr x13,[x10],#8
    str x13,[x9],#8
    subs x11,x11,#8
    b.ne 1b
    sub w3,w3,#1
    lsr x1,x12,#3
    b Lpart
Lright:
    // Equal keys from the end down to x5, to the back.
    sub x7,x17,#8
    mov x13,x17
    mov x15,#0x8000000000000000
1:  sub x11,x13,x5
    cmp x11,#512
    b.lo 3f
    sub x13,x13,#512
    MASK64 x9,x13,EQUAL
    cbz x9,1b
    mov w16,#1
2:  clz x11,x9
    lsr x12,x15,x11
    bic x9,x9,x12
    eor x11,x11,#63
    ldr x10,[x13,x11,lsl #3]
    ldr x12,[x7]
    str x12,[x13,x11,lsl #3]
    str x10,[x7],#-8
    cbnz x9,2b
    b 1b
3:  cmp x13,x5
    b.ls 5f
    ldr x10,[x13,#-8]!
    lsr x12,x10,#32
    cmp w12,w8
    b.ne 3b
    mov w16,#1
    ldr x12,[x7]
    str x12,[x13]
    str x10,[x7],#-8
    b 3b
5:  sub x6,x5,#8
    b Lsplit
.p2align 4
Lbits:
    .quad 0x8040201008040201,0x8040201008040201
Lanswer:
    ldr x0,[x0,x2,lsl #3]       // callers use w0
    ret
// Libc heapsort, one-based; stops when position rank is about to be filled
Lheap:
    sub x4,x0,#8
    lsr x5,x1,#1                // root being settled
1:  mov x6,x5
2:  lsl x7,x6,#1
    cmp x7,x1
    b.hi 4f
    ldr x9,[x4,x7,lsl #3]
    b.hs 3f                     // no second child
    add x8,x7,#1
    ldr x10,[x4,x8,lsl #3]
    lsr x11,x9,#32
    lsr x12,x10,#32
    cmp w11,w12
    csel x9,x10,x9,hi
    csel x7,x8,x7,hi
3:  ldr x10,[x4,x6,lsl #3]
    lsr x11,x9,#32
    lsr x12,x10,#32
    cmp w11,w12
    b.hs 4f
    str x9,[x4,x6,lsl #3]
    str x10,[x4,x7,lsl #3]
    mov x6,x7
    b 2b
4:  subs x5,x5,#1
    b.ne 1b
Lpop:
    sub x5,x1,#1
    cmp x5,x2
    b.eq Lroot
    ldr x13,[x4,x1,lsl #3]      // element to reinsert
    lsr x14,x13,#32
    mov x1,x5
    mov x6,#1
1:  lsl x7,x6,#1
    cmp x7,x1
    b.hi 3f
    ldr x9,[x4,x7,lsl #3]
    b.hs 2f
    add x8,x7,#1
    ldr x10,[x4,x8,lsl #3]
    lsr x11,x9,#32
    lsr x12,x10,#32
    cmp w11,w12
    csel x9,x10,x9,hi
    csel x7,x8,x7,hi
2:  str x9,[x4,x6,lsl #3]
    mov x6,x7
    b 1b
3:  cmp x6,#1
    b.eq 4f
    lsr x7,x6,#1
    ldr x9,[x4,x7,lsl #3]
    lsr x10,x9,#32
    cmp w14,w10
    b.hi 4f
    str x9,[x4,x6,lsl #3]
    mov x6,x7
    b 3b
4:  str x13,[x4,x6,lsl #3]
    b Lpop
Lroot:
    ldr w0,[x0]
    ret
