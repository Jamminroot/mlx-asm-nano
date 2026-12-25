// Scalar reference for the paired NEON partition benchmark.
// Pin the tie order used by the Nano worker on Darwin 26C62.
// ID at position rank after macOS qsort(c,n,8,descending), without sorting:
// the same partitions as Libc, followed only on the side holding rank. The
// array is scrambled. Candidate is {uint32 id; float p}, p >= +0, not NaN,
// so keys compare as integers. Needs 0 <= rank < n < 2^31. Leaf, no stack.
//
// Libc: depth limit 2*fls(n)-2, then heapsort; insertion sort for n <= 7;
// median of 3 or, from 41 elements, of 9; a partition without swaps tries an
// insertion sort that gives up after 2+n/4 swaps.
.text
.p2align 4
.globl _nano_ties_scalar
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
_nano_ties_scalar:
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
