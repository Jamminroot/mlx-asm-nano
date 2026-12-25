// float nano_logf(float x): the bits of Darwin 26C62 logf for every float32,
// including zeros, subnormals, infinities and NaN. Leaf, no stack.
//
// libm, in double: x = 2^k*m, i = round(128*(m-1)), r = m*128/(128+i)-1,
// k*ln2+ln(1+i/128) + r*c1 + r*r*(c2+c3*r), every sum fused. For i >= 64,
// k is one larger and ln2 is already subtracted in the table.
.text
.p2align 4
.globl _nano_logf
_nano_logf:
    fmov w0,s0
    sub w2,w0,#0x800,lsl #12
    mov w1,#0x7f000000
    cmp w2,w1
    b.hs 2f                     // not a positive normal number
1:  and w2,w0,#0x7fffff
    add w2,w2,#8,lsl #12
    lsr w2,w2,#16               // i, 0..128
    orr x4,x0,#0x1ff800000
    lsl x4,x4,#29
    fmov d0,x4                  // m
    add w5,w2,#128
    ucvtf d2,w5
    mov x5,#0x4060000000000000
    fmov d3,x5
    fdiv d2,d3,d2               // 128/(128+i), as rounded in libm's table
    fmov d1,#1.0
    fnmsub d1,d0,d2,d1          // r
    adr x1,Lconst
    ldp d16,d17,[x1],#16
    ldp d18,d19,[x1],#16
    ldr d3,[x1,x2,lsl #3]
    mov w3,#0x8000
    movk w3,#0x3f3f,lsl #16
    sub w3,w0,w3
    asr w3,w3,#23
    scvtf d0,w3                 // k
    fmul d2,d1,d1
    fmadd d0,d0,d19,d3
    fmadd d17,d1,d16,d17
    fmadd d0,d1,d18,d0
    fmadd d0,d2,d17,d0
    fcvt s0,d0
    ret
2:  fcmp s0,#0.0
    b.eq 4f
    b.mi 5f
    b.vs 3f
    tbz w2,#31,3f               // +inf
    fmov s1,#1.0                // subnormal: normalize through 1+x
    orr.8b v0,v0,v1
    fsub s0,s0,s1
    fmov w0,s0
    mov w1,#0xc1000000
    add w0,w0,w1
    b 1b
3:  ret
4:  mov w0,#0xff800000          // -inf
    fmov s0,w0
    ret
5:  mov w0,#0x7fc00000          // NaN
    fmov s0,w0
    ret
.p2align 3
Lconst:
    .quad 0x3fd55561555ccbad    // c3, close to 1/3
    .quad 0xbfe00006000349d2    // c2, close to -1/2
    .quad 0x3fefffffffff6666    // c1, close to 1
    .quad 0x3fe62e42fefa39ef    // ln2
    // ln(1+i/128), minus ln2 from i = 64
    .quad 0x0000000000000000,0x3f7fe02a6b106789,0x3f8fc0a8b0fc03e4,0x3f97b91b07d5b11b
    .quad 0x3f9f829b0e783300,0x3fa39e87b9febd60,0x3fa77458f632dcfc,0x3fab42dd711971bf
    .quad 0x3faf0a30c01162a6,0x3fb16536eea37ae1,0x3fb341d7961bd1d1,0x3fb51b073f06183f
    .quad 0x3fb6f0d28ae56b4c,0x3fb8c345d6319b21,0x3fba926d3a4ad563,0x3fbc5e548f5bc743
    .quad 0x3fbe27076e2af2e6,0x3fbfec9131dbeabb,0x3fc0d77e7cd08e59,0x3fc1b72ad52f67a0
    .quad 0x3fc29552f81ff523,0x3fc371fc201e8f74,0x3fc44d2b6ccb7d1e,0x3fc526e5e3a1b438
    .quad 0x3fc5ff3070a793d4,0x3fc6d60fe719d21d,0x3fc7ab890210d909,0x3fc87fa06520c911
    .quad 0x3fc9525a9cf456b4,0x3fca23bc1fe2b563,0x3fcaf3c94e80bff3,0x3fcbc286742d8cd6
    .quad 0x3fcc8ff7c79a9a22,0x3fcd5c216b4fbb91,0x3fce27076e2af2e6,0x3fcef0adcbdc5936
    .quad 0x3fcfb9186d5e3e2b,0x3fd0402594b4d041,0x3fd0a324e27390e3,0x3fd1058bf9ae4ad5
    .quad 0x3fd1675cababa60e,0x3fd1c898c16999fb,0x3fd22941fbcf7966,0x3fd2895a13de86a3
    .quad 0x3fd2e8e2bae11d31,0x3fd347dd9a987d55,0x3fd3a64c556945ea,0x3fd404308686a7e4
    .quad 0x3fd4618bc21c5ec2,0x3fd4be5f957778a1,0x3fd51aad872df82d,0x3fd5767717455a6c
    .quad 0x3fd5d1bdbf5809ca,0x3fd62c82f2b9c795,0x3fd686c81e9b14af,0x3fd6e08eaa2ba1e4
    .quad 0x3fd739d7f6bbd007,0x3fd792a55fdd47a2,0x3fd7eaf83b82afc3,0x3fd842d1da1e8b17
    .quad 0x3fd89a3386c1425b,0x3fd8f11e873662c7,0x3fd947941c2116fb,0x3fd99d958117e08b
    .quad 0xbfd269621134db92,0xbfd214456d0eb8d4,0xbfd1bf99635a6b95,0xbfd16b5ccbacfb73
    .quad 0xbfd1178e8227e47c,0xbfd0c42d676162e3,0xbfd07138604d5862,0xbfd01eae5626c691
    .quad 0xbfcf991c6cb3b379,0xbfcef5ade4dcffe6,0xbfce530effe71012,0xbfcdb13db0d48940
    .quad 0xbfcd1037f2655e7b,0xbfcc6ffbc6f00f71,0xbfcbd087383bd8ad,0xbfcb31d8575bce3d
    .quad 0xbfca93ed3c8ad9e3,0xbfc9f6c407089664,0xbfc95a5adcf7017f,0xbfc8beafeb38fe8c
    .quad 0xbfc823c16551a3c2,0xbfc7898d85444c73,0xbfc6f0128b756abc,0xbfc6574ebe8c133a
    .quad 0xbfc5bf406b543db2,0xbfc527e5e4a1b58d,0xbfc4913d8333b561,0xbfc3fb45a59928cc
    .quad 0xbfc365fcb0159016,0xbfc2d1610c86813a,0xbfc23d712a49c202,0xbfc1aa2b7e23f72a
    .quad 0xbfc1178e8227e47c,0xbfc08598b59e3a07,0xbfbfe89139dbd566,0xbfbec739830a1120
    .quad 0xbfbda727638446a2,0xbfbc885801bc4b23,0xbfbb6ac88dad5b1c,0xbfba4e7640b1bc38
    .quad 0xbfb9335e5d594989,0xbfb8197e2f40e3f0,0xbfb700d30aeac0e1,0xbfb5e95a4d9791cb
    .quad 0xbfb4d3115d207eac,0xbfb3bdf5a7d1ee64,0xbfb2aa04a44717a5,0xbfb1973bd1465567
    .quad 0xbfb08598b59e3a07,0xbfaeea31c006b87c,0xbfaccb73cdddb2cc,0xbfaaaef2d0fb10fc
    .quad 0xbfa894aa149fb343,0xbfa67c94f2d4bb58,0xbfa466aed42de3ea,0xbfa252f32f8d183f
    .quad 0xbfa0415d89e74444,0xbf9c63d2ec14aaf2,0xbf98492528c8cabf,0xbf9432a925980cc1
    .quad 0xbf90205658935847,0xbf882448a388a2aa,0xbf8010157588de71,0xbf70080559588b35
    .quad 0x0000000000000000
