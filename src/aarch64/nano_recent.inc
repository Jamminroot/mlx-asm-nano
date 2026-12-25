// unsigned nano_recent(uint32_t *out, uint32_t *age, const int32_t *ids,
//                      unsigned begin, unsigned end, unsigned cap).
// out[0] is count, then ascending Tekken IDs. age[] holds their last
// committed positions. Caller owns one sequence and resets count at BOS.
// Only consume [begin,end); never read the verifier's provisional rows.
FUNC_START(nano_recent)
    mov w3,w3
    ldr w6,[x0]
    add x7,x0,#4
Lrecent_next:
    cmp w3,w4
    b.hs Lrecent_done
    ldr w8,[x2,x3,lsl #2]
    add w3,w3,#1
    sub w9,w8,#16,lsl #12
    cmp w9,#48,lsl #12
    b.hs Lrecent_next
    mov w9,#0
    mov w10,w6
Lrecent_search:
    cmp w9,w10
    b.hs Lrecent_new
    add w11,w9,w10
    lsr w11,w11,#1
    ldr w12,[x7,x11,lsl #2]
    cmp w12,w8
    b.eq Lrecent_hit
    add w12,w11,#1
    csel w9,w12,w9,lo
    csel w10,w10,w11,lo
    b Lrecent_search
Lrecent_hit:
    str w3,[x1,x11,lsl #2]
    b Lrecent_next
Lrecent_new:
    mov w11,w6
    cmp w6,w5
    b.lo Lrecent_grow
    mov w11,#0
    ldr w12,[x1]
    mov w13,#1
Lrecent_oldest:
    ldr w14,[x1,x13,lsl #2]
    cmp w14,w12
    csel w11,w13,w11,lo
    csel w12,w14,w12,lo
    add w13,w13,#1
    cmp w13,w6
    b.lo Lrecent_oldest
    cmp w9,w11
    b.ls Lrecent_right
    sub w9,w9,#1
Lrecent_left:
    cmp w11,w9
    b.eq Lrecent_insert
    add w10,w11,#1
    ldr w12,[x7,x10,lsl #2]
    ldr w13,[x1,x10,lsl #2]
    str w12,[x7,x11,lsl #2]
    str w13,[x1,x11,lsl #2]
    mov w11,w10
    b Lrecent_left
Lrecent_grow:
    add w6,w6,#1
Lrecent_right:
    cmp w11,w9
    b.eq Lrecent_insert
    sub w10,w11,#1
    ldr w12,[x7,x10,lsl #2]
    ldr w13,[x1,x10,lsl #2]
    str w12,[x7,x11,lsl #2]
    str w13,[x1,x11,lsl #2]
    mov w11,w10
    b Lrecent_right
Lrecent_insert:
    str w8,[x7,x9,lsl #2]
    str w3,[x1,x9,lsl #2]
    b Lrecent_next
Lrecent_done:
    str w6,[x0]
    mov w0,w6
    ret
FUNC_END(nano_recent)
