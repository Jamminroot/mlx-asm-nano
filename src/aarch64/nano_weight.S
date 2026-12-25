#include "../asm_macros.h"

// ARM64 ASM port of lookup() and weight() from src/metal/nano.m:192-214.
// Reuses existing _nano_tensor_name and _gguf_find_tensor.
//
// gguf_tensor_t (64 bytes):
//   +0  name, +8 ndims (u32), +16 dims[0..3] (4x u64), +48 ggml_type (u32), +56 offset (u64)
// gguf_file_t:
//   +0  mmap_base, +8 mmap_size, +16 data_offset, +184 n_tensors, +192 tensors
// NanoWeightMap (32 bytes):
//   +0  base, +8 len, +16 delta, +24 bytes
// Ref (24 bytes):
//   +0  b (id<MTLBuffer>), +8 off, +16 stride

// int nano_lookup(const gguf_file_t *first, const gguf_file_t *second,
//                 const char *name, int layer,
//                 const gguf_tensor_t **tensor_out, const gguf_file_t **owner_out)
// Returns:
//   1  found in first  (*tensor_out = t, *owner_out = first)
//   2  found in second (*tensor_out = t, *owner_out = second)
//   0  not found       (*tensor_out = NULL, *owner_out = second)
//  -1  name overflow   (*tensor_out = NULL, *owner_out = NULL)
FUNC_START(nano_lookup)
Lnano_lookup_entry:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    sub     sp, sp, #128            // char key[128]

    mov     x19, x0                 // first
    mov     x20, x1                 // second
    mov     x21, x4                 // tensor_out
    mov     x22, x5                 // owner_out

    // nano_tensor_name(name, layer, key, 128)
    mov     x0, x2                  // name
    mov     w1, w3                  // signed layer
    mov     x2, sp                  // key
    mov     x3, #128
    bl      _nano_tensor_name
    cmp     x0, #128
    b.hs    Llu_overflow

    // Search first shard
    cbz     x19, Llu_second
    mov     x0, x19
    mov     x1, sp
    bl      _gguf_find_tensor
    cbz     x0, Llu_second
    cbz     x21, 1f
    str     x0, [x21]
1:
    cbz     x22, 2f
    str     x19, [x22]
2:
    mov     w0, #1
    b       Llu_done

Llu_second:
    cbz     x20, Llu_missing
    mov     x0, x20
    mov     x1, sp
    bl      _gguf_find_tensor
    cbz     x0, Llu_missing
    cbz     x21, 1f
    str     x0, [x21]
1:
    cbz     x22, 2f
    str     x20, [x22]
2:
    mov     w0, #2
    b       Llu_done

Llu_missing:
    cbz     x21, 1f
    str     xzr, [x21]
1:
    cbz     x22, 2f
    str     x20, [x22]              // matches nano.m:196 (*owner = t ? &file : &second)
2:
    mov     w0, #0
    b       Llu_done

Llu_overflow:
    cbz     x21, 1f
    str     xzr, [x21]
1:
    cbz     x22, 2f
    str     xzr, [x22]
2:
    mov     w0, #-1

Llu_done:
    mov     sp, x29
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
FUNC_END(nano_lookup)

// int nano_weight_plan(const gguf_file_t *first, const gguf_file_t *second,
//                      const char *name, int layer, unsigned type,
//                      const size_t shape[3], size_t page, NanoWeightMap *out)
// Returns:
//   0  ok (fills *out if non-NULL)
//  -1  tensor name overflow
//  -2  tensor not found
//  -3  type or shape mismatch
//  -4  byte size / offset / bounds overflow
//  -5  invalid page size (page == 0)
FUNC_START(nano_weight_plan)
Lnano_weight_plan_entry:
    stp     x29, x30, [sp, #-64]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    sub     sp, sp, #16             // [sp+0]=t, [sp+8]=g

    mov     w19, w4                 // type
    mov     x20, x5                 // shape[3]
    mov     x21, x6                 // page
    mov     x22, x7                 // out

    mov     x4, sp                  // &t
    add     x5, sp, #8              // &g
    bl      Lnano_lookup_entry
    cmp     w0, #0
    b.lt    Lwp_ret                 // -1 (name overflow)
    cbz     w0, Lwp_not_found       // 0 -> -2

    ldp     x23, x24, [sp]          // x23 = t, x24 = g

    // Validate ggml_type, ndims <= 4, dims[0..3]
    ldr     w8, [x23, #48]          // t->ggml_type
    cmp     w8, w19
    b.ne    Lwp_bad_shape
    ldr     w8, [x23, #8]           // t->ndims
    cmp     w8, #4
    b.hi    Lwp_bad_shape

    ldp     x8, x9, [x20]           // k = shape[0], n = shape[1]
    ldr     x10, [x20, #16]         // e = shape[2]
    mov     x11, #1

    ldr     x12, [x23, #16]         // dims[0]
    cmp     x12, x8
    b.ne    Lwp_bad_shape

    ldr     x12, [x23, #24]         // dims[1] ?: 1
    cmp     x12, #0
    csel    x12, x11, x12, eq
    cmp     x12, x9
    b.ne    Lwp_bad_shape

    ldr     x12, [x23, #32]         // dims[2] ?: 1
    cmp     x12, #0
    csel    x12, x11, x12, eq
    cmp     x12, x10
    b.ne    Lwp_bad_shape

    ldr     x12, [x23, #40]         // dims[3] <= 1
    cmp     x12, #1
    b.hi    Lwp_bad_shape

    // Byte count: elems = k * n * e (with 64-bit overflow check)
    mul     x12, x8, x9
    umulh   x13, x8, x9
    cbnz    x13, Lwp_bad_bounds
    mul     x14, x12, x10
    umulh   x13, x12, x10
    cbnz    x13, Lwp_bad_bounds

    // type == 39 -> (elems / 32) * 17; type == 0 -> elems * 4; else -> elems * 2
    cmp     w19, #39
    b.ne    Lwp_dense_bytes
    lsr     x14, x14, #5
    mov     x15, #17
    mul     x10, x14, x15           // max (2^59-1)*17 < 2^64, cannot overflow
    b       Lwp_bounds

Lwp_dense_bytes:
    cbnz    w19, Lwp_bf16_bytes
    lsr     x13, x14, #62
    cbnz    x13, Lwp_bad_bounds
    lsl     x10, x14, #2
    b       Lwp_bounds

Lwp_bf16_bytes:
    lsr     x13, x14, #63
    cbnz    x13, Lwp_bad_bounds
    lsl     x10, x14, #1

Lwp_bounds:
    // Validate page > 0
    cbz     x21, Lwp_bad_page

    // off = g->data_offset + t->offset; check off >= data_offset && off <= mmap_size && bytes <= mmap_size - off
    ldp     x11, x12, [x24]         // mmap_base, mmap_size
    ldr     x13, [x24, #16]         // data_offset
    ldr     x14, [x23, #56]         // t->offset
    adds    x15, x13, x14           // off (carry => wrap => off < data_offset)
    b.cs    Lwp_bad_bounds
    cmp     x15, x12
    b.hi    Lwp_bad_bounds
    sub     x16, x12, x15           // mmap_size - off
    cmp     x10, x16
    b.hi    Lwp_bad_bounds

    // delta = off % page; len = ((bytes + delta + page - 1) / page) * page
    udiv    x16, x15, x21
    msub    x17, x16, x21, x15      // delta = off % page
    adds    x8, x10, x17            // bytes + delta
    b.cs    Lwp_bad_bounds
    sub     x9, x21, #1             // page - 1
    adds    x8, x8, x9              // bytes + delta + page - 1
    b.cs    Lwp_bad_bounds
    udiv    x8, x8, x21
    mul     x9, x8, x21             // len (<= sum <= UINT64_MAX)
    sub     x14, x15, x17           // off - delta
    add     x14, x11, x14           // base = mmap_base + off - delta

    cbz     x22, 1f
    stp     x14, x9, [x22]          // base, len
    stp     x17, x10, [x22, #16]    // delta, bytes
1:
    mov     w0, #0
    b       Lwp_ret

Lwp_not_found:
    mov     w0, #-2
    b       Lwp_ret
Lwp_bad_shape:
    mov     w0, #-3
    b       Lwp_ret
Lwp_bad_bounds:
    mov     w0, #-4
    b       Lwp_ret
Lwp_bad_page:
    mov     w0, #-5

Lwp_ret:
    mov     sp, x29
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #64
    ret
FUNC_END(nano_weight_plan)

// int nano_weight(id<MTLDevice> gpu, const gguf_file_t *first,
//                 const gguf_file_t *second, const char *name, int layer,
//                 unsigned type, const size_t shape[3], Ref *out)
// Returns 0 on success (fills *out = {buf, delta, 0}), or -1..-5 from plan,
// or -6 if newBufferWithBytesNoCopy: returned nil.
FUNC_START(nano_weight)
    stp     x29, x30, [sp, #-80]!
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    sub     sp, sp, #32             // NanoWeightMap at [sp+0..31]

    mov     x19, x0                 // gpu
    mov     x20, x1                 // first
    mov     x21, x2                 // second
    mov     x22, x3                 // name
    mov     w23, w4                 // layer
    mov     w24, w5                 // type
    mov     x25, x6                 // shape
    mov     x26, x7                 // out

    adrp    x8, _vm_page_size@GOTPAGE
    ldr     x8, [x8, _vm_page_size@GOTPAGEOFF]
    ldr     x6, [x8]
    cmp     x6, #0
    b.le    Lnw_bad_page

    mov     x0, x20                 // first
    mov     x1, x21                 // second
    mov     x2, x22                 // name
    mov     w3, w23                 // layer
    mov     w4, w24                 // type
    mov     x5, x25                 // shape
    mov     x7, sp                  // &map
    bl      Lnano_weight_plan_entry
    cbnz    w0, Lnw_ret

    // [gpu newBufferWithBytesNoCopy:map.base length:map.len
    //      options:MTLResourceStorageModeShared(0) deallocator:nil]
    mov     x0, x19
    ldp     x2, x3, [sp]            // base, len
    mov     x4, #0                  // MTLResourceStorageModeShared
    mov     x5, #0                  // deallocator = nil
    bl      "_objc_msgSend$newBufferWithBytesNoCopy:length:options:deallocator:"
    cbz     x0, Lnw_map_fail

    ldr     x8, [sp, #16]           // map.delta
    stp     x0, x8, [x26]           // out->b, out->off
    str     xzr, [x26, #16]         // out->stride = 0
    mov     w0, #0
    b       Lnw_ret

Lnw_bad_page:
    mov     w0, #-5
    b       Lnw_ret
Lnw_map_fail:
    mov     w0, #-6

Lnw_ret:
    mov     sp, x29
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp], #80
    ret
FUNC_END(nano_weight)
