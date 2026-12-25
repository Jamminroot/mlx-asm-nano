#include "../asm_macros.h"

// ARM64 unified MTP graph & initialization builder.
// Replaces mtpBuild, mtpSyncBuild, mtpForkSelectBuild, mtpForkHighBuild, mtpIndexBuild.
//
// int nano_mtp_build(const NanoMtpBuild *plan, unsigned flags)
//   flags: bit0=precondOk, bit1=abMode(cap=1024 vs 2048), bit2=forkTrace
//   returns 0 on success, or error code 1..12 matching exact C require messages.
//
// Stack frame (1024 bytes):
//   [sp,   #0..#95]   saved x29, x30, x19..x28
//   [sp,  #96..#287]  Ref args[8]  (192 B) -> x23
//   [sp, #288..#1007] Ref slot[30] (720 B) -> x22
//   [sp,#1008..#1023] helper link/scratch save

// Slot byte offsets from x22 (= sp + 288):
#define S_EMB      0
#define S_OUTPUT   24
#define S_GCFG     48
#define S_X        72
#define S_BASE     96
#define S_R        120
#define S_RES      144
#define S_OUT      168
#define S_EXTRA    192
#define S_A        216
#define S_Q        240
#define S_K        264
#define S_V        288
#define S_KV       312
#define S_Y        336
#define S_PROB     360
#define S_PICKS    384
#define S_LATENT   408
#define S_UP       432
#define S_DOWN     456
#define S_FF       480
#define S_INDICES  504
#define S_PEAKS    528
#define S_KEYS     552
#define S_IK       576
#define S_IX       600
#define S_IQ       624
#define S_IW       648
#define S_SCORES   672
#define S_ZERO     696

// NanoMtpBuild field offsets
#define P_DEVICE   0
#define P_SINGLE   8
#define P_SCREEN   16
#define P_PIPES    24
#define P_HIDDEN   32
#define P_PARAMS   40
#define P_CTL      48
#define P_WEIGHT   56
#define P_RESOLVE  64
#define P_FILE     72
#define P_PREVIEW  80
#define P_SAVED    88
#define P_GGUFSZ   96
#define P_LAYER    104
#define P_GRAPHS   112
#define P_GATHER   224
#define P_LINEAR   232
#define P_REFS     240
#define P_CAP      400
#define P_RING     408
#define P_HDNPTR   416
#define P_ARGS     424
#define P_IDXW     432
#define P_SYNCCAP  440
#define P_PRMCAP   448
#define P_FSTW     456
#define P_FCFGW    464
#define P_FTRACE   472
#define P_HIDSW    480
#define P_HCNT     488
#define P_HLPOS    496
#define P_HLTOK    504
#define P_SINPUT   512
#define P_SNORM    520
#define P_SPROJ    528
#define P_SKV      536
#define P_IPROJ    544
#define P_IKEY     552
#define P_NAMES    560

// Graph indices in plan->graphs[0..13]
#define G_READ     0
#define G_BODY     1
#define G_HEAD     2
#define G_SHORT    3
#define G_HIGH     4
#define G_CHOOSE   5
#define G_FORK     6
#define G_KEY      7
#define G_QUERY    8
#define G_FSEL1    9
#define G_FSEL2    10
#define G_HDOT     11
#define G_FHIGH1   12
#define G_FHIGH2   13

// Ref indices in plan->refs[0..19]
#define R_INPUT    0
#define R_PARAMS   1
#define R_SCORES   2
#define R_IPRM0    3
#define R_IPRM1    4
#define R_IPRM2    5
#define R_SYNCA    6
#define R_SYNCB    7
#define R_SYNCX    8
#define R_FSTATS   9
#define R_FSTATE   10
#define R_FCFG     11
#define R_HIDS     12
#define R_HSCORES  13
#define R_IDXW     14
#define R_IDXN     15
#define R_IDXB     16
#define R_IDXK     17
#define R_IDXC     18
#define R_IDXY     19

// Kernel name indices in plan->names[0..48]
#define K_READ_HC     0
#define K_HEAD_SCR    1
#define K_H6_ONE      2
#define K_MTP_GATHER  3
#define K_MTP_LINHC   4
#define K_MTP_INPUT   5
#define K_BF_MV       6
#define K_MTP_NORM    7
#define K_CACHE_KV    8
#define K_MQA         9
#define K_MTP_ADD     10
#define K_ROUTER      11
#define K_SELECT10    12
#define K_EXP_UP      13
#define K_EXP_DOWN    14
#define K_REDUCE10    15
#define K_ACTIVATE    16
#define K_TREE_PEAKS  17
#define K_MTP_PICK    18
#define K_MTP_FORK    19
#define K_INDEX_KEY   20
#define K_INDEX_Q     21
#define K_INDEX_W     22
#define K_INDEX_SC    23
#define K_INDEX_TOP   24
#define K_SYNC_IN     25
#define K_SYNC_NORM   26
#define K_SYNC_P1     27
#define K_SYNC_K1     35
#define K_TILE_STATS  43
#define K_FSEL1       44
#define K_FSEL2       45
#define K_HIGH_SC     46
#define K_FHIGH1      47
#define K_FHIGH2      48

// Helper macro: copy 24-byte Ref from [src] to [dst]
.macro COPY_REF dst, src
    ldp     x9, x10, [\src]
    ldr     x11, [\src, #16]
    stp     x9, x10, [\dst]
    str     x11, [\dst, #16]
.endm

// Helper macro: load address of a local C string into reg
.macro LEA_STR reg, sym
    adrp    \reg, \sym@PAGE
    add     \reg, \reg, \sym@PAGEOFF
.endm

FUNC_START(nano_mtp_build)
    sub     sp, sp, #1024
    stp     x29, x30, [sp, #0]
    mov     x29, sp
    stp     x19, x20, [sp, #16]
    stp     x21, x22, [sp, #32]
    stp     x23, x24, [sp, #48]
    stp     x25, x26, [sp, #64]
    stp     x27, x28, [sp, #80]

    mov     x19, x0                 // x19 = plan
    mov     w20, w1                 // w20 = flags
    ldr     x21, [x19, #P_DEVICE]   // x21 = gpu device
    add     x23, sp, #96            // x23 = Ref args[8]
    add     x22, sp, #288           // x22 = Ref slot[30]
    mov     w24, #0                 // w24 = fileSwitched flag

    // 1. Precondition check (bit 0)
    tbz     w20, #0, Lerr_precond

    // 2. Validate single.n >= 2 and single.steps[n-2].pipeline == pipelines[@"read_hc"]
    ldr     x26, [x19, #P_SINGLE]
    add     x8, x26, #0x70, lsl #12
    ldr     w27, [x8]               // single->n
    cmp     w27, #2
    b.lo    Lerr_readout
    sub     w27, w27, #2
    mov     w9, #224
    madd    x26, x27, x9, x26       // x26 = &single->steps[n-2]
    mov     w0, #K_READ_HC
    bl      Ldict_lookup
    ldr     x9, [x26]               // step.pipeline
    cmp     x9, x0
    b.ne    Lerr_readout

    // mtpRead.steps[0] = single.steps[n-2]; mtpRead.steps[0].grid = ROWS; mtpRead.n = 1;
    ldr     x27, [x19, #(P_GRAPHS + G_READ * 8)]
    mov     x0, x27
    mov     x1, x26
    mov     x2, #224
    bl      _nano_copy
    mov     w9, #1
    str     w9, [x27, #24]          // grid = ROWS (1)
    add     x8, x27, #0x70, lsl #12
    str     w9, [x8]                // mtpRead.n = 1

    // 3. layer = -1; load emb and output from main file
    ldr     x8, [x19, #P_LAYER]
    mov     w9, #-1
    str     w9, [x8]

    LEA_STR x0, Lstr_token_embd
    mov     w1, #30
    mov     x2, #3072
    mov     x3, #0x40000            // 262144
    mov     x4, #1
    add     x8, x22, #S_EMB
    bl      Lcall_weight

    LEA_STR x0, Lstr_output
    mov     w1, #30
    mov     x2, #3072
    mov     x3, #0x40000
    mov     x4, #1
    add     x8, x22, #S_OUTPUT
    bl      Lcall_weight

    // 4. saved = file; file = preview; layer = 40;
    ldr     x0, [x19, #P_SAVED]
    ldr     x1, [x19, #P_FILE]
    ldr     x2, [x19, #P_GGUFSZ]
    bl      _nano_copy
    ldr     x0, [x19, #P_FILE]
    ldr     x1, [x19, #P_PREVIEW]
    ldr     x2, [x19, #P_GGUFSZ]
    bl      _nano_copy
    mov     w24, #1                 // mark switched so any error restores file & layer
    ldr     x8, [x19, #P_LAYER]
    mov     w9, #40
    str     w9, [x8]

    // 5. mtpCapacity = (flags & 2) ? 1024 : 2048
    mov     w9, #1024
    mov     w10, #2048
    tst     w20, #2
    csel    w25, w9, w10, ne
    ldr     x8, [x19, #P_CAP]
    str     w25, [x8]

    // mtpInput = buf(mtpCapacity * 3072)
    mov     w9, #3072
    umull   x0, w25, w9
    ldr     x8, [x19, #(P_REFS + R_INPUT * 8)]
    bl      Lalloc_buf

    // mtpParams = buf(2 * (CTX + 4)) = 131080
    mov     x0, #0x20000
    add     x0, x0, #8
    ldr     x8, [x19, #(P_REFS + R_PARAMS * 8)]
    bl      Lalloc_buf

    // mtpScores = buf(262144)
    mov     x0, #0x40000
    ldr     x8, [x19, #(P_REFS + R_SCORES * 8)]
    bl      Lalloc_buf

    // mtpRing = mtpInput.b.contents; mtpHidden = hidden.b.contents; mtpArgs = mtpParams.b.contents
    ldr     x8, [x19, #(P_REFS + R_INPUT * 8)]
    ldr     x0, [x8]
    bl      Lget_contents
    ldr     x8, [x19, #P_RING]
    str     x0, [x8]

    ldr     x8, [x19, #P_HIDDEN]
    ldr     x0, [x8]
    bl      Lget_contents
    ldr     x8, [x19, #P_HDNPTR]
    str     x0, [x8]

    ldr     x8, [x19, #(P_REFS + R_PARAMS * 8)]
    ldr     x0, [x8]
    bl      Lget_contents
    ldr     x8, [x19, #P_ARGS]
    str     x0, [x8]

    // 6. gatherCfg = dfConfig(mtpCapacity, 0) = buf(2){mtpCapacity, 0}
    mov     x0, #2
    add     x8, x22, #S_GCFG
    bl      Lalloc_buf
    ldr     x0, [x22, #S_GCFG]
    bl      Lget_contents
    stp     w25, wzr, [x0]

    // mtpGatherStep: zero 224B, then populate directly (exact match to push(&gather,...))
    ldr     x26, [x19, #P_GATHER]
    mov     x0, x26
    mov     w1, #28                 // 28 * 8 = 224 bytes
Lzero_gather:
    str     xzr, [x0], #8
    subs    w1, w1, #1
    b.ne    Lzero_gather
    mov     w0, #K_MTP_GATHER
    bl      Lresolve_pipe
    str     x0, [x26, #0]
    mov     w9, #768                // 3072 / 4
    mov     w10, #256
    stp     w9, w10, [x26, #12]
    mov     w9, #5
    stp     w9, wzr, [x26, #20]     // n=5, grid=ONE(0)
    add     x8, x26, #32
    ldr     x0, [x19, #P_HIDDEN]
    COPY_REF x8, x0
    add     x8, x8, #24
    ldr     x0, [x19, #(P_REFS + R_INPUT * 8)]
    COPY_REF x8, x0
    add     x8, x8, #24
    ldr     x0, [x19, #P_PARAMS]
    COPY_REF x8, x0
    add     x8, x8, #24
    ldr     x0, [x19, #P_CTL]
    COPY_REF x8, x0
    add     x8, x8, #24
    add     x0, x22, #S_GCFG
    COPY_REF x8, x0

    // mtpLinearStep = mtpRead.steps[0]; pipeline=mtp_linear_hc; args[4..6]=mtpInput,params,gatherCfg; n=7
    ldr     x26, [x19, #P_LINEAR]
    mov     x0, x26
    ldr     x1, [x19, #(P_GRAPHS + G_READ * 8)]
    mov     x2, #224
    bl      _nano_copy
    mov     w0, #K_MTP_LINHC
    bl      Lresolve_pipe
    str     x0, [x26, #0]
    add     x8, x26, #(32 + 4 * 24)
    ldr     x0, [x19, #(P_REFS + R_INPUT * 8)]
    COPY_REF x8, x0
    add     x8, x26, #(32 + 5 * 24)
    ldr     x0, [x19, #P_PARAMS]
    COPY_REF x8, x0
    add     x8, x26, #(32 + 6 * 24)
    add     x0, x22, #S_GCFG
    COPY_REF x8, x0
    mov     w9, #7
    str     w9, [x26, #20]

    // 7. Allocate 18 body scratch buffers into slot[3..20] in exact C order
    LEA_STR x26, Lbody_scratch_words
    mov     w27, #0
    add     x28, x22, #S_X
Lalloc_body_scratch:
    ldr     w0, [x26, x27, lsl #2]
    mov     x8, x28
    bl      Lalloc_buf
    add     x28, x28, #24
    add     w27, w27, #1
    cmp     w27, #18
    b.lo    Lalloc_body_scratch

    // Zero mtpBody.n before pushing 24 steps
    ldr     x26, [x19, #(P_GRAPHS + G_BODY * 8)]
    add     x8, x26, #0x70, lsl #12
    str     wzr, [x8]

    // --- mtpBody[0]: mtp_input(emb, mtpInput, enorm, hnorm, a, mtpParams) ---
    add     x0, x22, #S_EMB
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #(P_REFS + R_INPUT * 8)]
    COPY_REF x8, x0
    LEA_STR x0, Lstr_nextn_enorm
    mov     w1, #0
    mov     x2, #3072
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #48
    bl      Lcall_weight
    LEA_STR x0, Lstr_nextn_hnorm
    mov     w1, #0
    mov     x2, #3072
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #72
    bl      Lcall_weight
    add     x8, x23, #96
    add     x0, x22, #S_A
    COPY_REF x8, x0
    add     x8, x23, #120
    ldr     x0, [x19, #(P_REFS + R_PARAMS * 8)]
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_MTP_INPUT
    mov     w2, #256
    mov     w3, #256
    mov     w5, #6
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[1]: MM("nextn.eh_proj", a, base, 6144, 3072) ---
    LEA_STR x1, Lstr_eh_proj
    add     x2, x22, #S_A
    add     x3, x22, #S_BASE
    mov     w4, #6144
    mov     w5, #3072
    mov     x0, x26
    bl      Lpush_mm

    // --- mtpBody[2]: mtp_norm(base, attn_norm, x) ---
    LEA_STR x1, Lstr_attn_norm
    add     x2, x22, #S_BASE
    add     x3, x22, #S_X
    mov     x0, x26
    bl      Lpush_norm

    // --- mtpBody[3..5]: attn_q, attn_k, attn_v ---
    LEA_STR x1, Lstr_attn_q
    add     x2, x22, #S_X
    add     x3, x22, #S_Q
    mov     w4, #3072
    mov     w5, #4096
    mov     x0, x26
    bl      Lpush_mm

    LEA_STR x1, Lstr_attn_k
    add     x2, x22, #S_X
    add     x3, x22, #S_K
    mov     w4, #3072
    mov     w5, #256
    mov     x0, x26
    bl      Lpush_mm

    LEA_STR x1, Lstr_attn_v
    add     x2, x22, #S_X
    add     x3, x22, #S_V
    mov     w4, #3072
    mov     w5, #256
    mov     x0, x26
    bl      Lpush_mm

    // --- mtpBody[6]: cache_kv(k, v, kv, mtpParams) ---
    add     x0, x22, #S_K
    COPY_REF x23, x0
    add     x8, x23, #24
    add     x0, x22, #S_V
    COPY_REF x8, x0
    add     x8, x23, #48
    add     x0, x22, #S_KV
    COPY_REF x8, x0
    add     x8, x23, #72
    ldr     x0, [x19, #(P_REFS + R_PARAMS * 8)]
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_CACHE_KV
    mov     w2, #256
    mov     w3, #256
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // indices = buf(2048)
    mov     x0, #2048
    add     x8, x22, #S_INDICES
    bl      Lalloc_buf

    // --- mtpBody[7]: mqa(q, kv, y, mtpParams, indices) ---
    add     x0, x22, #S_Q
    COPY_REF x23, x0
    add     x8, x23, #24
    add     x0, x22, #S_KV
    COPY_REF x8, x0
    add     x8, x23, #48
    add     x0, x22, #S_Y
    COPY_REF x8, x0
    add     x8, x23, #72
    ldr     x0, [x19, #(P_REFS + R_PARAMS * 8)]
    COPY_REF x8, x0
    add     x8, x23, #96
    add     x0, x22, #S_INDICES
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_MQA
    mov     w2, #4096
    mov     w3, #256
    mov     w5, #5
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[8]: MM("attn_output", y, out, 4096, 3072) ---
    LEA_STR x1, Lstr_attn_out
    add     x2, x22, #S_Y
    add     x3, x22, #S_OUT
    mov     w4, #4096
    mov     w5, #3072
    mov     x0, x26
    bl      Lpush_mm

    // --- mtpBody[9]: mtp_add(base, out, buf(3072), res) ---
    mov     x0, #3072
    add     x8, x22, #S_ZERO
    bl      Lalloc_buf
    add     x0, x22, #S_BASE
    COPY_REF x23, x0
    add     x8, x23, #24
    add     x0, x22, #S_OUT
    COPY_REF x8, x0
    add     x8, x23, #48
    add     x0, x22, #S_ZERO
    COPY_REF x8, x0
    add     x8, x23, #72
    add     x0, x22, #S_RES
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_MTP_ADD
    mov     w2, #3072
    mov     w3, #256
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[10..11]: ffn_norm, ffn_pre_exp_norm ---
    LEA_STR x1, Lstr_ffn_norm
    add     x2, x22, #S_RES
    add     x3, x22, #S_X
    mov     x0, x26
    bl      Lpush_norm

    LEA_STR x1, Lstr_ffn_pre
    add     x2, x22, #S_BASE
    add     x3, x22, #S_R
    mov     x0, x26
    bl      Lpush_norm

    // --- mtpBody[12]: router(ffn_gate_inp[0,3072,512,1], r, prob) ---
    LEA_STR x0, Lstr_gate_inp
    mov     w1, #0
    mov     x2, #3072
    mov     x3, #512
    mov     x4, #1
    mov     x8, x23
    bl      Lcall_weight
    add     x8, x23, #24
    add     x0, x22, #S_R
    COPY_REF x8, x0
    add     x8, x23, #48
    add     x0, x22, #S_PROB
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_ROUTER
    mov     w2, #16384              // 512 * 32
    mov     w3, #128
    mov     w5, #3
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[13]: select10(prob, exp_probs_b.bias[512], picks) ---
    add     x0, x22, #S_PROB
    COPY_REF x23, x0
    LEA_STR x0, Lstr_exp_bias
    mov     w1, #0
    mov     x2, #512
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #24
    bl      Lcall_weight
    add     x8, x23, #48
    add     x0, x22, #S_PICKS
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_SELECT10
    mov     w2, #32
    mov     w3, #32
    mov     w5, #3
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[14]: MM("ffn_latent_down", r, latent, 3072, 768) ---
    LEA_STR x1, Lstr_lat_down
    add     x2, x22, #S_R
    add     x3, x22, #S_LATENT
    mov     w4, #3072
    mov     w5, #768
    mov     x0, x26
    bl      Lpush_mm

    // --- mtpBody[15]: expert_up(ffn_up_exps[39,768,4096,512], latent, up, picks) ---
    LEA_STR x0, Lstr_up_exps
    mov     w1, #39
    mov     x2, #768
    mov     x3, #4096
    mov     x4, #512
    mov     x8, x23
    bl      Lcall_weight
    add     x8, x23, #24
    add     x0, x22, #S_LATENT
    COPY_REF x8, x0
    add     x8, x23, #48
    add     x0, x22, #S_UP
    COPY_REF x8, x0
    add     x8, x23, #72
    add     x0, x22, #S_PICKS
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_EXP_UP
    mov     w2, #0x50000            // 40960 * 8 = 327680
    mov     w3, #128
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[16]: expert_down(ffn_down_exps[39,4096,768,512], up, down, picks) ---
    LEA_STR x0, Lstr_down_exps
    mov     w1, #39
    mov     x2, #4096
    mov     x3, #768
    mov     x4, #512
    mov     x8, x23
    bl      Lcall_weight
    add     x8, x23, #24
    add     x0, x22, #S_UP
    COPY_REF x8, x0
    add     x8, x23, #48
    add     x0, x22, #S_DOWN
    COPY_REF x8, x0
    add     x8, x23, #72
    add     x0, x22, #S_PICKS
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_EXP_DOWN
    mov     w2, #61440              // 7680 * 8
    mov     w3, #128
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[17]: reduce10(down, picks, ffn_routed_norm[768], latent) ---
    add     x0, x22, #S_DOWN
    COPY_REF x23, x0
    add     x8, x23, #24
    add     x0, x22, #S_PICKS
    COPY_REF x8, x0
    LEA_STR x0, Lstr_routed_norm
    mov     w1, #0
    mov     x2, #768
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #48
    bl      Lcall_weight
    add     x8, x23, #72
    add     x0, x22, #S_LATENT
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_REDUCE10
    mov     w2, #256
    mov     w3, #256
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[18..21]: ffn_latent_up, ffn_up_shexp, activate, ffn_down_shexp ---
    LEA_STR x1, Lstr_lat_up
    add     x2, x22, #S_LATENT
    add     x3, x22, #S_EXTRA
    mov     w4, #768
    mov     w5, #3072
    mov     x0, x26
    bl      Lpush_mm

    LEA_STR x1, Lstr_up_shexp
    add     x2, x22, #S_X
    add     x3, x22, #S_FF
    mov     w4, #3072
    mov     w5, #4096
    mov     x0, x26
    bl      Lpush_mm

    add     x0, x22, #S_FF
    COPY_REF x23, x0
    mov     x0, x26
    mov     w1, #K_ACTIVATE
    mov     w2, #4096
    mov     w3, #256
    mov     w5, #1
    mov     w6, #0
    bl      Lpush_args

    LEA_STR x1, Lstr_down_shexp
    add     x2, x22, #S_FF
    add     x3, x22, #S_OUT
    mov     w4, #4096
    mov     w5, #3072
    mov     x0, x26
    bl      Lpush_mm

    // --- mtpBody[22]: mtp_add(res, out, extra, base) ---
    add     x0, x22, #S_RES
    COPY_REF x23, x0
    add     x8, x23, #24
    add     x0, x22, #S_OUT
    COPY_REF x8, x0
    add     x8, x23, #48
    add     x0, x22, #S_EXTRA
    COPY_REF x8, x0
    add     x8, x23, #72
    add     x0, x22, #S_BASE
    COPY_REF x8, x0
    mov     x0, x26
    mov     w1, #K_MTP_ADD
    mov     w2, #3072
    mov     w3, #256
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // --- mtpBody[23]: mtp_norm(base, nextn.shared_head_norm, x) ---
    LEA_STR x1, Lstr_shared_norm
    add     x2, x22, #S_BASE
    add     x3, x22, #S_X
    mov     x0, x26
    bl      Lpush_norm

    // 8. mtpHead: mtpMV(&mtpHead, output, x, mtpScores, 3072, 262144)
    ldr     x27, [x19, #(P_GRAPHS + G_HEAD * 8)]
    add     x8, x27, #0x70, lsl #12
    str     wzr, [x8]
    mov     x0, x27
    add     x1, x22, #S_OUTPUT
    add     x2, x22, #S_X
    ldr     x3, [x19, #(P_REFS + R_SCORES * 8)]
    mov     w4, #3072
    mov     w5, #0x40000
    bl      Lpush_mv_ref

    // 9. Validate screen (n >= 2, head_screen, h6_one) and build mtpShort, mtpHigh
    ldr     x27, [x19, #P_SCREEN]
    add     x8, x27, #0x70, lsl #12
    ldr     w9, [x8]
    cmp     w9, #2
    b.lo    Lerr_screen
    mov     w0, #K_HEAD_SCR
    bl      Ldict_lookup
    ldr     x9, [x27, #0]
    cmp     x9, x0
    b.ne    Lerr_screen
    mov     w0, #K_H6_ONE
    bl      Ldict_lookup
    ldr     x9, [x27, #224]
    cmp     x9, x0
    b.ne    Lerr_screen

    // mtpShort.steps[0] = screen.steps[0]; args[2]=x; args[3]=mtpScores; n=1
    ldr     x28, [x19, #(P_GRAPHS + G_SHORT * 8)]
    mov     x0, x28
    mov     x1, x27
    mov     x2, #224
    bl      _nano_copy
    add     x8, x28, #(32 + 2 * 24)
    add     x0, x22, #S_X
    COPY_REF x8, x0
    add     x8, x28, #(32 + 3 * 24)
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x8, x0
    mov     w9, #1
    add     x8, x28, #0x70, lsl #12
    str     w9, [x8]

    // mtpHigh.steps[0] = screen.steps[1]; args[2]=x; args[3]=mtpScores; n=1
    ldr     x28, [x19, #(P_GRAPHS + G_HIGH * 8)]
    mov     x0, x28
    add     x1, x27, #224
    mov     x2, #224
    bl      _nano_copy
    add     x8, x28, #(32 + 2 * 24)
    add     x0, x22, #S_X
    COPY_REF x8, x0
    add     x8, x28, #(32 + 3 * 24)
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x8, x0
    mov     w9, #1
    add     x8, x28, #0x70, lsl #12
    str     w9, [x8]

    // 10. peaks = buf(128); mtpChoose & mtpFork
    mov     x0, #128
    add     x8, x22, #S_PEAKS
    bl      Lalloc_buf

    ldr     x27, [x19, #(P_GRAPHS + G_CHOOSE * 8)]
    add     x8, x27, #0x70, lsl #12
    str     wzr, [x8]
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x23, x0
    add     x8, x23, #24
    add     x0, x22, #S_PEAKS
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_TREE_PEAKS
    mov     w2, #16384
    mov     w3, #256
    mov     w5, #2
    mov     w6, #0
    bl      Lpush_args

    add     x0, x22, #S_PEAKS
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #(P_REFS + R_PARAMS * 8)]
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #P_PARAMS]
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_MTP_PICK
    mov     w2, #32
    mov     w3, #32
    mov     w5, #3
    mov     w6, #0
    bl      Lpush_args

    // mtpFork.steps[0] = mtpChoose.steps[0]; mtpFork.n = 1; push mtp_fork
    ldr     x28, [x19, #(P_GRAPHS + G_FORK * 8)]
    mov     x0, x28
    mov     x1, x27
    mov     x2, #224
    bl      _nano_copy
    mov     w9, #1
    add     x8, x28, #0x70, lsl #12
    str     w9, [x8]
    add     x0, x22, #S_PEAKS
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #(P_REFS + R_PARAMS * 8)]
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #P_PARAMS]
    COPY_REF x8, x0
    add     x8, x23, #72
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x8, x0
    mov     x0, x28
    mov     w1, #K_MTP_FORK
    mov     w2, #32
    mov     w3, #32
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // 11. Indexer buffers: keys(CTX*64), ik(16384), ix(3072), iq(512), iw(4), scores(CTX)
    LEA_STR x27, Lidx_scratch_words
    mov     w28, #0
Lalloc_idx_scratch:
    ldr     w0, [x27, x28, lsl #2]
    mov     w9, #24
    add     x8, x22, #S_KEYS
    madd    x8, x28, x9, x8
    bl      Lalloc_buf
    add     w28, w28, #1
    cmp     w28, #6
    b.lo    Lalloc_idx_scratch

    // mtpKey: MM("indexer.attn_k", x, ik, 3072, 128) + index_key (grid=ROWS)
    ldr     x27, [x19, #(P_GRAPHS + G_KEY * 8)]
    add     x8, x27, #0x70, lsl #12
    str     wzr, [x8]
    LEA_STR x1, Lstr_idx_k
    add     x2, x22, #S_X
    add     x3, x22, #S_IK
    mov     w4, #3072
    mov     w5, #128
    mov     x0, x27
    bl      Lpush_mm

    add     x0, x22, #S_IK
    COPY_REF x23, x0
    LEA_STR x0, Lstr_idx_kn
    mov     w1, #0
    mov     x2, #128
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #24
    bl      Lcall_weight
    LEA_STR x0, Lstr_idx_knb
    mov     w1, #0
    mov     x2, #128
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #48
    bl      Lcall_weight
    add     x8, x23, #72
    add     x0, x22, #S_KEYS
    COPY_REF x8, x0
    add     x8, x23, #96
    ldr     x0, [x19, #(P_REFS + R_PARAMS * 8)]
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_INDEX_KEY
    mov     w2, #128
    mov     w3, #128
    mov     w5, #5
    mov     w6, #1                  // grid = ROWS
    bl      Lpush_args

    // mtpIndexParams[0..2] = buf(2*BATCH+2 = 1026), mtpIndexWords[0..2] = contents
    mov     w28, #0
Lalloc_idx_params:
    mov     x0, #1026
    add     x9, x19, #(P_REFS + R_IPRM0 * 8)
    ldr     x8, [x9, x28, lsl #3]
    bl      Lalloc_buf
    add     x9, x19, #(P_REFS + R_IPRM0 * 8)
    ldr     x8, [x9, x28, lsl #3]
    ldr     x0, [x8]
    bl      Lget_contents
    ldr     x9, [x19, #P_IDXW]
    str     x0, [x9, x28, lsl #3]
    add     w28, w28, #1
    cmp     w28, #3
    b.lo    Lalloc_idx_params

    // mtpQuery (5 steps)
    ldr     x27, [x19, #(P_GRAPHS + G_QUERY * 8)]
    add     x8, x27, #0x70, lsl #12
    str     wzr, [x8]

    // [0] index_query(x, q_norm, q_norm.bias, ix)
    add     x0, x22, #S_X
    COPY_REF x23, x0
    LEA_STR x0, Lstr_idx_qn
    mov     w1, #0
    mov     x2, #3072
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #24
    bl      Lcall_weight
    LEA_STR x0, Lstr_idx_qnb
    mov     w1, #0
    mov     x2, #3072
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #48
    bl      Lcall_weight
    add     x8, x23, #72
    add     x0, x22, #S_IX
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_INDEX_Q
    mov     w2, #256
    mov     w3, #256
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // [1] MM("indexer.attn_q_b", ix, iq, 3072, 512)
    LEA_STR x1, Lstr_idx_qb
    add     x2, x22, #S_IX
    add     x3, x22, #S_IQ
    mov     w4, #3072
    mov     w5, #512
    mov     x0, x27
    bl      Lpush_mm

    // [2] index_weights(x, indexer.proj[0,3072,4,1], iw)
    add     x0, x22, #S_X
    COPY_REF x23, x0
    LEA_STR x0, Lstr_idx_proj
    mov     w1, #0
    mov     x2, #3072
    mov     x3, #4
    mov     x4, #1
    add     x8, x23, #24
    bl      Lcall_weight
    add     x8, x23, #48
    add     x0, x22, #S_IW
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_INDEX_W
    mov     w2, #128
    mov     w3, #128
    mov     w5, #3
    mov     w6, #0
    bl      Lpush_args

    // [3] index_score(iq, keys, iw, scores, mtpIndexParams[0])
    add     x0, x22, #S_IQ
    COPY_REF x23, x0
    add     x8, x23, #24
    add     x0, x22, #S_KEYS
    COPY_REF x8, x0
    add     x8, x23, #48
    add     x0, x22, #S_IW
    COPY_REF x8, x0
    add     x8, x23, #72
    add     x0, x22, #S_SCORES
    COPY_REF x8, x0
    add     x8, x23, #96
    ldr     x0, [x19, #(P_REFS + R_IPRM0 * 8)]
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_INDEX_SC
    mov     w2, #0x200000           // CTX * 32 = 2097152
    mov     w3, #128
    mov     w5, #5
    mov     w6, #0
    bl      Lpush_args

    // [4] index_top(scores, indices, mtpIndexParams[0])
    add     x0, x22, #S_SCORES
    COPY_REF x23, x0
    add     x8, x23, #24
    add     x0, x22, #S_INDICES
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #(P_REFS + R_IPRM0 * 8)]
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_INDEX_TOP
    mov     w2, #256
    mov     w3, #256
    mov     w5, #3
    mov     w6, #0
    bl      Lpush_args

    // Restore file = saved; layer = -1;
    ldr     x0, [x19, #P_FILE]
    ldr     x1, [x19, #P_SAVED]
    ldr     x2, [x19, #P_GGUFSZ]
    bl      _nano_copy
    ldr     x8, [x19, #P_LAYER]
    mov     w9, #-1
    str     w9, [x8]
    mov     w24, #0

    // =========================================================================
    // Part 2: mtpSyncBuild()
    // =========================================================================
    ldr     x8, [x19, #(P_REFS + R_INPUT * 8)]
    ldr     x0, [x8]
    bl      "_objc_msgSend$length"
    mov     x9, #12288              // 3072 * 4
    udiv    x0, x0, x9
    ldr     x8, [x19, #P_SYNCCAP]
    str     x0, [x8]

    ldr     x8, [x19, #(P_REFS + R_PARAMS * 8)]
    ldr     x0, [x8]
    bl      "_objc_msgSend$length"
    lsr     x0, x0, #3
    ldr     x8, [x19, #P_PRMCAP]
    str     x0, [x8]

    // Verify mtpBody.n >= 7 and steps[0..6] pipelines
    add     x8, x26, #0x70, lsl #12
    ldr     w9, [x8]
    cmp     w9, #7
    b.lo    Lerr_body_miss

    LEA_STR x27, Lsync_step_kidx
    mov     w28, #0
Lchk_sync_steps:
    ldrb    w0, [x27, x28]
    bl      Ldict_lookup
    mov     w9, #224
    madd    x10, x28, x9, x26
    ldr     x10, [x10]              // mtpBody.steps[j].pipeline
    cmp     x10, x0
    b.ne    Lerr_sync_graph
    add     w28, w28, #1
    cmp     w28, #7
    b.lo    Lchk_sync_steps

    // Verify step 1 cfg == {6144, 3072, 3072}
    ldr     x0, [x26, #(224 + 32)]
    bl      Lget_contents
    ldp     w9, w10, [x0]
    ldr     w11, [x0, #8]
    mov     w12, #6144
    cmp     w9, w12
    b.ne    Lerr_sync_inproj
    cmp     w10, #3072
    b.ne    Lerr_sync_inproj
    cmp     w11, #3072
    b.ne    Lerr_sync_inproj

    // Verify steps 4..5 cfg == {3072, 256}
    mov     w28, #4
Lchk_sync_kv:
    mov     w9, #224
    madd    x10, x28, x9, x26
    ldr     x0, [x10, #32]
    bl      Lget_contents
    ldp     w9, w10, [x0]
    cmp     w9, #3072
    b.ne    Lerr_sync_kvproj
    cmp     w10, #256
    b.ne    Lerr_sync_kvproj
    add     w28, w28, #1
    cmp     w28, #6
    b.lo    Lchk_sync_kv

    // Resolve mtpSyncInput & mtpSyncNorm
    mov     w0, #K_SYNC_IN
    bl      Lresolve_pipe
    ldr     x8, [x19, #P_SINPUT]
    str     x0, [x8]
    mov     w0, #K_SYNC_NORM
    bl      Lresolve_pipe
    ldr     x8, [x19, #P_SNORM]
    str     x0, [x8]

    // Resolve mtpSyncProj[1..8] & mtpSyncKV[1..8] and check pipeline limits
    mov     w28, #1
Lresolve_sync_tiles:
    add     w0, w28, #(K_SYNC_P1 - 1)
    bl      Lresolve_pipe
    ldr     x8, [x19, #P_SPROJ]
    str     x0, [x8, x28, lsl #3]
    mov     x27, x0                 // save proj[n]

    add     w0, w28, #(K_SYNC_K1 - 1)
    bl      Lresolve_pipe
    ldr     x8, [x19, #P_SKV]
    str     x0, [x8, x28, lsl #3]
    mov     x26, x0                 // save kv[n]

    mov     x0, x27
    bl      "_objc_msgSend$threadExecutionWidth"
    cmp     x0, #32
    b.ne    Lerr_sync_plim
    mov     x0, x26
    bl      "_objc_msgSend$threadExecutionWidth"
    cmp     x0, #32
    b.ne    Lerr_sync_plim
    mov     x0, x27
    bl      "_objc_msgSend$maxTotalThreadsPerThreadgroup"
    cmp     x0, #128
    b.lo    Lerr_sync_plim
    mov     x0, x26
    bl      "_objc_msgSend$maxTotalThreadsPerThreadgroup"
    cmp     x0, #128
    b.lo    Lerr_sync_plim

    add     w28, w28, #1
    cmp     w28, #9
    b.lo    Lresolve_sync_tiles

    // Check mtpSyncInput / mtpSyncNorm maxTotalThreadsPerThreadgroup >= 256
    ldr     x8, [x19, #P_SINPUT]
    ldr     x0, [x8]
    bl      "_objc_msgSend$maxTotalThreadsPerThreadgroup"
    cmp     x0, #256
    b.lo    Lerr_sync_nlim
    ldr     x8, [x19, #P_SNORM]
    ldr     x0, [x8]
    bl      "_objc_msgSend$maxTotalThreadsPerThreadgroup"
    cmp     x0, #256
    b.lo    Lerr_sync_nlim

    // Allocate mtpSyncA(128*6144), mtpSyncBase(128*3072), mtpSyncX(128*3072)
    mov     x0, #0xc0000            // 786432
    ldr     x8, [x19, #(P_REFS + R_SYNCA * 8)]
    bl      Lalloc_buf
    mov     x0, #0x60000            // 393216
    ldr     x8, [x19, #(P_REFS + R_SYNCB * 8)]
    bl      Lalloc_buf
    mov     x0, #0x60000            // 393216
    ldr     x8, [x19, #(P_REFS + R_SYNCX * 8)]
    bl      Lalloc_buf

    // =========================================================================
    // Part 3: mtpForkSelectBuild()
    // =========================================================================
    mov     x0, #512                // 64 * 8
    ldr     x8, [x19, #(P_REFS + R_FSTATS * 8)]
    bl      Lalloc_buf
    mov     x0, #32
    ldr     x8, [x19, #(P_REFS + R_FSTATE * 8)]
    bl      Lalloc_buf
    mov     x0, #4
    ldr     x8, [x19, #(P_REFS + R_FCFG * 8)]
    bl      Lalloc_buf

    ldr     x8, [x19, #(P_REFS + R_FSTATE * 8)]
    ldr     x0, [x8]
    bl      Lget_contents
    ldr     x8, [x19, #P_FSTW]
    str     x0, [x8]

    ldr     x8, [x19, #(P_REFS + R_FCFG * 8)]
    ldr     x0, [x8]
    bl      Lget_contents
    ldr     x8, [x19, #P_FCFGW]
    str     x0, [x8]

    ubfx    w9, w20, #2, #1
    ldr     x8, [x19, #P_FTRACE]
    str     w9, [x8]

    // mtpForkSel1: mtp_tile_stats + mtp_fork_sel1
    ldr     x27, [x19, #(P_GRAPHS + G_FSEL1 * 8)]
    add     x8, x27, #0x70, lsl #12
    str     wzr, [x8]
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #P_CTL]
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #(P_REFS + R_FSTATS * 8)]
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_TILE_STATS
    mov     w2, #16384
    mov     w3, #256
    mov     w5, #3
    mov     w6, #0
    bl      Lpush_args

    ldr     x0, [x19, #(P_REFS + R_FSTATS * 8)]
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #(P_REFS + R_PARAMS * 8)]
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #P_PARAMS]
    COPY_REF x8, x0
    add     x8, x23, #72
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x8, x0
    add     x8, x23, #96
    ldr     x0, [x19, #P_CTL]
    COPY_REF x8, x0
    add     x8, x23, #120
    ldr     x0, [x19, #(P_REFS + R_FSTATE * 8)]
    COPY_REF x8, x0
    mov     x0, x27
    mov     w1, #K_FSEL1
    mov     w2, #32
    mov     w3, #32
    mov     w5, #6
    mov     w6, #0
    bl      Lpush_args

    // mtpForkSel2: copy mtpForkSel1[0], n=1, push mtp_fork_sel2
    ldr     x28, [x19, #(P_GRAPHS + G_FSEL2 * 8)]
    mov     x0, x28
    mov     x1, x27
    mov     x2, #224
    bl      _nano_copy
    mov     w9, #1
    add     x8, x28, #0x70, lsl #12
    str     w9, [x8]
    ldr     x0, [x19, #(P_REFS + R_FSTATS * 8)]
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #P_PARAMS]
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x8, x0
    add     x8, x23, #72
    ldr     x0, [x19, #P_CTL]
    COPY_REF x8, x0
    add     x8, x23, #96
    ldr     x0, [x19, #(P_REFS + R_FSTATE * 8)]
    COPY_REF x8, x0
    add     x8, x23, #120
    ldr     x0, [x19, #(P_REFS + R_FCFG * 8)]
    COPY_REF x8, x0
    mov     x0, x28
    mov     w1, #K_FSEL2
    mov     w2, #32
    mov     w3, #32
    mov     w5, #6
    mov     w6, #0
    bl      Lpush_args

    // =========================================================================
    // Part 4: mtpForkHighBuild()
    // =========================================================================
    mov     x0, #257
    ldr     x8, [x19, #(P_REFS + R_HIDS * 8)]
    bl      Lalloc_buf
    mov     x0, #256
    ldr     x8, [x19, #(P_REFS + R_HSCORES * 8)]
    bl      Lalloc_buf

    ldr     x8, [x19, #(P_REFS + R_HIDS * 8)]
    ldr     x0, [x8]
    bl      Lget_contents
    ldr     x8, [x19, #P_HIDSW]
    str     x0, [x8]
    str     wzr, [x0]               // mtpHighIdsWords[0] = 0
    ldr     x8, [x19, #P_HCNT]
    str     wzr, [x8]               // mtpHighCount = 0
    ldr     x8, [x19, #P_HLPOS]
    mov     w9, #-1                 // UINT_MAX
    str     w9, [x8]
    ldr     x8, [x19, #P_HLTOK]
    str     wzr, [x8]               // mtpHighLastTok = 0

    // mtpHighDot: mtp_high_scores(mtpHead[0].args[1], mtpShort[0].args[2], mtpHighIds, mtpHighScores)
    ldr     x28, [x19, #(P_GRAPHS + G_HDOT * 8)]
    add     x8, x28, #0x70, lsl #12
    str     wzr, [x8]
    ldr     x0, [x19, #(P_GRAPHS + G_HEAD * 8)]
    add     x0, x0, #(32 + 1 * 24)
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #(P_GRAPHS + G_SHORT * 8)]
    add     x0, x0, #(32 + 2 * 24)
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #(P_REFS + R_HIDS * 8)]
    COPY_REF x8, x0
    add     x8, x23, #72
    ldr     x0, [x19, #(P_REFS + R_HSCORES * 8)]
    COPY_REF x8, x0
    mov     x0, x28
    mov     w1, #K_HIGH_SC
    mov     w2, #128
    mov     w3, #128
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args

    // mtpForkHigh1: copy mtpForkSel1[0], n=1, push mtp_fork_high1 (8 args)
    ldr     x28, [x19, #(P_GRAPHS + G_FHIGH1 * 8)]
    mov     x0, x28
    mov     x1, x27                 // x27 still == &mtpForkSel1
    mov     x2, #224
    bl      _nano_copy
    mov     w9, #1
    add     x8, x28, #0x70, lsl #12
    str     w9, [x8]
    ldr     x0, [x19, #(P_REFS + R_FSTATS * 8)]
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #(P_REFS + R_PARAMS * 8)]
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #P_PARAMS]
    COPY_REF x8, x0
    add     x8, x23, #72
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x8, x0
    add     x8, x23, #96
    ldr     x0, [x19, #P_CTL]
    COPY_REF x8, x0
    add     x8, x23, #120
    ldr     x0, [x19, #(P_REFS + R_FSTATE * 8)]
    COPY_REF x8, x0
    add     x8, x23, #144
    ldr     x0, [x19, #(P_REFS + R_HIDS * 8)]
    COPY_REF x8, x0
    add     x8, x23, #168
    ldr     x0, [x19, #(P_REFS + R_HSCORES * 8)]
    COPY_REF x8, x0
    mov     x0, x28
    mov     w1, #K_FHIGH1
    mov     w2, #32
    mov     w3, #32
    mov     w5, #8
    mov     w6, #0
    bl      Lpush_args

    // mtpForkHigh2: copy mtpForkSel1[0], n=1, push mtp_fork_high2 (8 args)
    ldr     x28, [x19, #(P_GRAPHS + G_FHIGH2 * 8)]
    mov     x0, x28
    mov     x1, x27
    mov     x2, #224
    bl      _nano_copy
    mov     w9, #1
    add     x8, x28, #0x70, lsl #12
    str     w9, [x8]
    ldr     x0, [x19, #(P_REFS + R_FSTATS * 8)]
    COPY_REF x23, x0
    add     x8, x23, #24
    ldr     x0, [x19, #P_PARAMS]
    COPY_REF x8, x0
    add     x8, x23, #48
    ldr     x0, [x19, #(P_REFS + R_SCORES * 8)]
    COPY_REF x8, x0
    add     x8, x23, #72
    ldr     x0, [x19, #P_CTL]
    COPY_REF x8, x0
    add     x8, x23, #96
    ldr     x0, [x19, #(P_REFS + R_FSTATE * 8)]
    COPY_REF x8, x0
    add     x8, x23, #120
    ldr     x0, [x19, #(P_REFS + R_FCFG * 8)]
    COPY_REF x8, x0
    add     x8, x23, #144
    ldr     x0, [x19, #(P_REFS + R_HIDS * 8)]
    COPY_REF x8, x0
    add     x8, x23, #168
    ldr     x0, [x19, #(P_REFS + R_HSCORES * 8)]
    COPY_REF x8, x0
    mov     x0, x28
    mov     w1, #K_FHIGH2
    mov     w2, #32
    mov     w3, #32
    mov     w5, #8
    mov     w6, #0
    bl      Lpush_args

    // =========================================================================
    // Part 5: mtpIndexBuild(mtpKey[0].args[1], mtpKey[1].args[1..3])
    // =========================================================================
    ldr     x26, [x19, #(P_GRAPHS + G_KEY * 8)]
    // Validate non-nil buffers & keys.b.length - keys.off >= CTX*256 (16777216)
    ldr     x9, [x26, #(32 + 1 * 24)]           // proj.b
    cbz     x9, Lerr_idx_buf
    ldr     x9, [x26, #(224 + 32 + 1 * 24)]     // norm.b
    cbz     x9, Lerr_idx_buf
    ldr     x9, [x26, #(224 + 32 + 2 * 24)]     // bias.b
    cbz     x9, Lerr_idx_buf
    add     x27, x26, #(224 + 32 + 3 * 24)      // &keys
    ldr     x0, [x27, #0]                       // keys.b
    cbz     x0, Lerr_idx_buf
    bl      "_objc_msgSend$length"
    ldr     x9, [x27, #8]                       // keys.off
    cmp     x9, x0
    b.hi    Lerr_idx_buf
    sub     x0, x0, x9
    mov     x9, #0x1000000                      // CTX * 256
    cmp     x0, x9
    b.lo    Lerr_idx_buf

    // Copy proj, norm, bias, keys into mtpIndexW/Norm/Bias/Keys
    add     x0, x26, #(32 + 1 * 24)
    ldr     x8, [x19, #(P_REFS + R_IDXW * 8)]
    COPY_REF x8, x0
    add     x0, x26, #(224 + 32 + 1 * 24)
    ldr     x8, [x19, #(P_REFS + R_IDXN * 8)]
    COPY_REF x8, x0
    add     x0, x26, #(224 + 32 + 2 * 24)
    ldr     x8, [x19, #(P_REFS + R_IDXB * 8)]
    COPY_REF x8, x0
    ldr     x8, [x19, #(P_REFS + R_IDXK * 8)]
    COPY_REF x8, x27

    // mtpIndexCfg = buf(3){3072, 128, 128}; mtpIndexY = buf(128*128)
    mov     x0, #3
    ldr     x8, [x19, #(P_REFS + R_IDXC * 8)]
    bl      Lalloc_buf
    mov     x0, #16384
    ldr     x8, [x19, #(P_REFS + R_IDXY * 8)]
    bl      Lalloc_buf
    ldr     x8, [x19, #(P_REFS + R_IDXC * 8)]
    ldr     x0, [x8]
    bl      Lget_contents
    mov     w9, #3072
    mov     w10, #128
    stp     w9, w10, [x0]
    str     w10, [x0, #8]

    // Resolve mtpIndexProj[1..8] and mtpIndexKey
    mov     w28, #1
Lresolve_idx_proj:
    add     w0, w28, #(K_SYNC_P1 - 1)
    bl      Lresolve_pipe
    ldr     x8, [x19, #P_IPROJ]
    str     x0, [x8, x28, lsl #3]
    add     w28, w28, #1
    cmp     w28, #9
    b.lo    Lresolve_idx_proj

    mov     w0, #K_INDEX_KEY
    bl      Lresolve_pipe
    ldr     x8, [x19, #P_IKEY]
    str     x0, [x8]

    mov     w0, #0
    b       Ldone

// =========================================================================
// Internal helpers (preserve x19..x28 except as documented)
// =========================================================================

// Ldict_lookup(w0=name_idx) -> x0 = pipelines[plan->names[idx]]
Ldict_lookup:
    stp     x29, x30, [sp, #-16]!
    add     x8, x19, #P_NAMES
    ldr     x2, [x8, w0, uxtw #3]
    ldr     x0, [x19, #P_PIPES]
    bl      "_objc_msgSend$objectForKeyedSubscript:"
    ldp     x29, x30, [sp], #16
    ret

// Lresolve_pipe(w0=name_idx) -> x0 = plan->resolve(plan->names[idx]) (errors on nil)
Lresolve_pipe:
    stp     x29, x30, [sp, #-16]!
    add     x8, x19, #P_NAMES
    ldr     x0, [x8, w0, uxtw #3]
    ldr     x8, [x19, #P_RESOLVE]
    blr     x8
    cbz     x0, Lerr_dispatch
    ldp     x29, x30, [sp], #16
    ret

// Lalloc_buf(x0=words, x8=Ref *dst) -> calls nano_buffer(device, words, 0, 0, 0)
Lalloc_buf:
    stp     x29, x30, [sp, #-32]!
    str     x8, [sp, #16]
    mov     x1, x0
    mov     x0, x21
    mov     w2, #0
    mov     x3, #0
    mov     x4, #0
    bl      _nano_buffer
    ldr     x8, [sp, #16]
    ldr     x9, [x8]
    cbz     x9, Lerr_alloc
    ldp     x29, x30, [sp], #32
    ret

// Lget_contents(x0=MTLBuffer) -> x0=void* (errors on NULL)
Lget_contents:
    stp     x29, x30, [sp, #-16]!
    bl      "_objc_msgSend$contents"
    cbz     x0, Lerr_alloc
    ldp     x29, x30, [sp], #16
    ret

// Lcall_weight(x0=name, w1=type, x2=k, x3=n, x4=e, x8=Ref *dst)
Lcall_weight:
    stp     x29, x30, [sp, #-16]!
    ldr     x9, [x19, #P_WEIGHT]
    blr     x9
    ldp     x29, x30, [sp], #16
    ret

// Lpush_args(x0=Graph*, w1=name_idx, w2=threads, w3=group, w5=nargs, w6=grid)
// Uses x23 as args ptr; clears step.category = 0.
Lpush_args:
    stp     x29, x30, [sp, #-48]!
    str     x0, [sp, #16]
    stp     w2, w3, [sp, #24]
    stp     w5, w6, [sp, #32]
    mov     w0, w1
    bl      Lresolve_pipe           // returns id in x0; exits via Lerr_dispatch on nil
    mov     x1, x0
    ldr     x0, [sp, #16]
    ldp     w2, w3, [sp, #24]
    ldp     w5, w6, [sp, #32]
    mov     x4, x23
    bl      _nano_push
    cbz     x0, Lerr_dispatch
    str     wzr, [x0, #8]           // step.category = 0
    ldp     x29, x30, [sp], #48
    ret

// Lpush_norm(x0=Graph*, x1=weight_name, x2=Ref *in, x3=Ref *out)
// Pushes mtp_norm(256, 256, [in, W(weight_name, 3072), out])
Lpush_norm:
    stp     x29, x30, [sp, #-48]!
    stp     x0, x1, [sp, #16]
    stp     x2, x3, [sp, #32]
    COPY_REF x23, x2
    ldr     x0, [sp, #24]
    mov     w1, #0
    mov     x2, #3072
    mov     x3, #1
    mov     x4, #1
    add     x8, x23, #24
    bl      Lcall_weight
    ldr     x3, [sp, #40]
    add     x8, x23, #48
    COPY_REF x8, x3
    ldr     x0, [sp, #16]
    mov     w1, #K_MTP_NORM
    mov     w2, #256
    mov     w3, #256
    mov     w5, #3
    mov     w6, #0
    bl      Lpush_args
    ldp     x29, x30, [sp], #48
    ret

// Lpush_mm(x0=Graph*, x1=weight_name, x2=Ref *x, x3=Ref *y, w4=k, w5=n)
// Calls weight(name, 30, k, n, 1) FIRST (exact C evaluation order), then mtpMV.
Lpush_mm:
    stp     x29, x30, [sp, #-64]!
    stp     x0, x2, [sp, #16]
    stp     x3, x4, [sp, #32]
    str     w5, [sp, #48]
    mov     x0, x1
    mov     w1, #30
    mov     w2, w4                  // zero-extended k
    mov     w3, w5                  // zero-extended n
    mov     x4, #1
    add     x8, x23, #24            // args[1] = weight Ref
    bl      Lcall_weight
    // Now allocate cfg = buf(3) into args[0]
    mov     x0, #3
    mov     x8, x23
    bl      Lalloc_buf
    ldr     x0, [x23]
    bl      Lget_contents
    ldr     w4, [sp, #40]
    ldr     w5, [sp, #48]
    stp     w4, w5, [x0]
    str     w5, [x0, #8]
    // Fill args[2]=x, args[3]=y
    ldr     x2, [sp, #24]
    add     x8, x23, #48
    COPY_REF x8, x2
    ldr     x3, [sp, #32]
    add     x8, x23, #72
    COPY_REF x8, x3
    ldr     x0, [sp, #16]
    mov     w1, #K_BF_MV
    ldr     w5, [sp, #48]
    lsl     w2, w5, #5              // n * 32
    mov     w3, #128
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args
    ldp     x29, x30, [sp], #64
    ret

// Lpush_mv_ref(x0=Graph*, x1=Ref *w, x2=Ref *x, x3=Ref *y, w4=k, w5=n)
// Like Lpush_mm when weight Ref is already loaded (used for mtpHead).
Lpush_mv_ref:
    stp     x29, x30, [sp, #-64]!
    stp     x0, x1, [sp, #16]
    stp     x2, x3, [sp, #32]
    stp     w4, w5, [sp, #48]
    mov     x0, #3
    mov     x8, x23
    bl      Lalloc_buf
    ldr     x0, [x23]
    bl      Lget_contents
    ldp     w4, w5, [sp, #48]
    stp     w4, w5, [x0]
    str     w5, [x0, #8]
    ldr     x1, [sp, #24]
    add     x8, x23, #24
    COPY_REF x8, x1
    ldr     x2, [sp, #32]
    add     x8, x23, #48
    COPY_REF x8, x2
    ldr     x3, [sp, #40]
    add     x8, x23, #72
    COPY_REF x8, x3
    ldr     x0, [sp, #16]
    mov     w1, #K_BF_MV
    ldr     w5, [sp, #52]
    lsl     w2, w5, #5
    mov     w3, #128
    mov     w5, #4
    mov     w6, #0
    bl      Lpush_args
    ldp     x29, x30, [sp], #64
    ret

// =========================================================================
// Error exits (always restore file & layer = -1 if switched!)
// =========================================================================
Lerr_precond:
    mov     w0, #1
    b       Lerr_restore
Lerr_readout:
    mov     w0, #2
    b       Lerr_restore
Lerr_alloc:
    mov     w0, #3
    b       Lerr_restore
Lerr_dispatch:
    mov     w0, #4
    b       Lerr_restore
Lerr_screen:
    mov     w0, #5
    b       Lerr_restore
Lerr_body_miss:
    mov     w0, #6
    b       Lerr_restore
Lerr_sync_graph:
    mov     w0, #7
    b       Lerr_restore
Lerr_sync_inproj:
    mov     w0, #8
    b       Lerr_restore
Lerr_sync_kvproj:
    mov     w0, #9
    b       Lerr_restore
Lerr_sync_plim:
    mov     w0, #10
    b       Lerr_restore
Lerr_sync_nlim:
    mov     w0, #11
    b       Lerr_restore
Lerr_idx_buf:
    mov     w0, #12
Lerr_restore:
    // Realign sp directly from x29 so early exits from nested helpers unwind cleanly
    mov     sp, x29
    cbz     w24, Ldone
    mov     w27, w0
    ldr     x0, [x19, #P_FILE]
    ldr     x1, [x19, #P_SAVED]
    ldr     x2, [x19, #P_GGUFSZ]
    bl      _nano_copy
    ldr     x8, [x19, #P_LAYER]
    mov     w9, #-1
    str     w9, [x8]
    mov     w0, w27
Ldone:
    ldp     x27, x28, [sp, #80]
    ldp     x25, x26, [sp, #64]
    ldp     x23, x24, [sp, #48]
    ldp     x21, x22, [sp, #32]
    ldp     x19, x20, [sp, #16]
    ldp     x29, x30, [sp, #0]
    add     sp, sp, #1024
    ret
FUNC_END(nano_mtp_build)

// =========================================================================
// Read-only constant tables & weight names
// =========================================================================
    .section __TEXT,__const
    .p2align 2
Lbody_scratch_words:
    .long 3072, 3072, 3072, 3072, 3072, 3072
    .long 6144, 4096, 256, 256, 16777216, 4096
    .long 512, 20, 768, 40960, 7680, 4096
Lidx_scratch_words:
    .long 4194304, 16384, 3072, 512, 4, 65536
Lsync_step_kidx:
    .byte K_MTP_INPUT, K_BF_MV, K_MTP_NORM, K_BF_MV, K_BF_MV, K_BF_MV, K_CACHE_KV

    .section __TEXT,__cstring,cstring_literals
Lstr_token_embd: .asciz "token_embd"
Lstr_output:     .asciz "output"
Lstr_nextn_enorm:.asciz "nextn.enorm"
Lstr_nextn_hnorm:.asciz "nextn.hnorm"
Lstr_eh_proj:    .asciz "nextn.eh_proj"
Lstr_attn_norm:  .asciz "attn_norm"
Lstr_attn_q:     .asciz "attn_q"
Lstr_attn_k:     .asciz "attn_k"
Lstr_attn_v:     .asciz "attn_v"
Lstr_attn_out:   .asciz "attn_output"
Lstr_ffn_norm:   .asciz "ffn_norm"
Lstr_ffn_pre:    .asciz "ffn_pre_exp_norm"
Lstr_gate_inp:   .asciz "ffn_gate_inp"
Lstr_exp_bias:   .asciz "exp_probs_b.bias"
Lstr_lat_down:   .asciz "ffn_latent_down"
Lstr_up_exps:    .asciz "ffn_up_exps"
Lstr_down_exps:  .asciz "ffn_down_exps"
Lstr_routed_norm:.asciz "ffn_routed_norm"
Lstr_lat_up:     .asciz "ffn_latent_up"
Lstr_up_shexp:   .asciz "ffn_up_shexp"
Lstr_down_shexp: .asciz "ffn_down_shexp"
Lstr_shared_norm:.asciz "nextn.shared_head_norm"
Lstr_idx_k:      .asciz "indexer.attn_k"
Lstr_idx_kn:     .asciz "indexer.k_norm"
Lstr_idx_knb:    .asciz "indexer.k_norm.bias"
Lstr_idx_qn:     .asciz "indexer.q_norm"
Lstr_idx_qnb:    .asciz "indexer.q_norm.bias"
Lstr_idx_qb:     .asciz "indexer.attn_q_b"
Lstr_idx_proj:   .asciz "indexer.proj"
