// ARM64 unified MTP graph & initialization builder (replaces mtpBuild,
// mtpSyncBuild, mtpForkSelectBuild, mtpForkHighBuild, mtpIndexBuild).
// Include after bench/nano_mtp.inc; call nativeMtpBuild() in place of the 5 inits.
#ifndef NANO_MTP_BUILD_INC
#define NANO_MTP_BUILD_INC

typedef struct {
    id<MTLDevice> device;                       // +0
    const Graph *single;                        // +8
    const Graph *screen;                        // +16
    NSMutableDictionary *pipelines;             // +24
    const Ref *hidden;                          // +32
    const Ref *params;                          // +40
    const Ref *treeCtl;                         // +48
    __typeof__(&weight) weight;                 // +56
    __typeof__(&pipelineFor) resolve;           // +64
    gguf_file_t *filePtr;                       // +72
    const gguf_file_t *preview;                 // +80
    gguf_file_t *saved;                         // +88
    size_t ggufSize;                            // +96
    int *layerPtr;                              // +104
    Graph *graphs[14];                          // +112..+216
    Step *gatherStep;                           // +224
    Step *linearStep;                           // +232
    Ref *refs[20];                              // +240..+392
    unsigned *mtpCapacity;                      // +400
    float **mtpRing;                            // +408
    float **mtpHidden;                          // +416
    unsigned **mtpArgs;                         // +424
    unsigned **mtpIndexWords;                   // +432
    size_t *mtpSyncCapacity;                    // +440
    size_t *mtpParamCapacity;                   // +448
    unsigned **mtpForkStateWords;               // +456
    unsigned **mtpForkCfgWords;                 // +464
    unsigned *mtpForkTrace;                     // +472
    unsigned **mtpHighIdsWords;                 // +480
    unsigned *mtpHighCount;                     // +488
    unsigned *mtpHighLastPos;                   // +496
    uint32_t *mtpHighLastTok;                   // +504
    id<MTLComputePipelineState> *mtpSyncInput;  // +512
    id<MTLComputePipelineState> *mtpSyncNorm;   // +520
    id<MTLComputePipelineState> *mtpSyncProj;   // +528
    id<MTLComputePipelineState> *mtpSyncKV;     // +536
    id<MTLComputePipelineState> *mtpIndexProj;  // +544
    id<MTLComputePipelineState> *mtpIndexKey;   // +552
    NSString *names[49];                        // +560..+944
} NanoMtpBuild;

_Static_assert(offsetof(NanoMtpBuild, weight) == 56 &&
               offsetof(NanoMtpBuild, filePtr) == 72 &&
               offsetof(NanoMtpBuild, layerPtr) == 104 &&
               offsetof(NanoMtpBuild, graphs) == 112 &&
               offsetof(NanoMtpBuild, gatherStep) == 224 &&
               offsetof(NanoMtpBuild, refs) == 240 &&
               offsetof(NanoMtpBuild, mtpCapacity) == 400 &&
               offsetof(NanoMtpBuild, mtpSyncInput) == 512 &&
               offsetof(NanoMtpBuild, names) == 560 &&
               sizeof(NanoMtpBuild) == 952 &&
               sizeof(Step) == 224 &&
               sizeof(Ref) == 24 &&
               offsetof(Step, args) == 32 &&
               offsetof(Step, grid) == 24 &&
               offsetof(Step, n) == 20 &&
               offsetof(Graph, n) == 2048 * 224 &&
               BATCH == 512 && CTX == 65536 &&
               ONE == 0 && ROWS == 1 &&
               MTP_SYNC_ROWS == 128,
               "ASM nano_mtp_build ABI mismatch");

extern int nano_mtp_build(const NanoMtpBuild *plan, unsigned flags);

static void nativeMtpBuild(void) {
    static gguf_file_t preview;
    static int previewOpen;
    unsigned precond = (treeEnabled && !treeQueue && !getenv("NANO_GPU_DRAW") && !getenv("NANO_ADAPT")) ? 1u : 0u;
    require(precond, "MTP probe needs continuous single-cycle tree");
    if (!previewOpen) {
        const char *path = getenv("NANO_MTP_PATH");
        require(path && !gguf_open(&preview, path), "missing Preview GGUF");
        previewOpen = 1;
    }
    gguf_file_t saved;
    NanoMtpBuild plan = {
        .device = gpu,
        .single = &single,
        .screen = &screen,
        .pipelines = pipelines,
        .hidden = &hidden,
        .params = &params,
        .treeCtl = &treeCtl,
        .weight = weight,
        .resolve = pipelineFor,
        .filePtr = &file,
        .preview = &preview,
        .saved = &saved,
        .ggufSize = sizeof(gguf_file_t),
        .layerPtr = &layer,
        .graphs = {
            &mtpRead, &mtpBody, &mtpHead, &mtpShort, &mtpHigh,
            &mtpChoose, &mtpFork, &mtpKey, &mtpQuery,
            &mtpForkSel1, &mtpForkSel2, &mtpHighDot, &mtpForkHigh1, &mtpForkHigh2,
        },
        .gatherStep = &mtpGatherStep,
        .linearStep = &mtpLinearStep,
        .refs = {
            &mtpInput, &mtpParams, &mtpScores,
            &mtpIndexParams[0], &mtpIndexParams[1], &mtpIndexParams[2],
            &mtpSyncA, &mtpSyncBase, &mtpSyncX,
            &mtpForkStats, &mtpForkState, &mtpForkCfg,
            &mtpHighIds, &mtpHighScores,
            &mtpIndexW, &mtpIndexNorm, &mtpIndexBias, &mtpIndexKeys, &mtpIndexCfg, &mtpIndexY,
        },
        .mtpCapacity = &mtpCapacity,
        .mtpRing = &mtpRing,
        .mtpHidden = &mtpHidden,
        .mtpArgs = &mtpArgs,
        .mtpIndexWords = mtpIndexWords,
        .mtpSyncCapacity = &mtpSyncCapacity,
        .mtpParamCapacity = &mtpParamCapacity,
        .mtpForkStateWords = &mtpForkStateWords,
        .mtpForkCfgWords = &mtpForkCfgWords,
        .mtpForkTrace = &mtpForkTrace,
        .mtpHighIdsWords = &mtpHighIdsWords,
        .mtpHighCount = &mtpHighCount,
        .mtpHighLastPos = &mtpHighLastPos,
        .mtpHighLastTok = &mtpHighLastTok,
        .mtpSyncInput = &mtpSyncInput,
        .mtpSyncNorm = &mtpSyncNorm,
        .mtpSyncProj = mtpSyncProj,
        .mtpSyncKV = mtpSyncKV,
        .mtpIndexProj = mtpIndexProj,
        .mtpIndexKey = &mtpIndexKey,
        .names = {
            @"read_hc", @"head_screen", @"h6_one",
            @"mtp_gather", @"mtp_linear_hc", @"mtp_input", @"bf_mv", @"mtp_norm",
            @"cache_kv", @"mqa", @"mtp_add", @"router", @"select10",
            @"expert_up", @"expert_down", @"reduce10", @"activate",
            @"tree_peaks", @"mtp_pick", @"mtp_fork", @"index_key",
            @"index_query", @"index_weights", @"index_score", @"index_top",
            @"mtp_sync_input", @"mtp_sync_norm",
            @"mtp_sync_proj1", @"mtp_sync_proj2", @"mtp_sync_proj3", @"mtp_sync_proj4",
            @"mtp_sync_proj5", @"mtp_sync_proj6", @"mtp_sync_proj7", @"mtp_sync_proj8",
            @"mtp_sync_kv1", @"mtp_sync_kv2", @"mtp_sync_kv3", @"mtp_sync_kv4",
            @"mtp_sync_kv5", @"mtp_sync_kv6", @"mtp_sync_kv7", @"mtp_sync_kv8",
            @"mtp_tile_stats", @"mtp_fork_sel1", @"mtp_fork_sel2",
            @"mtp_high_scores", @"mtp_fork_high1", @"mtp_fork_high2",
        },
    };
    unsigned flags = precond
                   | ((getenv("NANO_MTP_AB") != NULL) ? 2u : 0u)
                   | ((getenv("NANO_FORK_TRACE") != NULL) ? 4u : 0u);
    int rc = nano_mtp_build(&plan, flags);
    static const char *const errs[] = {
        "",
        "MTP probe needs continuous single-cycle tree",
        "unexpected MTP readout",
        "buffer allocation failed",
        "invalid dispatch",
        "need INT8/INT6 screen",
        "MTP body missing",
        "unexpected MTP sync graph",
        "unexpected MTP input projection",
        "unexpected MTP K/V projection",
        "MTP sync pipeline limits",
        "MTP sync norm limits",
        "invalid MTP index buffers",
    };
    require(rc == 0, (rc > 0 && rc <= 12) ? errs[rc] : "MTP build failed");
}

#endif
