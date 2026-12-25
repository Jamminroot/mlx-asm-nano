// ARM64 target screening graph builder ABI.

typedef struct {
    id<MTLDevice> device;
    Graph *graphs[4];   // headPack, screen, screen4, maskScreen
    Ref *exports[3];    // &margin, &ballots, &oracle
    id kernels[12];     // head_pack, head_screen, head_screen4, cut, merge, head_exact,
                        // h6_pack, h6_one, h6_four, head_mask, bf_mv, bf_verify
    Ref inputs[4];      // output, cfg, hidden, logits
    unsigned flags;     // bit0=head6, bit1=exactCut, bit2=masked, bit3=checkHead
} NanoScreen;

_Static_assert(offsetof(NanoScreen, graphs) == 8 &&
               offsetof(NanoScreen, exports) == 40 &&
               offsetof(NanoScreen, kernels) == 64 &&
               offsetof(NanoScreen, inputs) == 160 &&
               offsetof(NanoScreen, flags) == 256 &&
               sizeof(NanoScreen) == 264 &&
               sizeof(Step) == 224 &&
               offsetof(Graph, n) == 2048 * 224 &&
               sizeof(Ref) == 24 &&
               ROWS == 1 && VERIFY == 4,
               "ASM nano_build_screen ABI mismatch");

extern int nano_build_screen(const NanoScreen *);

static void buildScreenNative(Ref output, Ref cfg) {
    if (!getenv("NANO_SCREEN")) return;
    unsigned head6 = getenv("NANO_HEAD6") != NULL;
    unsigned exactCut = head6 && getenv("NANO_EXACT_CUT") != NULL;
    unsigned masked = getenv("NANO_MASKED") != NULL;
    unsigned checkHead = getenv("NANO_CHECK_HEAD") != NULL;
    NanoScreen s = {
        gpu,
        {&headPack, &screen, &screen4, &maskScreen},
        {&margin, &ballots, &oracle},
        {
            pipelineFor(@"head_pack"),
            pipelineFor(@"head_screen"),
            pipelineFor(@"head_screen4"),
            pipelineFor(exactCut ? @"h6_cut" : @"head_cut"),
            pipelineFor(exactCut ? @"h6_merge" : @"head_merge"),
            pipelineFor(@"head_exact"),
            head6 ? pipelineFor(@"h6_pack") : nil,
            head6 ? pipelineFor(@"h6_one") : nil,
            head6 ? pipelineFor(@"h6_four") : nil,
            masked ? pipelineFor(@"head_mask") : nil,
            checkHead ? pipelineFor(@"bf_mv") : nil,
            checkHead ? pipelineFor(@"bf_verify") : nil,
        },
        {output, cfg, hidden, logits},
        head6 | (exactCut << 1) | (masked << 2) | (checkHead << 3),
    };
    int rc = nano_build_screen(&s);
    require(rc != -1, "allocation failed");
    require(rc == 0, "invalid dispatch");
}
