// ARM64 tree builder ABI. Optional LIVE and PREFETCH are benchmark controls.

typedef struct {
    id<MTLDevice> device;
    Graph *graphs[6];     // expandTree, drawTree, drawSingle, drawCopy, commitTree, advanceTree
    id kernels[9];        // tree_ranges, tree_merge, tree_expand,
                          // tree_peaks, tree_sample, tree_accept,
                          // tree_cache, tree_state, tree_advance
    Ref inputs[8];        // proposals, selector, predBook, succBook, params, treeCtl, logits, taps
    const Buffer *states;
    unsigned nstates;
} NanoTreePlan;

_Static_assert(offsetof(NanoTreePlan, graphs) == 8 &&
               offsetof(NanoTreePlan, kernels) == 56 &&
               offsetof(NanoTreePlan, inputs) == 128 &&
               offsetof(NanoTreePlan, states) == 320 &&
               offsetof(NanoTreePlan, nstates) == 328 &&
               sizeof(NanoTreePlan) == 336 &&
               sizeof(Step) == 224 &&
               offsetof(Graph, n) == 2048 * 224 &&
               sizeof(Ref) == 24,
               "ASM nano_build_tree ABI mismatch");

extern int nano_build_tree(const NanoTreePlan *);

static void buildTreeNative(void) {
    NanoTreePlan p = {
        gpu,
        {&expandTree, &drawTree, &drawSingle, &drawCopy, &commitTree, &advanceTree},
        {
            pipelineFor(@"tree_ranges"),
            pipelineFor(@"tree_merge"),
            pipelineFor(@"tree_expand"),
            pipelineFor(@"tree_peaks"),
            pipelineFor(@"tree_sample"),
            pipelineFor(@"tree_accept"),
            pipelineFor(@"tree_cache"),
            pipelineFor(@"tree_state"),
            pipelineFor(@"tree_advance"),
        },
        {proposals, selector, predBook, succBook, params, treeCtl, logits, taps},
        states,
        nstates,
    };
    int rc = nano_build_tree(&p);
    require(rc != -1, "allocation failed");
    require(rc == 0, "invalid dispatch");
    if (getenv("NANO_LIVE")) compactDraw(&drawTree, buf(4 * 2048), 1);
    if (getenv("NANO_PREFETCH")) {
        unsigned threads = 4 * 1024 * 1024 / 16;
        push(&commitTree, @"tree_prefetch", threads, 128,
             (Ref[]){contextGraph.steps[0].args[1], buf(threads / 32)}, 2);
    }
}
