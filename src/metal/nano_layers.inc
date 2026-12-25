// Stable ABI for the 40-layer compiler. All temporary Refs are local to
// build(); the compiled graph contains copies, never pointers to these slots.
typedef struct {
    Ref *refs;
    const NanoBuilder *builder;
    int *layer;
    LayerSpan *spans;
    const ExpertRefs *experts;
    __typeof__(&lookup) lookup;
    __typeof__(&weight) weight;
    __typeof__(&mv) matrix;
    __typeof__(&recurrentGates) gates;
    __typeof__(&dfConfig) config;
    __typeof__(&buildExperts) routed;
    __typeof__(&state) state;
    __typeof__(&buf) buf;
    Graph *commit;
    NSString *part;
    unsigned flags,tree;
    NSString *ops[16];
    __typeof__(&scratch) scratch;
    __typeof__(&buildDraft) draft;
    __typeof__(&buildTree) treeGraph;
    __typeof__(&buildScreen) screen;
    Ref *exports[6];
    unsigned *body;
    unsigned limit,sparse;
    NSString *tap,*cache;
    unsigned normalized;
    const Ref *tapBuffer;
} NanoLayers;
_Static_assert(offsetof(NanoLayers,lookup)==40 && offsetof(NanoLayers,flags)==120 &&
               offsetof(NanoLayers,ops)==128 && sizeof(LayerSpan)==24 &&
               offsetof(NanoLayers,exports)==288 && offsetof(NanoLayers,sparse)==348 &&
               offsetof(NanoLayers,tapBuffer)==376 && offsetof(ExpertRefs,sparse)==240,"layer builder ABI");
extern int nano_layers(const NanoLayers *);
static void buildNativeLayers(void){
    struct { Ref refs[33]; ExpertRefs experts; } storage;
    const NanoLayers c={storage.refs,&builder,&layer,spans[0],&storage.experts,lookup,weight,mv,recurrentGates,
        dfConfig,buildExperts,state,buf,&commitTree,@"mqa_part",matrixPlan.flags,treeEnabled,
        {@"read_hc",@"conv",@"gdp",@"gate_norm",@"cache_kv",@"index_key",@"index_query",
         @"index_weights",@"index_score",@"index_top",@"mqa",@"write_hc",@"activate",@"mqa_join",@"embed",@"bf_mv"},
        scratch,buildDraft,buildTree,buildScreen,{&params,&logits,&order,&map,&treeCtl,&hidden},
        &blockBody,expertLimit,!!getenv("NANO_SPARSE"),
        getenv("NANO_TAP_NORM")?@"df_tap_norm":@"df_tap",@"tree_cache",!!getenv("NANO_TAP_NORM"),&taps};
    require(nano_layers(&c),"invalid target layer graph");
}
