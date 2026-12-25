// ARM64 planDecode: access to nano.m's static state for nano_decode_plan.S.
// The startup flags stay in `schedule`, read on every call.
// NANO_PLAN_NAME lets the differential test keep both versions.
#ifndef NANO_PLAN_NAME
#define NANO_PLAN_NAME planDecode
#endif
typedef struct {
    Graph *target;
    const LayerSpan *spans;
    const Ref *gates;
    Ref *config; // shapes of the fused gates, allocated on first use
    NSMutableDictionary **pipelines;
    __typeof__(&buf) allocate;
    __typeof__(&pipelineFor) resolve;
    NSString *names[4],*known[13]; // created on demand; only looked up
} NanoDecodePlanner;
_Static_assert(offsetof(NanoDecodePlanner,names)==56 && offsetof(NanoDecodePlanner,known)==88 &&
               offsetof(Graph,n)==0x70000 && sizeof(Graph)==0x70008 && offsetof(Step,category)==8 &&
               offsetof(Step,skipShort)==28 && sizeof(LayerSpan)==24 && sizeof(spans[0])==960 &&
               offsetof(LayerSpan,rec)==16 && FUSE_GATES==2 && WAVES==4 && PAIR_UP==8 && INDEX_WAVES==16,"planner ABI");
extern int nano_decode_plan(const NanoDecodePlanner *,const Graph *,unsigned verifier,unsigned schedule);
static Ref fusedGateConfig;
static const NanoDecodePlanner decodePlanner={
    scheduled,spans[0],gatePlanes,&fusedGateConfig,&pipelines,buf,pipelineFor,
    {@"packed_gates4",@"ssm_verify",@"pair_routes",@"paired_up"},
    {@"cache_kv",@"index_key",@"index_query",@"index_weights",@"bf_verify",@"group_routes",@"grouped_up",
     @"read_hc",@"router",@"router16",@"router16_pair",@"router16_quad",@"select10"}
};
static void NANO_PLAN_NAME(Graph *src,unsigned verifier){
    static const char *const errors[]={"","QKV schedule","index schedule","gate schedule",
        "MoE input schedule","decode branch sizes","router schedule"};
    int error=nano_decode_plan(&decodePlanner,src,verifier,schedule);
    require(!error,errors[error]);
}
