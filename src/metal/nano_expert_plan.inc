// ARM64 buildExperts: access to nano.m's static state for nano_expert_plan.S.
// sparseDown is part of the ASM. The
// comparison, trace and ANE builds need the C version. NANO_EXPERT_NAME is a
// macro for the test.
#ifndef NANO_EXPERT_NAME
#define NANO_EXPERT_NAME buildExperts
#endif
typedef struct {
    Graph *graphs[7]; // block, short, verify, copy, single, exact experts, weight packing
    const Ref *map,*order;
    unsigned *start,*steps; // exact steps of each prompt step
    __typeof__(&routeProjection) route;
    __typeof__(&mv) matrix;
    __typeof__(&weight) weight;
    __typeof__(&buf) allocate;
    __typeof__(&fanout) fanout;
    __typeof__(&pipelineFor) resolve;
    NSString *ops[4],*kernels[7];
} NanoExpertPlan;
_Static_assert(offsetof(NanoExpertPlan,map)==56 && offsetof(NanoExpertPlan,route)==88 &&
               offsetof(NanoExpertPlan,ops)==136 && offsetof(NanoExpertPlan,kernels)==168 &&
               offsetof(ExpertRefs,promptMasks)==192 && offsetof(ExpertRefs,sparse)==240 &&
               offsetof(Graph,n)==0x70000 && sizeof(Step)==224 && sizeof(Ref)==24 && offsetof(Step,args)==32 &&
               offsetof(Step,category)==8 && VERIFY==4 && EXPERT_TILES==3 && EXPERT_ROWS==7 && ALL_GRAPHS==0,"expert plan ABI");
extern int nano_expert_plan(const NanoExpertPlan *,const ExpertRefs *,const Ref *r,const Ref *extra,unsigned flags);
static const NanoExpertPlan expertPlan={
    {&block,&shortBlock,&verify,&copyBlock,&single,&denseExperts,&sparsePack},&map,&order,denseStart,denseSteps,
    routeProjection,mv,weight,buf,fanout,pipelineFor,
    {@"select10",@"expert_up",@"expert_down",@"reduce10"},
    {@"expert_exact_up2",@"sp_tile_pack",@"sp_tiled_down",@"sp_masks",@"sp_dual_span",@"sp_scalar",@"sp_join"}
};
static void NANO_EXPERT_NAME(const ExpertRefs *e,Ref r,Ref extra){
    unsigned flags=!!expertLimit | (!!pairedPrompt<<1) | (!!getenv("NANO_SP_DUAL")<<2) | (!!dualSpan<<3) |
        (!!draftPath<<4) | ((profile || profileDecode)<<5);
    require(!nano_expert_plan(&expertPlan,e,&r,&extra,flags),"invalid dispatch");
}
