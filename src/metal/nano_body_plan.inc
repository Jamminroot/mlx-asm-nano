// ARM64 initShortDraft and initBodyDraft: access to nano.m's static state for
// nano_body_plan.S. Included after shortDraft,
// mlpDraft, bodyDraft and bodyPack. NANO_BODY8 and NANO_DF_FUSE keep their
// meaning; initFusedDraft stays in C. The names are macros for the test.
#ifndef NANO_SHORT_NAME
#define NANO_SHORT_NAME initShortDraft
#define NANO_BODY_NAME initBodyDraft
#endif
typedef struct {
    const Graph *draft,*head;
    Graph *shortened,*mlp,*body,*pack;
    const Ref *proposals;
    id<MTLDevice> *device;
    NSMutableDictionary **pipelines;
    __typeof__(&pipelineFor) resolve;
    NSString *names[3],*known[2]; // created on demand; only looked up
    NSString *grouped;
} NanoBodyPlanner;
_Static_assert(offsetof(NanoBodyPlanner,names)==80 && offsetof(NanoBodyPlanner,known)==104 && offsetof(NanoBodyPlanner,grouped)==120 &&
               offsetof(Graph,n)==0x70000 && sizeof(Step)==224 && sizeof(Ref)==24 && offsetof(Step,args)==32 &&
               offsetof(Step,grid)==24 && ROWS==1 && DRAFT_TILES==4 && FOUR==5 && DRAFT_VOCAB==65536,"body planner ABI");
extern int nano_short_draft(const NanoBodyPlanner *);
extern int nano_body_draft(const NanoBodyPlanner *,unsigned flags);
static const NanoBodyPlanner bodyPlanner={
    &draftGraph,&headPack,&shortDraft,&mlpDraft,&bodyDraft,&bodyPack,&proposals,&gpu,&pipelines,pipelineFor,
    {@"df_short_head",@"ctx_pack",@"df_mm8"},{@"df_attn",@"df_mm"},@"df_gqa3"
};
static void checkBodyPlan(int error){
    static const char *const errors[]={"","unexpected draft projection","draft QKV layout","draft matrix layout",
        "invalid dispatch","buffer allocation or recurrent state limit"};
    require(!error,errors[error]);
}
static void NANO_SHORT_NAME(void){ checkBodyPlan(nano_short_draft(&bodyPlanner)); }
static void NANO_BODY_NAME(void){
    unsigned body=getenv("NANO_BODY8")!=NULL;
    checkBodyPlan(nano_body_draft(&bodyPlanner,body | (getenv("NANO_DF_FUSE")?2:0) |
                                  (body && getenv("NANO_GQA")?4:0)));
}
