// mtpEncodeRows() for batched fork requests (957 with nano_fork_select and
// nano_fork_high) in src/aarch64/nano_mtp_rows.S. Include after nano_mtp.inc.
//
//   static void nativeMtpRows(id<MTLComputeCommandEncoder> enc,unsigned pos,int propose);
//
// Drop-in for mtpEncodeRows on a serial encoder: same preconditions, kernels,
// bindings, order and CPU-written words. The caller of propose=1 has already
// set the proposal words and called mtpForkHighUpdate, as mtpPropose does.
// Audit, unbatched and non-fork requests, and NANO_DISPATCH_REFERENCE builds
// still use mtpEncodeRows. Unlike it, the native encoder does not leave offsets
// of the last row in mtpBody, mtpQuery and the choice graphs.
typedef struct {
    const Step *body,*query,*shortHead,*highDot,*root,*next;
    const int *ids;
    unsigned *args;
    Ref input,params,a,base,x,indexCfg,indexW,indexY,indexNorm,indexBias,indexKeys,meta[2];
    id<MTLComputePipelineState> syncInput,syncNorm,indexKey;
    const id<MTLComputePipelineState> *proj,*kv,*indexProj;
    unsigned *words[2];
    unsigned synced,capacity,paramCapacity,keys,plain,highGroups;
    const Step *shapes[3]; // NANO_YIELD, or NULL
    Buffer yield;
    unsigned *yieldWords;
    Ref third;             // index parameters of the third pass
    unsigned *thirdWords;
    unsigned after;        // body steps after the one with the query, 16
    unsigned tops;         // query steps after index_score, 1
} NanoMtpRows;
_Static_assert(offsetof(NanoMtpRows,ids)==48 && offsetof(NanoMtpRows,input)==64 && offsetof(NanoMtpRows,x)==160 &&
               offsetof(NanoMtpRows,indexKeys)==304 && offsetof(NanoMtpRows,meta)==328 && offsetof(NanoMtpRows,syncInput)==376 &&
               offsetof(NanoMtpRows,proj)==400 && offsetof(NanoMtpRows,words)==424 && offsetof(NanoMtpRows,synced)==440 &&
               offsetof(NanoMtpRows,keys)==452 && offsetof(NanoMtpRows,highGroups)==460 &&
               offsetof(NanoMtpRows,shapes)==464 && offsetof(NanoMtpRows,yield)==488 && offsetof(NanoMtpRows,yieldWords)==496 &&
               offsetof(NanoMtpRows,third)==504 && offsetof(NanoMtpRows,thirdWords)==528 && offsetof(NanoMtpRows,after)==536 && offsetof(NanoMtpRows,tops)==540 && MTP_SYNC_ROWS==128,"ASM MTP rows ABI");
extern int nano_mtp_rows(id,const NanoMtpRows *,unsigned,int);
#ifndef NANO_DISPATCH_REFERENCE
static NanoMtpRows mtpRows;
static void mtpRowsCheck(const Graph *g,unsigned n){
    require(g->n==n,"MTP rows graph");
    for(unsigned j=0;j<n;j++){
        const Step *s=g->steps+j;
        require(s->pipeline && s->grid==ONE && s->n && s->n<=8 && s->group && s->threads && s->threads%s->group==0 &&
                !s->skipShort && !s->parallel,"MTP rows step");
    }
}
// Everything here except ids and the per-call words is fixed once the MTP graphs are built.
static void mtpRowsInit(void){
    mtpRowsCheck(&mtpBody,24);mtpRowsCheck(&mtpQuery,5);mtpRowsCheck(&mtpShort,1);
    mtpRowsCheck(&mtpFork,2);mtpRowsCheck(&mtpChoose,2);mtpRowsCheck(&mtpForkSel1,2);mtpRowsCheck(&mtpForkSel2,2);
    mtpRowsCheck(&mtpForkHigh1,2);mtpRowsCheck(&mtpForkHigh2,2);mtpRowsCheck(&mtpHighDot,1);
    require(mtpBody.steps[6].pipeline==pipelines[@"cache_kv"] && mtpBody.steps[7].pipeline==pipelines[@"mqa"] &&
            mtpQuery.steps[3].pipeline==scorePipeline && mtpQuery.steps[3].group==128 && mtpHighDot.steps[0].group==128 &&
            !mtpInput.off && !mtpParams.off && mtpIndexKey,"MTP rows layout");
    mtpRows=(NanoMtpRows){.body=mtpBody.steps,.query=mtpQuery.steps,.shortHead=mtpShort.steps,.highDot=mtpHighDot.steps,
        .args=mtpArgs,.input=mtpInput,.params=mtpParams,.a=mtpSyncA,.base=mtpSyncBase,.x=mtpSyncX,
        .indexCfg=mtpIndexCfg,.indexW=mtpIndexW,.indexY=mtpIndexY,.indexNorm=mtpIndexNorm,.indexBias=mtpIndexBias,.indexKeys=mtpIndexKeys,
        .meta={mtpIndexParams[0],mtpIndexParams[1]},.syncInput=mtpSyncInput,.syncNorm=mtpSyncNorm,.indexKey=mtpIndexKey,
        .proj=mtpSyncProj,.kv=mtpSyncKV,.indexProj=mtpIndexProj,.words={mtpIndexWords[0],mtpIndexWords[1]},
        .after=mtpBody.n-8,.tops=1,.capacity=mtpCapacity,.paramCapacity=(unsigned)mtpParamCapacity};
    mtpRows.yield=yieldRef.b;mtpRows.yieldWords=yieldWords;
    mtpRows.third=mtpIndexParams[2];mtpRows.thirdWords=mtpIndexWords[2];
}
static void yieldBind(void){
    for(unsigned j=0;j<3;j++) mtpRows.shapes[j]=yieldActive?yieldGraph[j].steps:NULL;
}
#endif
static void nativeMtpRows(id<MTLComputeCommandEncoder> enc,unsigned pos,int propose){
#ifndef NANO_DISPATCH_REFERENCE
    if(mtpMode==5 && mtpBatch && !mtpAudit.b){
        if(!mtpRows.body) mtpRowsInit();
        int high=mtpHighCap && mtpHighCount,select=mtpForkSelectMode || mtpForkTrace;
        mtpRows.root=(high?&mtpForkHigh1:select?&mtpForkSel1:&mtpFork)->steps;
        mtpRows.next=(high?&mtpForkHigh2:select?&mtpForkSel2:&mtpChoose)->steps;
        mtpRows.plain=!high && !select;
        mtpRows.highGroups=high?(mtpHighCount+3)/4:0;
        mtpRows.keys=mtpLong;
        mtpRows.ids=ids; // one of two histories, swapped between requests
        mtpRows.synced=mtpSynced;
        yieldBind();
        int synced=nano_mtp_rows(enc,&mtpRows,pos,propose);
        require(synced>=0,synced==-1?"MTP history overwritten":synced==-2?"MTP attention needs index keys":"invalid MTP sync range");
        mtpSynced=synced;
        return;
    }
#endif
    mtpEncodeRows(enc,pos,propose);
}
