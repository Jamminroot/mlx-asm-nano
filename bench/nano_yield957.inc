// NANO_YIELD=1 wide, 2 deep, 3 both (0 or unset: the CDF3 fork as before).
// See nano_yield957.metal. Include after nano_mtp.inc and the row encoder.
// NANO_YIELD_AB=1: NAS1 requests alternate ABBA BAAB after one warm request,
// A = off. NANO_YIELD_LOG=1: one line of counters per request on stderr.
// NANO_YIELD_TUNE=cost,second,third replaces the three constants.
enum { YIELD_WORDS=512, YIELD_ARGS=160 };
static Graph yieldGraph[3];
static Ref yieldRef;
static unsigned *yieldWords,yieldMask,yieldAB,yieldLog,yieldTrial,yieldActive;
unsigned nano_yield_counts[6][5]; // outcome, accepted rows
const unsigned *yieldOutcome;     // of the finished cycle, NULL: do not count
#ifdef NANO_NATIVE_MTP
extern void nano_yield_count(unsigned);
#else
static void nano_yield_count(unsigned accepted){
    if(yieldOutcome && *yieldOutcome<6 && accepted<5) nano_yield_counts[*yieldOutcome][accepted]++;
}
#endif
static void yieldBuild(void){
    const char *mask=getenv("NANO_YIELD"),*tune=getenv("NANO_YIELD_TUNE");
    if(!mask || !strcmp(mask,"0")) return;
    require(mask[0]>='1' && mask[0]<='3' && !mask[1],"invalid NANO_YIELD (0..3)");
    require(mtpForkStats.b && mtpHighIds.b && mtpHighScores.b,"NANO_YIELD needs the MTP fork");
    yieldMask=mask[0]-'0';
    yieldAB=getenv("NANO_YIELD_AB")!=NULL;
    yieldLog=yieldAB || getenv("NANO_YIELD_LOG");
    float t[3]={.08f,.45f,.55f};
    char end;
    if(tune) require(sscanf(tune,"%f,%f,%f%c",t,t+1,t+2,&end)==3 && t[0]>=0 && t[0]<=1 && t[1]>=0 && t[1]<=2 &&
                     t[2]>=0 && t[2]<=1,"invalid NANO_YIELD_TUNE");
    yieldRef=buf(YIELD_WORDS);
    yieldWords=yieldRef.b.contents;
    memset(yieldWords,0,YIELD_WORDS*4);
    yieldWords[0]=yieldMask;memcpy(yieldWords+1,t,12);
    static NSString *const names[]={@"mtp_yield1",@"mtp_yield2",@"mtp_yield3"};
    for(unsigned j=0;j<3;j++){
        push(yieldGraph+j,@"mtp_tile_stats",65536/4,256,(Ref[]){mtpScores,treeCtl,mtpForkStats},3);
        push(yieldGraph+j,names[j],32,32,(Ref[]){mtpForkStats,mtpParams,params,mtpScores,treeCtl,yieldRef,mtpHighIds,mtpHighScores},8);
    }
    fprintf(stderr,"yield: mask %u cost %.3f second %.3f third %.3f%s\n",yieldMask,t[0],t[1],t[2],yieldAB?", ABBA BAAB":"");
}
// The reference for the propose half of nano_mtp_rows.S.
static void yieldSend(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> p,const Ref *a,unsigned n,
                      unsigned groups,unsigned group,unsigned pass,unsigned *at){
    Buffer b[8];NSUInteger off[8];
    for(unsigned j=0;j<n;j++){b[j]=a[j].b;off[j]=a[j].off;}
    [enc setComputePipelineState:p];
    [enc setBuffers:b offsets:off withRange:NSMakeRange(0,n)];
    if(!pass){
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
        return;
    }
    require(*at<48,"yield pass length");
    yieldWords[16+48*pass+*at]=groups;
    [enc dispatchThreadgroupsWithIndirectBuffer:yieldRef.b
        indirectBufferOffset:yieldRef.off+4*(YIELD_ARGS+144*(pass-1)+3**at)
        threadsPerThreadgroup:MTLSizeMake(group,1,1)];
    ++*at;
}
static void yieldStep(id<MTLComputeCommandEncoder> enc,const Step *s,unsigned pass,unsigned *at,const Ref *change,unsigned index){
    Ref a[8];
    memcpy(a,s->args,sizeof a);
    if(change) a[index]=*change;
    yieldSend(enc,s->pipeline,a,s->n,s->threads/s->group,s->group,pass,at);
}
static __attribute__((unused)) void yieldEncodeRows(id<MTLComputeCommandEncoder> enc,unsigned pos){
    require(mtpLong || pos+2<=2048,"MTP attention needs index keys");
    mtpArgs[2*(pos-1)]=ids[pos];mtpArgs[2*(pos-1)+1]=pos-1;
    yieldWords[8]=yieldWords[9]=0;
    for(unsigned r=0;r<3;r++){
        unsigned t=pos-1+r,at=0;
        const Step *s=mtpBody.steps;
        Ref row=mtpSyncAt(mtpParams,(size_t)t*8);
        Ref input=r?mtpShort.steps[0].args[2]:mtpSyncAt(mtpInput,(size_t)(t%mtpCapacity)*3072*4);
        Ref first[8];
        memcpy(first,s->args,sizeof first);
        first[1]=input;first[5]=row;
        yieldSend(enc,s->pipeline,first,s->n,s->threads/s->group,s->group,r,&at);
        for(unsigned j=1;j<6;j++) yieldStep(enc,s+j,r,&at,NULL,0);
        yieldStep(enc,s+6,r,&at,&row,3);
        if(mtpLong){
            if(!r) mtpIndexEncode(enc,s[2].args[2],row,1);
            else{
                yieldSend(enc,mtpIndexProj[1],(Ref[]){mtpIndexCfg,mtpIndexW,s[2].args[2],mtpIndexY},4,32,128,r,&at);
                yieldSend(enc,mtpIndexKey,(Ref[]){mtpIndexY,mtpIndexNorm,mtpIndexBias,mtpIndexKeys,row},5,1,128,r,&at);
            }
            if(t>=2048){
                const Step *q=mtpQuery.steps;
                mtpIndexWords[r][1]=t;
                for(unsigned j=0;j<3;j++) yieldStep(enc,q+j,r,&at,NULL,0);
                Ref a[8];
                memcpy(a,q[3].args,sizeof a);a[4]=mtpIndexParams[r];
                yieldSend(enc,q[3].pipeline,a,q[3].n,(t+4)/4,q[3].group,r,&at);
                yieldStep(enc,q+4,r,&at,&mtpIndexParams[r],2);
            }
        }
        yieldStep(enc,s+7,r,&at,&row,3);
        for(unsigned j=8;j<24;j++) yieldStep(enc,s+j,r,&at,NULL,0);
        yieldStep(enc,mtpShort.steps,r,&at,NULL,0);
        if(mtpHighCap && mtpHighCount){
            const Step *h=mtpHighDot.steps;
            yieldSend(enc,h->pipeline,h->args,h->n,(mtpHighCount+3)/4,h->group,r,&at);
        }
        Ref next=mtpSyncAt(mtpParams,(size_t)(pos-1)*8);
        yieldStep(enc,yieldGraph[r].steps,r,&at,NULL,0);
        yieldStep(enc,yieldGraph[r].steps+1,r,&at,&next,1);
    }
    mtpSynced=pos;
}
// Before every request, once the request's fork settings are known.
void yieldSelect(unsigned rows);
void yieldReport(void);
