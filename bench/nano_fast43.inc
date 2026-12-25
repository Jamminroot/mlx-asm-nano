// NANO_FAST43, a sum; 0 or unset: as before. Kernels: nano_fast43.metal.
//   1 the draft's attention in two parallel steps instead of mqa (16 thread
//     groups, each adding up to 2048 values one by one)
//   2 the copies after tree_accept in 19 dispatches instead of 81
//   4 above 2048 rows, index_top in five steps on the whole GPU instead of one
//     thread group per row: always for the draft, for target rows when the
//     request starts with FAST_LONG rows, since the steps take the place of
//     attention beside the experts
// Copies and selected positions are the same to the byte. Attention rounds
// differently, so a draft may differ; replies may not, since the verifier draws
// every token without looking at the draft.
// The graphs built before stay as they are; only the native rows encoder and
// the native tree see the new steps. NANO_FAST43_AB=1: ABBA BAAB per request,
// A is NANO_FAST43_OFF (0).
enum { FAST_LONG=6144 };
static Graph fastBody,fastCommit,fastQuery,fastTarget[2]; // one row, verifier
static Ref fastCounts,fastInfo,fastOpen;
static NanoRange fastRanges[2][3]; // one row, verifier, copies; before and after
static unsigned fastMask,fastOff;
static int fastBoth;
static void fastCopies(Step *const *old,unsigned n,NSString *name,unsigned group){
    for(unsigned at=0;at<n;at+=5){
        unsigned k=MIN(5u,n-at),size=old[at]->threads;
        int state=[name isEqual:@"tree_state5"];
        if(state) size/=4; // four uint4 per thread
        Ref a[8];
        for(unsigned j=0;j<5;j++) a[j]=old[at+MIN(j,k-1)]->args[0];
        for(unsigned j=1;j<k;j++) for(unsigned b=1;b<3;b++)
            require(old[at+j]->args[b].b==old[at]->args[b].b && old[at+j]->args[b].off==old[at]->args[b].off,"commit parameters");
        a[5]=old[at]->args[1];a[6]=old[at]->args[2];a[7]=dfConfig(size,k);
        push(&fastCommit,name,k*size,group,a,8);
    }
}
static void fastCommitBuild(void){
    // One size per dispatch. No two steps touch the same buffer.
    static Step *kinds[4][64];
    static const unsigned sizes[]={12672,49152,256,64};
    unsigned n[4]={0};
    for(unsigned j=0;j<commitTree.n;j++){
        Step *c=commitTree.steps+j;
        if(c->pipeline==mtpGatherStep.pipeline){fastCommit.steps[fastCommit.n++]=*c;continue;}
        int state=c->pipeline==pipelineFor(@"tree_state");
        require(state || c->pipeline==pipelineFor(@"tree_cache"),"commit step");
        const unsigned *cfg=(const unsigned *)((char *)c->args[3].b.contents+c->args[3].off);
        unsigned k=state?0:2;
        if(c->threads!=sizes[k]) k++;
        require(c->threads==sizes[k] && cfg[0]==sizes[k] && cfg[1]==!state && !c->args[0].off && n[k]<64,"commit size");
        kinds[k][n[k]++]=c;
    }
    require(fastCommit.n==1,"commit gather");
    for(unsigned k=0;k<4;k++) fastCopies(kinds[k],n[k],k<2?@"tree_state5":@"tree_cache5",k<2?96:sizes[k]);
}
static void fastBodyBuild(void){
    const Step *m=mtpBody.steps+7;
    require(mtpBody.n==24 && m->pipeline==pipelineFor(@"mqa") && m->n==5 && m->threads==16*256,"MTP attention step");
    nano_copy(fastBody.steps,mtpBody.steps,7*sizeof(Step));
    fastBody.n=7;
    Ref part=buf(16*32*65*4);
    push(&fastBody,@"mtp_mqa_part",16*32*32,128,(Ref[]){m->args[0],m->args[1],part,m->args[3],m->args[4]},5);
    push(&fastBody,@"mqa_join",16*256,128,(Ref[]){part,m->args[2]},2);
    nano_copy(fastBody.steps+9,mtpBody.steps+8,16*sizeof(Step));
    fastBody.n=25;
}
// The row parameters are the last argument of every step.
static void fastTop(Graph *g,const Step *top){
    require(top->pipeline==pipelineFor(@"index_top") && top->n==3 && top->threads==256 && top->group==256,"index_top step");
    Ref scores=top->args[0],indices=top->args[1],p=top->args[2];
    unsigned from=g->n;
    push(g,@"wide_count",16*256,256,(Ref[]){scores,fastCounts,p},3);
    push(g,@"wide_cut",256,256,(Ref[]){fastCounts,fastInfo,p},3);
    push(g,@"wide_gather",16*256,256,(Ref[]){scores,fastInfo,fastOpen,p},4);
    push(g,@"wide_rank",256,256,(Ref[]){scores,fastInfo,fastOpen,p},4);
    push(g,@"wide_write",16*256,256,(Ref[]){scores,fastInfo,indices,p},4);
    for(unsigned j=from;j<g->n;j++){ g->steps[j].grid=top->grid;g->steps[j].skipShort=top->skipShort;g->steps[j].parallel=0; }
}
// The waves of an attention layer from index_top on are pairs of independent
// chains, {index_top, mqa_part, ...} and the experts from byte_up_group (one
// row: sp_masks) on, then
// the rest of the first chain. Four more steps in the first move the second up.
static void fastTargetBuild(unsigned v){
    const Step *begin=fastRanges[0][v].start,*s=begin,*stop=fastRanges[0][v].stop;
    Graph *g=fastTarget+v;
    unsigned layers=0;
    require(begin==scheduled[v].steps && stop-begin+32<=2048,"target graph");
    while(s<stop){
        if(s->pipeline!=pipelineFor(@"index_top")){g->steps[g->n++]=*s++;continue;}
        const Step *pairs=s;
        unsigned n=0;
        while(s+2<stop && !s[0].parallel && s[1].parallel && !s[2].parallel && s[1].threads){ n++;s+=2; }
        require(n==5+v && pairs[1].pipeline==pipelineFor(v?@"byte_up_group":@"sp_masks") && pairs[2].pipeline==pipelineFor(@"mqa_part") &&
                pairs[4].pipeline==pipelineFor(@"mqa_join"),"attention waves");
        static Graph top;
        top.n=0;
        fastTop(&top,pairs);
        for(unsigned j=0;j<top.n+n-1;j++){
            g->steps[g->n++]=j<top.n?top.steps[j]:pairs[2*(j-top.n+1)];
            if(j<n) g->steps[g->n++]=pairs[2*j+1];
        }
        layers++;
    }
    require(layers==8 && g->n==(unsigned)(stop-begin)+32,"indexed layers");
}
static const Step *firstTop(void){
    const Step *s=scheduled[0].steps;
    while(s<scheduled[0].steps+scheduled[0].n && s->pipeline!=pipelineFor(@"index_top")) s++;
    return s;
}
static void initFast43(void){
    const char *s=getenv("NANO_FAST43"),*off=getenv("NANO_FAST43_OFF");
    for(unsigned j=0;j<2;j++){
        fastRanges[j][0]=nano_runtime.plans[0].range;
        fastRanges[j][1]=treeRanges[2];fastRanges[j][2]=treeRanges[4];
    }
    if(!s || !strcmp(s,"0")) return;
    require(s[0]>='1' && s[0]<='7' && !s[1] && (!off || (off[0]>='0' && off[0]<='7' && !off[1])),"invalid NANO_FAST43 (0..7)");
    fastMask=s[0]-'0';fastOff=off?off[0]-'0':0;
    fastBoth=getenv("NANO_FAST43_AB")!=NULL;
    require((schedule&WAVES) && single.n==scheduled[0].n,"NANO_FAST43 needs the scheduled verifier");
    fastCounts=buf(4*16*2048);fastInfo=buf(4*64);fastOpen=buf(4*65536);
    fastBodyBuild();
    fastCommitBuild();
    require(mtpQuery.n==5,"MTP index query");
    nano_copy(fastQuery.steps,mtpQuery.steps,4*sizeof(Step));
    fastQuery.n=4;
    fastTop(&fastQuery,mtpQuery.steps+4);
    // The runtime splits the one-row graph by index; the first indexed layer lies behind the split.
    require(!leadLayers || nano_runtime.chain.split<=(unsigned)(firstTop()-scheduled[0].steps),"split target graph");
    fastTargetBuild(0);
    fastTargetBuild(1);
    const Graph *g[]={fastTarget,fastTarget+1,&fastCommit};
    for(unsigned k=0;k<3;k++){ fastRanges[1][k].start=(Step *)g[k]->steps;fastRanges[1][k].stop=(Step *)g[k]->steps+g[k]->n; }
    fprintf(stderr,"fast43: mask %u, draft body %u, commit %u -> %u, verifier %u -> %u%s\n",fastMask,fastBody.n,commitTree.n,fastCommit.n,
            (unsigned)(treeRanges[2].stop-treeRanges[2].start),fastTarget[1].n,fastBoth?", ABBA BAAB":"");
}
// Before every request; rows of its prompt.
static void fast43Select(unsigned rows){
    static unsigned trial;
    if(!fastMask) return;
    unsigned i=trial++,mask=!fastBoth || !i || (0x96u>>((i-1)&7)&1)?fastMask:fastOff;
    int body=mask&1,query=!!(mask&4);
    mtpRows.body=(body?&fastBody:&mtpBody)->steps;
    mtpRows.after=body?17:16;
    mtpRows.query=(query?&fastQuery:&mtpQuery)->steps;
    mtpRows.tops=query?5:1;
    int target=query && rows>=FAST_LONG;
    // Only the steps: heads and bounds of the ranges belong to others.
    NanoRange *at[]={&nano_runtime.plans[0].range,treeRanges+2,treeRanges+4};
    for(unsigned k=0;k<3;k++){
        const NanoRange *f=&fastRanges[k<2?target:!!(mask&2)][k];
        at[k]->start=f->start;at[k]->stop=f->stop;
    }
    single.n=target?fastTarget[0].n:scheduled[0].n;
    if(fastBoth) fprintf(stderr,"fast43 mode %u rows %u\n",mask,rows);
}
