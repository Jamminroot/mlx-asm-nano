// Thin integration for bench/nano_fork_select.metal into bench/nano_mtp.inc.
// Mode selection:
//   - experiment bits 10..11: 0=baseline(957), 1=prob_0.85(1981), 2=prob_0.65(3005), 3=draw(4029)
//   - or env NANO_FORK_SELECT=0..3 when bits 10..11 are zero (for static/NAS1)
//   - env NANO_FORK_TRACE=1 emits one per-cycle fork_trace line to stderr
static Graph mtpForkSel1,mtpForkSel2;
static Ref mtpForkStats,mtpForkState,mtpForkCfg;
static unsigned mtpForkSelectMode,mtpForkTrace;
static unsigned *mtpForkStateWords,*mtpForkCfgWords;

static void mtpForkSelectBuild(void){
    mtpForkStats=buf(64*8);
    mtpForkState=buf(32);
    mtpForkCfg=buf(4);
    mtpForkStateWords=mtpForkState.b.contents;
    mtpForkCfgWords=mtpForkCfg.b.contents;
    mtpForkTrace=getenv("NANO_FORK_TRACE")!=NULL;
    push(&mtpForkSel1,@"mtp_tile_stats",65536/4,256,(Ref[]){mtpScores,treeCtl,mtpForkStats},3);
    push(&mtpForkSel1,@"mtp_fork_sel1",32,32,(Ref[]){mtpForkStats,mtpParams,params,mtpScores,treeCtl,mtpForkState},6);
    mtpForkSel2.steps[0]=mtpForkSel1.steps[0];
    mtpForkSel2.n=1;
    push(&mtpForkSel2,@"mtp_fork_sel2",32,32,(Ref[]){mtpForkStats,params,mtpScores,treeCtl,mtpForkState,mtpForkCfg},6);
}

static void mtpForkSelectConfig(unsigned experiment){
    unsigned mode=(experiment>>10)&3u;
    if(!mode && getenv("NANO_FORK_SELECT")){
        mode=(unsigned)atoi(getenv("NANO_FORK_SELECT"));
        require(mode<=3u,"invalid NANO_FORK_SELECT mode (0..3)");
    }
    mtpForkSelectMode=mode;
    if(mtpForkCfgWords) mtpForkCfgWords[0]=mode;
}

static int mtpForkSelectEncode(id<MTLComputeCommandEncoder> enc,unsigned pos,unsigned t,int fork){
    if(!fork || (!mtpForkSelectMode && !mtpForkTrace)) return 0;
    if(t+1==pos){
        mtpForkSel1.steps[1].args[1].off=t*8;
        mtpForkSel1.steps[1].args[2].off=0;
        encodeSteps(enc,&mtpForkSel1,2,0,1,0);
    }else{
        encodeSteps(enc,&mtpForkSel2,2,0,1,0);
    }
    return 1;
}

static void mtpForkSelectLog(unsigned pos,const unsigned *ctl){
    if(!mtpForkTrace || mtpMode!=5 || !mtpForkStateWords) return;
    const unsigned *st=mtpForkStateWords;
    float temp,logMinP;
    memcpy(&temp,ctl+2,4);
    memcpy(&logMinP,ctl+3,4);
    float f[20];
    static const unsigned idx[20]={1,3,5,7,8,11,12,13,15, 17,19,21,22,25,26,27,29, 9,10,24};
    for(unsigned k=0;k<20;k++) memcpy(f+k,st+idx[k],4);
    fprintf(stderr,
        "fork_trace %u %.4f %.4f %u %u %u %u %u %u %u "
        "%u %.4f %u %.4f %u %.4f %u %.4f %.4f %.5f %.5f %.5f %.6f "
        "%u %.4f %u %.4f %u %.4f %.4f %.5f %.5f %.5f %.6f\n",
        pos,temp,logMinP,ctl[0],ctl[32],ctl[33],ctl[34],ctl[35],st[30],st[31],
        st[0],f[0],st[2],f[1],st[4],f[2],st[6],f[3],f[4],f[5],f[6],f[7],f[8],
        st[16],f[9],st[18],f[10],st[20],f[11],f[12],f[13],f[14],f[15],f[16]);
}
