// Thin integration for bench/nano_fork_high.metal into bench/nano_mtp.inc (on cf606de).
// Control:
//   - experiment bits 13..14: 0=off (cf606de control), 1=cap 128 (+8192), 2=cap 256 (+16384)
//     e.g. with CDF mode 3 (4029): 4029 (off) vs 12221 (cap 128) vs 20413 (cap 256)
//   - or env NANO_FORK_HIGH=0|1|2|128|256 when bits 13..14 are zero (for static/NAS1)
static Graph mtpHighDot,mtpForkHigh1,mtpForkHigh2;
static Ref mtpHighIds,mtpHighScores;
static unsigned *mtpHighIdsWords;
static unsigned mtpHighCap,mtpHighCount,mtpHighLastPos;
static uint32_t mtpHighLastTok;
static unsigned mtpHighRecency[256];
#ifdef NANO_DISPATCH_REFERENCE
static uint32_t mtpHighSorted[256];
static uint16_t mtpHighSeenGen[196608];
static uint16_t mtpHighGen;
#endif

static void mtpForkHighReset(void){
    mtpHighCount=0;
    mtpHighLastPos=UINT_MAX;
    mtpHighLastTok=0;
    if(mtpHighIdsWords) mtpHighIdsWords[0]=0;
}

static void mtpForkHighBuild(void){
    mtpHighIds=buf(257);
    mtpHighScores=buf(256);
    mtpHighIdsWords=mtpHighIds.b.contents;
    mtpForkHighReset();
    push(&mtpHighDot,@"mtp_high_scores",128,128,
         (Ref[]){mtpHead.steps[0].args[1],mtpShort.steps[0].args[2],mtpHighIds,mtpHighScores},4);
    mtpForkHigh1.steps[0]=mtpForkSel1.steps[0];
    mtpForkHigh1.n=1;
    push(&mtpForkHigh1,@"mtp_fork_high1",32,32,
         (Ref[]){mtpForkStats,mtpParams,params,mtpScores,treeCtl,mtpForkState,mtpHighIds,mtpHighScores},8);
    mtpForkHigh2.steps[0]=mtpForkSel1.steps[0];
    mtpForkHigh2.n=1;
    push(&mtpForkHigh2,@"mtp_fork_high2",32,32,
         (Ref[]){mtpForkStats,params,mtpScores,treeCtl,mtpForkState,mtpForkCfg,mtpHighIds,mtpHighScores},8);
}

static void mtpForkHighConfig(unsigned experiment){
    unsigned bits=(experiment>>13)&3u;
#ifdef NANO_HIGH_INTERLEAVE
    // Benchmark-only NAS1: cycle ABBA, then BAAB, without altering the
    // protocol or seed. Caller sends four uncached copies of each request.
    static unsigned trial;
    if(binaryWire) bits=(0x96u>>(trial++&7))&1;
#endif
    require(bits<=2u,"invalid high-ID experiment bits (0..2)");
    unsigned cap=bits==1u?128u:bits==2u?256u:0u;
    if(!cap && getenv("NANO_FORK_HIGH")){
        unsigned v=(unsigned)atoi(getenv("NANO_FORK_HIGH"));
        if(v==1u || v==128u) cap=128u;
        else if(v==2u || v==256u) cap=256u;
        else require(v==0u,"invalid NANO_FORK_HIGH (0|1|2|128|256)");
    }
    mtpHighCap=cap;
    mtpForkHighReset();
}

#ifndef NANO_DISPATCH_REFERENCE
extern unsigned nano_recent(unsigned *,unsigned *,const int *,unsigned,unsigned,unsigned);
static void mtpForkHighUpdate(const int *tokens,unsigned pos){
    if(!mtpHighCap) return;
    unsigned begin=mtpHighLastPos+1;
    if(begin && (pos<mtpHighLastPos || (uint32_t)tokens[mtpHighLastPos]!=mtpHighLastTok)){
        begin=0;
        mtpHighIdsWords[0]=0;
    }
    mtpHighCount=nano_recent(mtpHighIdsWords,mtpHighRecency,tokens,begin,pos+1,mtpHighCap);
    mtpHighLastPos=pos;
    mtpHighLastTok=tokens[pos];
}
#else
static void mtpForkHighPublish(void){
    if(!mtpHighIdsWords) return;
    mtpHighIdsWords[0]=mtpHighCount;
    if(mtpHighCount) memcpy(mtpHighIdsWords+1,mtpHighSorted,mtpHighCount*sizeof(uint32_t));
}

// Maintain the exact M <= cap most-recent unique high-IDs (>= 65536, < 262144)
// from tokens[0..pos], stored in strictly ascending Tekken ID order.
static void mtpForkHighUpdate(const int *tokens,unsigned pos){
    if(!mtpHighCap) return;
    int needRebuild=(mtpHighLastPos==UINT_MAX || pos<mtpHighLastPos ||
                     (uint32_t)tokens[mtpHighLastPos]!=mtpHighLastTok);
    if(needRebuild){
        if(++mtpHighGen==0){
            memset(mtpHighSeenGen,0,sizeof mtpHighSeenGen);
            mtpHighGen=1;
        }
        uint16_t gen=mtpHighGen;
        unsigned cnt=0;
        for(unsigned k=pos+1;k-->0;){
            uint32_t id=(uint32_t)tokens[k];
            if(id<65536u || id>=262144u) continue;
            uint32_t hi=id-65536u;
            if(mtpHighSeenGen[hi]==gen) continue;
            mtpHighSeenGen[hi]=gen;
            // Insertion sort into strictly ascending order (cnt < 256)
            unsigned at=cnt;
            while(at>0 && mtpHighSorted[at-1]>id){
                mtpHighSorted[at]=mtpHighSorted[at-1];
                mtpHighRecency[at]=mtpHighRecency[at-1];
                at--;
            }
            mtpHighSorted[at]=id;
            mtpHighRecency[at]=k;
            if(++cnt==mtpHighCap) break;
        }
        mtpHighCount=cnt;
        mtpHighLastPos=pos;
        mtpHighLastTok=(uint32_t)tokens[pos];
        mtpForkHighPublish();
        return;
    }
    if(pos==mtpHighLastPos) return;
    int dirty=0;
    for(unsigned k=mtpHighLastPos+1;k<=pos;k++){
        uint32_t id=(uint32_t)tokens[k];
        if(id<65536u || id>=262144u) continue;
        // Binary search in mtpHighSorted[0..mtpHighCount-1]
        unsigned lo=0,hi=mtpHighCount;
        while(lo<hi){
            unsigned mid=(lo+hi)>>1;
            if(mtpHighSorted[mid]<id) lo=mid+1;
            else hi=mid;
        }
        if(lo<mtpHighCount && mtpHighSorted[lo]==id){
            mtpHighRecency[lo]=k;
            continue;
        }
        if(mtpHighCount<mtpHighCap){
            for(unsigned j=mtpHighCount;j>lo;j--){
                mtpHighSorted[j]=mtpHighSorted[j-1];
                mtpHighRecency[j]=mtpHighRecency[j-1];
            }
            mtpHighSorted[lo]=id;
            mtpHighRecency[lo]=k;
            mtpHighCount++;
            dirty=1;
        }else{
            // Evict least-recently-seen entry, then insert id in sorted order
            unsigned ev=0;
            for(unsigned j=1;j<mtpHighCount;j++)
                if(mtpHighRecency[j]<mtpHighRecency[ev]) ev=j;
            if(lo>ev){
                unsigned dst=lo-1;
                for(unsigned j=ev;j<dst;j++){
                    mtpHighSorted[j]=mtpHighSorted[j+1];
                    mtpHighRecency[j]=mtpHighRecency[j+1];
                }
                mtpHighSorted[dst]=id;
                mtpHighRecency[dst]=k;
            }else{
                for(unsigned j=ev;j>lo;j--){
                    mtpHighSorted[j]=mtpHighSorted[j-1];
                    mtpHighRecency[j]=mtpHighRecency[j-1];
                }
                mtpHighSorted[lo]=id;
                mtpHighRecency[lo]=k;
            }
            dirty=1;
        }
    }
    mtpHighLastPos=pos;
    mtpHighLastTok=(uint32_t)tokens[pos];
    if(dirty) mtpForkHighPublish();
}

#endif
static int mtpForkHighEncode(id<MTLComputeCommandEncoder> enc,unsigned pos,unsigned t,int fork){
    if(!fork || !mtpHighCap || !mtpHighCount) return 0;
    mtpHighDot.steps[0].threads=((mtpHighCount+3u)&~3u)*32u;
    encodeSteps(enc,&mtpHighDot,1,0,1,0);
    if(t+1==pos){
        mtpForkHigh1.steps[1].args[1].off=t*8;
        mtpForkHigh1.steps[1].args[2].off=0;
        encodeSteps(enc,&mtpForkHigh1,2,0,1,0);
    }else{
        encodeSteps(enc,&mtpForkHigh2,2,0,1,0);
    }
    return 1;
}
