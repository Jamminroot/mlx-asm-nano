// Offline, aligned MTP-1 probe. Only map block 40 of Preview into Metal.
// Reuse the target's embedding and output projection, never its KV state.
static Graph mtpRead,mtpBody,mtpHead,mtpShort,mtpHigh;
static Graph mtpChoose,mtpFork;
static unsigned mtpSynced;
static unsigned mtpWireExperiment;
static Ref mtpInput,mtpParams,mtpScores;
static unsigned mtpCount,mtpRoot[CTX],mtpLong,mtpCapacity;
static float *mtpReference;
static Graph mtpQuery,mtpKey;
static Ref mtpIndexParams[3];
static unsigned *mtpArgs,*mtpIndexWords[3];
static float *mtpRing,*mtpHidden;
static void mtpSave(unsigned pos,unsigned row){
    require(pos<CTX && pos==mtpCount && row<BATCH,"noncontiguous MTP history");
    memcpy(mtpRing+3072*(pos%mtpCapacity),mtpHidden+3072*row,3072*4);
    if(mtpReference) memcpy(mtpReference+3072*pos,mtpHidden+3072*row,3072*4);
    mtpCount++;
}
static void mtpMV(Graph *g,Ref w,Ref x,Ref y,unsigned k,unsigned n){
    Ref cfg=buf(3);
    memcpy(cfg.b.contents,(unsigned[]){k,n,n},12);
    push(g,@"bf_mv",n*32,128,(Ref[]){cfg,w,x,y},4);
}
static void mtpBuild(void){
    require(treeEnabled && !treeQueue && !getenv("NANO_GPU_DRAW") && !getenv("NANO_ADAPT"),
            "MTP probe needs continuous single-cycle tree");
    mtpRead.steps[0]=single.steps[single.n-2];
    require(mtpRead.steps[0].pipeline==pipelines[@"read_hc"],"unexpected MTP readout");
    mtpRead.steps[0].grid=ROWS;mtpRead.n=1;
    layer=-1;
    Ref emb=weight("token_embd",30,3072,262144,1),output=weight("output",30,3072,262144,1);
    static gguf_file_t preview;
    const char *path=getenv("NANO_MTP_PATH");
    require(path && !gguf_open(&preview,path),"missing Preview GGUF");
    gguf_file_t saved=file;
    file=preview;layer=40;
    mtpCapacity=getenv("NANO_MTP_AB")?2*BATCH:2048;
    mtpInput=buf(mtpCapacity*3072);mtpParams=buf(2*(CTX+4));mtpScores=buf(262144);
    mtpRing=mtpInput.b.contents;mtpHidden=hidden.b.contents;mtpArgs=mtpParams.b.contents;
    static Graph gather;
    push(&gather,@"mtp_gather",3072/4,256,
         (Ref[]){hidden,mtpInput,params,treeCtl,dfConfig(mtpCapacity,0)},5);
    mtpGatherStep=gather.steps[0];
    mtpLinearStep=mtpRead.steps[0];
    mtpLinearStep.pipeline=pipelineFor(@"mtp_linear_hc");
    mtpLinearStep.args[4]=mtpInput;
    mtpLinearStep.args[5]=params;
    mtpLinearStep.args[6]=mtpGatherStep.args[4];
    mtpLinearStep.n=7;
    Ref x=buf(3072),base=buf(3072),r=buf(3072),res=buf(3072),out=buf(3072),extra=buf(3072);
    Ref a=buf(6144),q=buf(4096),k=buf(256),v=buf(256),kv=buf(CTX*256),y=buf(4096);
    Ref prob=buf(512),picks=buf(20),latent=buf(768),up=buf(40960),down=buf(7680),ff=buf(4096);
#define MP(name,n,t,...) push(&mtpBody,@#name,n,t,(Ref[]){__VA_ARGS__},sizeof((Ref[]){__VA_ARGS__})/sizeof(Ref))
#define MM(name,x,y,k,n) mtpMV(&mtpBody,weight(name,30,k,n,1),x,y,k,n)
    MP(mtp_input,256,256,emb,mtpInput,W("nextn.enorm",3072),W("nextn.hnorm",3072),a,mtpParams);
    MM("nextn.eh_proj",a,base,6144,3072);
    MP(mtp_norm,256,256,base,W("attn_norm",3072),x);
    MM("attn_q",x,q,3072,4096);
    MM("attn_k",x,k,3072,256);
    MM("attn_v",x,v,3072,256);
    MP(cache_kv,256,256,k,v,kv,mtpParams);
    Ref indices=buf(2048);
    MP(mqa,16*256,256,q,kv,y,mtpParams,indices);
    MM("attn_output",y,out,4096,3072);
    MP(mtp_add,3072,256,base,out,buf(3072),res);
    MP(mtp_norm,256,256,res,W("ffn_norm",3072),x);
    MP(mtp_norm,256,256,base,W("ffn_pre_exp_norm",3072),r);
    MP(router,512*32,128,weight("ffn_gate_inp",0,3072,512,1),r,prob);
    MP(select10,32,32,prob,W("exp_probs_b.bias",512),picks);
    MM("ffn_latent_down",r,latent,3072,768);
    MP(expert_up,40960*8,128,weight("ffn_up_exps",39,768,4096,512),latent,up,picks);
    MP(expert_down,7680*8,128,weight("ffn_down_exps",39,4096,768,512),up,down,picks);
    MP(reduce10,256,256,down,picks,W("ffn_routed_norm",768),latent);
    MM("ffn_latent_up",latent,extra,768,3072);
    MM("ffn_up_shexp",x,ff,3072,4096);
    MP(activate,4096,256,ff);
    MM("ffn_down_shexp",ff,out,4096,3072);
    MP(mtp_add,3072,256,res,out,extra,base);
    MP(mtp_norm,256,256,base,W("nextn.shared_head_norm",3072),x);
    mtpMV(&mtpHead,output,x,mtpScores,3072,262144);
    require(screen.n>=2 && screen.steps[0].pipeline==pipelines[@"head_screen"] &&
            screen.steps[1].pipeline==pipelines[@"h6_one"],"need INT8/INT6 screen");
    mtpShort.steps[0]=screen.steps[0];mtpHigh.steps[0]=screen.steps[1];
    mtpShort.n=mtpHigh.n=1;
    for(unsigned j=0;j<2;j++){
        Step *s=j?mtpHigh.steps:mtpShort.steps;
        s->args[2]=x;s->args[3]=mtpScores;
    }
    Ref peaks=buf(128);
    push(&mtpChoose,@"tree_peaks",65536/4,256,(Ref[]){mtpScores,peaks},2);
    push(&mtpChoose,@"mtp_pick",32,32,(Ref[]){peaks,mtpParams,params},3);
    mtpFork.steps[0]=mtpChoose.steps[0];mtpFork.n=1;
    push(&mtpFork,@"mtp_fork",32,32,(Ref[]){peaks,mtpParams,params,mtpScores},4);
    Ref keys=buf(CTX*64),ik=buf(128*128),ix=buf(3072),iq=buf(512),iw=buf(4),scores=buf(CTX);
    mtpMV(&mtpKey,weight("indexer.attn_k",30,3072,128,1),x,ik,3072,128);
    push(&mtpKey,@"index_key",128,128,(Ref[]){ik,W("indexer.k_norm",128),
         W("indexer.k_norm.bias",128),keys,mtpParams},5);
    mtpKey.steps[1].grid=ROWS;
    // causalEnd reads p[MAX_BATCH].y. Never alias it with a future token.
    for(unsigned j=0;j<3;j++){
        mtpIndexParams[j]=buf(2*BATCH+2);
        mtpIndexWords[j]=mtpIndexParams[j].b.contents;
    }
    push(&mtpQuery,@"index_query",256,256,(Ref[]){x,W("indexer.q_norm",3072),W("indexer.q_norm.bias",3072),ix},4);
    mtpMV(&mtpQuery,weight("indexer.attn_q_b",30,3072,512,1),ix,iq,3072,512);
    push(&mtpQuery,@"index_weights",128,128,(Ref[]){x,weight("indexer.proj",0,3072,4,1),iw},3);
    push(&mtpQuery,@"index_score",CTX*32,128,(Ref[]){iq,keys,iw,scores,mtpIndexParams[0]},5);
    push(&mtpQuery,@"index_top",256,256,(Ref[]){scores,indices,mtpIndexParams[0]},3);
#undef MP
#undef MM
    file=saved;layer=-1;
}
#include "nano_mtp_sync.inc"
#include "nano_mtp_index.inc"
#include "nano_fork_select.inc"
#include "nano_fork_high.inc"
#include "nano_yield957.inc"
static unsigned mtpBatch,mtpChecked,mtpCheckStart;
static Ref mtpAudit,mtpAuditKeys;
static unsigned mtpIndexed;
static void mtpCheckRows(unsigned pos){
    unsigned count=pos-1-mtpCheckStart;
    size_t offset=(size_t)mtpCheckStart*1024;
    require(!memcmp((char *)mtpAudit.b.contents+offset,
                    (char *)mtpBody.steps[6].args[2].b.contents+offset,count*1024),
            "MTP real KV mismatch");
    mtpChecked+=count;
    if(!mtpLong) return;
    require(!memcmp((char *)mtpAuditKeys.b.contents+offset/4,
                    (char *)mtpKey.steps[1].args[3].b.contents+offset/4,count*256),
            "MTP index key mismatch");
}
static void mtpCheckSync(unsigned pos){
    mtpCheckRows(pos);
    if(!mtpLong) return;
    unsigned last=pos+(mtpMode!=5);
    if(last<2048) return;
    const unsigned *z=mtpQuery.steps[4].args[0].b.contents,*idx=mtpQuery.steps[4].args[1].b.contents;
    unsigned worst=0,best=0,n=0;
    int omitted=0;
    for(unsigned i=0;i<=last;i++){
        if(n<2048 && idx[n]==i){
            if(!n || z[i]<=z[worst]) worst=i;
            n++;
        }else{
            if(!omitted || z[i]>z[best]) best=i;
            omitted=1;
        }
    }
    require(n==2048 && omitted && (z[worst]>z[best] || (z[worst]==z[best] && worst<best)),
            "MTP unstable sparse index");
    mtpIndexed++;
}
static void mtpEncodeRows(id<MTLComputeCommandEncoder> enc,unsigned pos,int propose){
    require(pos>mtpSynced && pos-mtpSynced<=mtpCapacity,"MTP history overwritten");
    unsigned *arg=mtpArgs;
    int fork=mtpMode==5;
    // Overwrite provisional ancestors with actual target rows. Offsets are
    // captured at encode time; token IDs for deeper steps stay on the GPU.
    unsigned start=mtpSynced;
    if(mtpBatch){
        mtpCheckStart=start;
        for(unsigned t=start;t<pos-1;t++){
            arg[2*t]=ids[t+1];arg[2*t+1]=t;
        }
        for(unsigned j=start;j<pos-1;){
            unsigned slot=j%mtpCapacity;
            unsigned rows=MIN(MIN(pos-1-j,(unsigned)MTP_SYNC_ROWS),mtpCapacity-slot);
            mtpSyncEncodeAt(enc,j,rows,slot);
            if(mtpLong) mtpIndexEncode(enc,mtpSyncX,mtpSyncAt(mtpParams,j*8),rows);
            j+=rows;
        }
        if(!mtpAudit.b) start=pos-1;
    }
    if(propose && yieldActive){
        require(fork && mtpBatch && !mtpAudit.b,"NANO_YIELD needs the batched fork without audit");
        yieldEncodeRows(enc,pos);
        return;
    }
    unsigned end=propose?pos+2-fork:pos-1;
    require(mtpLong || end<=2048,"MTP attention needs index keys");
    for(unsigned t=start;t<end;t++){
        Ref input=mtpInput;
        if(t<pos){
            arg[2*t]=ids[t+1];arg[2*t+1]=t;
            input.off=(t%mtpCapacity)*3072*4;
        }else input=mtpShort.steps[0].args[2];
        mtpBody.steps[0].args[1]=input;
        mtpBody.steps[0].args[5].off=mtpBody.steps[6].args[3].off=mtpBody.steps[7].args[3].off=t*8;
        int sync=t+1<pos;
        Ref *kv=mtpBody.steps[6].args+2,saved=*kv;
        if(sync && mtpBatch) *kv=mtpAudit;
        if(mtpLong && !(sync && mtpBatch)){
            encodeSteps(enc,&mtpBody,7,0,1,0);
            mtpIndexEncode(enc,mtpBody.steps[2].args[2],mtpSyncAt(mtpParams,t*8),1);
            if(!sync){
                if(t>=2048){
                    Ref meta=mtpIndexParams[t+1-pos];
                    mtpIndexWords[t+1-pos][1]=t;
                    mtpQuery.steps[3].args[4]=mtpQuery.steps[4].args[2]=meta;
                    encodeSteps(enc,&mtpQuery,mtpQuery.n,t+1,1,0);
                }
                encodeRange(enc,&mtpBody,7,mtpBody.n,0,1,0,NULL);
            }
        }else encodeSteps(enc,&mtpBody,sync?7:mtpBody.n,0,1,0);
        if(mtpLong && sync && mtpBatch){
            Ref *keys=mtpKey.steps[1].args+3,prior=*keys;
            *keys=mtpAuditKeys;
            mtpKey.steps[1].args[4]=mtpSyncAt(mtpParams,t*8);
            encodeSteps(enc,&mtpKey,2,0,1,0);
            *keys=prior;
        }
        *kv=saved;
        if(sync) continue;
        encodeSteps(enc,&mtpShort,1,0,1,0);
        if(!mtpForkHighEncode(enc,pos,t,fork) && !mtpForkSelectEncode(enc,pos,t,fork)){
            Graph *choose=fork && t+1==pos?&mtpFork:&mtpChoose;
            choose->steps[1].args[1].off=t*8;
            choose->steps[1].args[2].off=(t+1-pos)*8;
            encodeSteps(enc,choose,2,0,1,0);
        }
    }
    mtpSynced=propose?pos:pos-1;
}
// Append to the target command after its logits are complete. The readout
// writes directly into the ring, splitting both bindings at wraparound.
static void mtpPromptRows(id<MTLCommandBuffer> cmd,unsigned end,unsigned width){
    require(end==mtpCount+width && end-mtpSynced<=mtpCapacity,"MTP prompt window");
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    Step s=mtpRead.steps[0];
    for(unsigned j=0;j<width;){
        unsigned slot=(mtpCount+j)%mtpCapacity,n=MIN(width-j,mtpCapacity-slot);
        mtpRead.steps[0].args[0]=mtpSyncAt(s.args[0],j*s.args[0].stride);
        mtpRead.steps[0].args[3]=mtpSyncAt(mtpInput,slot*3072*4);
        encodeSteps(enc,&mtpRead,1,end,n,0);
        j+=n;
    }
    mtpRead.steps[0]=s;
    mtpCount=end;
    if(mtpDirect&32) mtpEncodeRows(enc,end,0);
    [enc endEncoding];
}
static void mtpAcceptLinear(unsigned start,unsigned end,unsigned width){
    require(start==mtpCount && start<end && end-start<=width && start+width<=CTX &&
            start+width-mtpSynced<=mtpCapacity,"MTP linear window");
    if(mtpAudit.b || mtpReference) for(unsigned t=start;t<end;t++){
        const float *src=mtpHidden+(t-start)*3072;
        if(mtpAudit.b) require(!memcmp(src,mtpRing+(t%mtpCapacity)*3072,3072*4),"MTP linear readout mismatch");
        if(mtpReference) memcpy(mtpReference+t*3072,src,3072*4);
    }
    mtpCount=end;
}
static void mtpFinishPrompt(unsigned end,unsigned width){
    if(mtpAudit.b && (mtpDirect&32)) mtpCheckRows(end);
    if(mtpAudit.b){
        id<MTLCommandBuffer> read=encodeGraph(&mtpRead,1,end,width,0);
        [read commit];[read waitUntilCompleted];
        require(read.status==MTLCommandBufferStatusCompleted,"MTP prompt oracle");
        for(unsigned j=0;j<width;j++)
            require(!memcmp((float *)hidden.b.contents+j*3072,
                            (float *)mtpInput.b.contents+((end-width+j)%mtpCapacity)*3072,3072*4),
                    "MTP direct readout mismatch");
    }
    if(mtpReference) for(unsigned j=end-width;j<end;j++)
        memcpy(mtpReference+3072*j,(float *)mtpInput.b.contents+3072*(j%mtpCapacity),3072*4);
}
// Keep one pending row for the next root. Between checks the largest
// target batch is BATCH, so two batches suffice even across copy runs.
static void mtpFlush(void){
    if(mtpCount-mtpSynced<BATCH) return;
    id<MTLCommandBuffer> cmd=[queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    mtpEncodeRows(enc,mtpCount,0);
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,"MTP window flush");
    if(mtpBatch && mtpAudit.b) mtpCheckRows(mtpCount);
}
// Diagnostic: reconstruct all draft KV from the identical consumed target
// trajectory. No cached MTP row, pending input, or index key can survive.
static void mtpRebuild(unsigned count){
    require(mtpReference && mtpBatch && mtpMode,"MTP rebuild requires audit history");
    memset(mtpBody.steps[6].args[2].b.contents,0,CTX*1024);
    memset(mtpKey.steps[1].args[3].b.contents,0,CTX*256);
    memset(mtpInput.b.contents,0,mtpInput.b.length);
    mtpSynced=mtpCount=0;
    while(mtpCount<count){
        unsigned slot=mtpCount%mtpCapacity,n=MIN(count-mtpCount,(unsigned)BATCH);
        memcpy((float *)mtpInput.b.contents+slot*3072,mtpReference+mtpCount*3072,n*3072*4);
        mtpCount+=n;
        mtpFlush();
    }
}
static void mtpPropose(id<MTLComputeCommandEncoder> enc,unsigned pos){
    require(pos==mtpCount && pos+3<=CTX && mtpSynced<pos,"invalid MTP sync");
    unsigned *p=paramWords,anc=0;
    for(unsigned d=0;d<4;d++){
        p[2*d+1]=pos+d;
        p[32+2*d]=d?d-1:0;p[33+2*d]=d;
        anc|=d<<(2*d);p[40+2*d]=anc;p[41+2*d]=0;
    }
    if(mtpMode==5){
        p[38]=0;p[39]=1;p[46]=3u<<2;
        controlWords[27]=1;
        mtpForkHighUpdate(ids,pos);
    }
    p[2*BATCH]=4;p[2*BATCH+1]=2;
    mtpEncodeRows(enc,pos,1);
}
static double mtpTime(Graph *g,unsigned n){
    id<MTLCommandBuffer> cmd=encodeGraph(g,n,0,1,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,"MTP dispatch failed");
    return 1000*(cmd.GPUEndTime-cmd.GPUStartTime);
}
static unsigned mtpBestLow(void){
    const float *z=mtpScores.b.contents;
    unsigned local=0;
    for(unsigned j=1;j<65536;j++) if(z[j]>z[local]) local=j;
    return local;
}
// Follow a greedy branch only while it matches the observed continuation.
// A mismatched draft cannot earn deeper hits. Rebuild its provisional KV
// from target hidden rows on the next outer iteration before reading it.
static void mtpChains(unsigned first,unsigned end){
    unsigned hist[4]={},depth[3]={},next=first,cycles=0,rootHits[3]={},roots=0;
    Ref *input=mtpBody.steps[0].args+1;
    for(unsigned pos=1;pos+3<end;pos++) @autoreleasepool {
        *input=mtpInput;input->off=(pos-1)*3072*4;
        memcpy(mtpParams.b.contents,(unsigned[]){ids[pos],pos-1},8);
        if(pos!=next && !mtpRoot[pos]){mtpTime(&mtpBody,7);continue;}
        unsigned taken=0;
        for(unsigned d=0;d<3;d++){
            mtpTime(&mtpBody,mtpBody.n);
            mtpTime(&mtpShort,1);
            unsigned pick=mtpBestLow();
            if(pick!=(unsigned)ids[pos+d+1]) break;
            taken++;
            *input=mtpShort.steps[0].args[2]; // nextn.shared_head_norm output
            memcpy(mtpParams.b.contents,(unsigned[]){pick,pos+d},8);
        }
        if(mtpRoot[pos]){
            roots++;
            for(unsigned d=0;d<taken;d++) rootHits[d]++;
        }
        if(pos==next){
            cycles++;hist[taken]++;
            for(unsigned d=0;d<taken;d++) depth[d]++;
            next+=taken+1;
        }
    }
    *input=mtpInput;
    require(cycles && next-first==cycles+depth[0]+depth[1]+depth[2],"MTP chain accounting");
    fprintf(stderr,"mtp_chain roots %u d1 %u d2 %u d3 %u cycles %u tokens %u one %u two %u three %u four %u tail %u\n",
            roots,rootHits[0],rootHits[1],rootHits[2],cycles,next-first,hist[0],hist[1],hist[2],hist[3],end-next);
}
static void mtpReplay(unsigned end,unsigned rounds,unsigned prompt){
    require(mtpCount==end && rounds,"incomplete MTP history");
    if(getenv("NANO_MTP_CHAIN")){mtpChains(prompt,end);return;}
    double body=0,head=0,loTime=0,hiTime=0;
    unsigned low=0,hybrid=0,bfLow=0,agree=0,second=0,lowSecond=0,seen=0;
    unsigned count=0,df=0,hit=0,both=0,top3=0,top32=0,high=0;
    for(unsigned t=0;t+1<end;t++) @autoreleasepool {
        // h[t] and observed token[t+1] predict the draw at t+2.
        memcpy(mtpParams.b.contents,(unsigned[]){ids[t+1],t},8);
        mtpBody.steps[0].args[1].off=t*3072*4;
        if(!mtpRoot[t+1]){mtpTime(&mtpBody,7);continue;}
        body+=mtpTime(&mtpBody,mtpBody.n);
        head+=mtpTime(&mtpHead,mtpHead.n);
        const float *z=mtpScores.b.contents;
        unsigned target=ids[t+2],rank=0;
        float value=z[target];
        require(isfinite(value) && isfinite(nano_peak(z)),"invalid MTP logits");
        for(unsigned j=0;j<262144;j++) rank+=z[j]>value || (z[j]==value && j<target);
        unsigned d=mtpRoot[t+1]==target+1;
        count++;df+=d;hit+=!rank;both+=d && !rank;
        top3+=rank<3;top32+=rank<32;high+=!rank && target>=65536;
        second+=rank==1;
        if(!rank && target>=65536)
            for(unsigned j=0;j<=t+1;j++) if((unsigned)ids[j]==target){seen++;break;}
        unsigned best=nano_first(z,nano_peak(z));
        unsigned local=0;
        for(unsigned j=1;j<65536;j++) if(z[j]>z[local]) local=j;
        bfLow+=local==target;
        loTime+=mtpTime(&mtpShort,1);
        low+=mtpBestLow()==target;
        if(target<65536){
            unsigned lr=0;
            for(unsigned j=0;j<65536;j++) lr+=z[j]>z[target] || (z[j]==z[target] && j<target);
            lowSecond+=lr==1;
        }
        mtpTime(&mtpFork,2);
        unsigned *p=params.b.contents;
        require(p[2]==mtpBestLow() && p[6]<65536 && p[6]!=p[2],"MTP fork first");
        unsigned runner=p[2]?0:1;
        for(unsigned j=0;j<65536;j++) if(j!=p[2] && z[j]>z[runner]) runner=j;
        require(p[6]==runner,"MTP fork second");
        hiTime+=mtpTime(&mtpHigh,1);
        unsigned mixed=nano_first(z,nano_peak(z));
        hybrid+=mixed==target;agree+=mixed==best;
    }
    require(count==rounds,"MTP root count");
    fprintf(stderr,"mtp_rank bf_second %u int8_second %u high_seen %u\n",second,lowSecond,seen);
    fprintf(stderr,"mtp roots %u df %u top1 %u both %u top3 %u top32 %u high_hits %u body_ms %.4f head_ms %.4f\n",
            count,df,hit,both,top3,top32,high,body/count,head/count);
    fprintf(stderr,"mtp_heads roots %u bf_prefix %u int8 %u hybrid %u agree %u int8_ms %.4f int6_ms %.4f\n",
            count,bfLow,low,hybrid,agree,loTime/count,hiTime/count);
}
