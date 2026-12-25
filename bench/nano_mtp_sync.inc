// Batched replacement for steps 0..6 of mtpBody on confirmed rows.
// Include after nano_mtp.inc; call mtpSyncBuild() after mtpBuild().
#ifndef NANO_MTP_SYNC_INC
#define NANO_MTP_SYNC_INC
enum { MTP_SYNC_ROWS=128 };
static id<MTLComputePipelineState> mtpSyncInput,mtpSyncNorm,mtpSyncProj[9],mtpSyncKV[9];
static Ref mtpSyncA,mtpSyncBase,mtpSyncX;
static size_t mtpSyncCapacity,mtpParamCapacity;
static void mtpSyncBuild(void){
    mtpSyncCapacity=mtpInput.b.length/(3072*4);
    mtpParamCapacity=mtpParams.b.length/8;
    static const char *const names[]={"mtp_input","bf_mv","mtp_norm","bf_mv","bf_mv","bf_mv","cache_kv"};
    require(mtpBody.n>=7,"MTP body missing");
    for(unsigned j=0;j<7;j++)
        require(mtpBody.steps[j].pipeline==pipelines[@(names[j])],"unexpected MTP sync graph");
    const unsigned *c=mtpBody.steps[1].args[0].b.contents;
    require(c[0]==6144 && c[1]==3072 && c[2]==3072,"unexpected MTP input projection");
    for(unsigned j=4;j<6;j++){
        c=mtpBody.steps[j].args[0].b.contents;
        require(c[0]==3072 && c[1]==256,"unexpected MTP K/V projection");
    }
    mtpSyncInput=pipelineFor(@"mtp_sync_input");mtpSyncNorm=pipelineFor(@"mtp_sync_norm");
    for(unsigned n=1;n<=8;n++){
        mtpSyncProj[n]=pipelineFor([NSString stringWithFormat:@"mtp_sync_proj%u",n]);
        mtpSyncKV[n]=pipelineFor([NSString stringWithFormat:@"mtp_sync_kv%u",n]);
        require(mtpSyncProj[n].threadExecutionWidth==32 && mtpSyncKV[n].threadExecutionWidth==32 &&
                mtpSyncProj[n].maxTotalThreadsPerThreadgroup>=128 &&
                mtpSyncKV[n].maxTotalThreadsPerThreadgroup>=128,"MTP sync pipeline limits");
    }
    require(mtpSyncInput.maxTotalThreadsPerThreadgroup>=256 &&
            mtpSyncNorm.maxTotalThreadsPerThreadgroup>=256,"MTP sync norm limits");
    mtpSyncA=buf(MTP_SYNC_ROWS*6144);mtpSyncBase=buf(MTP_SYNC_ROWS*3072);mtpSyncX=buf(MTP_SYNC_ROWS*3072);
}
static void mtpSyncRun(id<MTLComputeCommandEncoder> enc,id<MTLComputePipelineState> p,
                       const Ref *args,unsigned n,unsigned threads,unsigned rows,unsigned group){
    [enc setComputePipelineState:p];
    for(unsigned j=0;j<n;j++) [enc setBuffer:args[j].b offset:args[j].off atIndex:j];
    [enc dispatchThreads:MTLSizeMake(threads,rows,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
}
static Ref mtpSyncAt(Ref r,size_t bytes){r.off+=bytes;return r;}
// Tiles of 8 rows, then one exact 1..7 tail. Tiles of 16 and 32 were slower.
// enc must be serial: dispatches depend on each other and chunks reuse scratch.
// Fill mtpParams[start..start+count) before committing. Dispatch state is
// clobbered, mtpBody is only read, and no other KV position is written.
static void mtpSyncEncodeAt(id<MTLComputeCommandEncoder> enc,unsigned start,unsigned count,unsigned slot){
    require(slot<=mtpSyncCapacity && count<=mtpSyncCapacity-slot &&
            start<=mtpParamCapacity && count<=mtpParamCapacity-start,"invalid MTP sync range");
    const Step *s=mtpBody.steps;
    while(count){
        unsigned rows=MIN(count,(unsigned)MTP_SYNC_ROWS);
        Ref input=mtpSyncAt(mtpInput,(size_t)slot*3072*4),pos=mtpSyncAt(mtpParams,(size_t)start*8);
        mtpSyncRun(enc,mtpSyncInput,(Ref[]){s[0].args[0],input,s[0].args[2],s[0].args[3],mtpSyncA,pos},6,256,rows,256);
        for(unsigned at=0;at<rows;){
            unsigned n=MIN(rows-at,8u),tiles=(rows-at)/n;
            mtpSyncRun(enc,mtpSyncProj[n],(Ref[]){s[1].args[0],s[1].args[1],mtpSyncAt(mtpSyncA,at*6144*4),
                       mtpSyncAt(mtpSyncBase,at*3072*4)},4,3072*32,tiles,128);
            at+=tiles*n;
        }
        mtpSyncRun(enc,mtpSyncNorm,(Ref[]){mtpSyncBase,s[2].args[1],mtpSyncX},3,256,rows,256);
        for(unsigned at=0;at<rows;){
            unsigned n=MIN(rows-at,8u),tiles=(rows-at)/n;
            mtpSyncRun(enc,mtpSyncKV[n],(Ref[]){s[4].args[1],s[5].args[1],mtpSyncAt(mtpSyncX,at*3072*4),
                       s[6].args[2],mtpSyncAt(pos,at*8)},5,512*32,tiles,128);
            at+=tiles*n;
        }
        start+=rows;slot+=rows;count-=rows;
    }
}
static inline void mtpSyncEncode(id<MTLComputeCommandEncoder> enc,unsigned start,unsigned count){
    mtpSyncEncodeAt(enc,start,count,start);
}
#endif
