// MTP index keys for 1..128 rows: indexer.attn_k, then the target's index_key.
// Include after nano_mtp_sync.inc; both kernels already exist, so there is no
// companion .metal file. nano_mtp_sync.metal must be compiled in.
#ifndef NANO_MTP_INDEX_INC
#define NANO_MTP_INDEX_INC
static id<MTLComputePipelineState> mtpIndexProj[9],mtpIndexKey;
static Ref mtpIndexCfg,mtpIndexW,mtpIndexNorm,mtpIndexBias,mtpIndexKeys,mtpIndexY;
// projection BF16 [3072,128], norm and bias FP32 [128], keys half [CTX,128].
static void mtpIndexBuild(Ref projection,Ref norm,Ref bias,Ref keys){
    require(projection.b && norm.b && bias.b && keys.b && keys.off<=keys.b.length &&
            keys.b.length-keys.off>=(size_t)CTX*256,"invalid MTP index buffers");
    mtpIndexW=projection;mtpIndexNorm=norm;mtpIndexBias=bias;mtpIndexKeys=keys;
    mtpIndexCfg=buf(3);mtpIndexY=buf(MTP_SYNC_ROWS*128);
    memcpy(mtpIndexCfg.b.contents,(unsigned[]){3072,128,128},12);
    for(unsigned n=1;n<=8;n++) mtpIndexProj[n]=pipelineFor([NSString stringWithFormat:@"mtp_sync_proj%u",n]);
    mtpIndexKey=pipelineFor(@"index_key");
}
// x: contiguous FP32 rows [rows,3072] after attn_norm. pos: uint2 per row,
// .y is the absolute position (<CTX), .x is ignored. enc must be serial.
static void mtpIndexEncode(id<MTLComputeCommandEncoder> enc,Ref x,Ref pos,unsigned rows){
    require(rows && rows<=MTP_SYNC_ROWS && mtpIndexKey,"invalid MTP index range");
    for(unsigned at=0;at<rows;){
        unsigned n=MIN(rows-at,8u),tiles=(rows-at)/n;
        mtpSyncRun(enc,mtpIndexProj[n],(Ref[]){mtpIndexCfg,mtpIndexW,mtpSyncAt(x,at*3072*4),
                   mtpSyncAt(mtpIndexY,at*128*4)},4,128*32,tiles,128);
        at+=tiles*n;
    }
    mtpSyncRun(enc,mtpIndexKey,(Ref[]){mtpIndexY,mtpIndexNorm,mtpIndexBias,mtpIndexKeys,pos},5,128,rows,128);
}
#endif
