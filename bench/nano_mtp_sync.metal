// Batched MTP KV catch-up. Append after nano.metal and nano_mtp.metal.
// Row t: hidden[t], params[t]=(token at t+1, KV position). Same arithmetic
// as mtp_input, bf_mv, mtp_norm, bf_mv K/V, cache_kv; Q is never formed.
kernel void mtp_sync_input(device const bfloat *emb,R hidden,R en,R hn,F x,constant uint2 *p,GRID){
    uint i=grid.x,token=p[grid.y].x;
    hidden+=grid.y*3072;x+=grid.y*6144;
    float e[12],h[12],se=0,sh=0;
    for(uint j=0;j<12;j++){
        uint t=i+j*256;
        e[j]=float(emb[token*3072+t]);h[j]=hidden[t];
        se+=e[j]*e[j];sh+=h[j]*h[j];
    }
    threadgroup float a[8],b[8];
    float re=inv_rms(se,3072,i,a),rh=inv_rms(sh,3072,i,b);
    for(uint j=0;j<12;j++){
        uint t=i+j*256;
        x[t]=e[j]*re*en[t];x[3072+t]=h[j]*rh*hn[t];
    }
}
kernel void mtp_sync_norm(R x,R w,F y,GRID){
    uint i=grid.x;
    x+=grid.y*3072;y+=grid.y*3072;
    float sum=0;
    for(uint t=i;t<3072;t+=256) sum+=x[t]*x[t];
    threadgroup float a[8];
    float r=inv_rms(sum,3072,i,a);
    for(uint t=i;t<3072;t+=256) y[t]=x[t]*r*w[t];
}
// One simdgroup per matrix row and tile of N tokens: each weight is loaded
// once for all N. The dot order is that of dense<1>.
template<uint N>
kernel void mtp_sync_proj(constant uint *c,device const ushort4 *w,device const float4 *x,F y,GRID,LANE){
    dense<N>(c,w,x+grid.y*N*(c[0]/4),y+grid.y*N*c[2],grid.x/32,l);
}
// Matrix rows 0..255 are K, 256..511 are V, as in the 512-half KV record.
template<uint N>
kernel void mtp_sync_kv(device const ushort4 *wk,device const ushort4 *wv,device const float4 *x,
                        device half *kv,constant uint2 *p,GRID,LANE){
    uint row=grid.x/32;
    device const ushort4 *w=row<256?wk+row*768:wv+(row-256)*768;
    x+=grid.y*N*768;p+=grid.y*N;
    float sums[N]={};
    for(uint j=l;j<768;j+=32){
        float4 v=as_type<float4>(uint4(w[j])<<16);
        FOR_UNROLL(int t=0;t<int(N);t++) sums[t]+=dot(v,x[t*768+j]);
    }
    FOR_UNROLL(int t=0;t<int(N);t++){
        float out=simd_sum(sums[t]);
        if(!l) kv[p[t].y*512+row]=half(out);
    }
}
#define MTP_SYNC(N) \
template [[host_name("mtp_sync_proj" #N)]] kernel void mtp_sync_proj<N>(constant uint *,device const ushort4 *, \
    device const float4 *,F,GRID,LANE); \
template [[host_name("mtp_sync_kv" #N)]] kernel void mtp_sync_kv<N>(device const ushort4 *,device const ushort4 *, \
    device const float4 *,device half *,constant uint2 *,GRID,LANE);
MTP_SYNC(1) MTP_SYNC(2) MTP_SYNC(3) MTP_SYNC(4)
MTP_SYNC(5) MTP_SYNC(6) MTP_SYNC(7) MTP_SYNC(8)
#undef MTP_SYNC
