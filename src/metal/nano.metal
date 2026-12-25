#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct block_mxfp4 { uchar e; uchar qs[16]; };
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
inline float e8m0_to_fp32(uchar e) { return as_type<float>(e ? uint(e)<<23 : 0x00400000u); }
inline float4 fp4(uint x) {
    // E2M1 -> half scaled by 2^-14; nano_experts compensates in the block scale.
    ushort4 b=ushort4(as_type<uchar4>(x));
    return float4(as_type<half4>(((b&7)<<9)|((b&8)<<12)));
}
inline float4 e2m1_lo4(uint x) { return fp4(x); }
inline float4 e2m1_hi4(uint x) { return fp4(x>>4); }
#include "nano_mxfp4.metal"
#define ID uint i [[thread_position_in_grid]]
#define LANE ushort l [[thread_index_in_simdgroup]]
#define F device float *
#define R device const float *
#define GRID uint2 grid [[thread_position_in_grid]]
// Keep the BF16 trunk in its original mmap. Reuse each weight across eight prompt tokens.
template<uint N>
inline void dense(constant uint *cfg,device const ushort4 *w,device const float4 *x,F y,uint row,ushort l){
    uint k=cfg[0]/4;
    float sums[N]={};
    for(uint j=l;j<k;j+=32){
        float4 v=as_type<float4>(uint4(w[row*k+j])<<16);
        FOR_UNROLL(int t=0;t<int(N);t++) sums[t]+=dot(v,x[t*k+j]);
    }
    FOR_UNROLL(int t=0;t<int(N);t++){
        float out=simd_sum(sums[t]);
        if(!l) y[t*cfg[2]+row]=out;
    }
}
kernel void bf_mv(constant uint *c,device const ushort4 *w,device const float4 *x,F y,ID,LANE){
    dense<1>(c,w,x,y,i/32,l);
}
// Schedule the two narrow GDP projections with the gate, instead of
// launching separate matrix-vector kernels for 24 and 72 outputs.
kernel void ssm_gates(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                      device const ushort4 *wa,F a,device const ushort4 *wb,F b,ID,LANE){
    uint row=i/32;
    if(row<1536) dense<1>(c,w,x,y,row,l);
    else if(row<1560) dense<1>(c,wa,x,a,row-1536,l);
    else dense<1>(c,wb,x,b,row-1560,l);
}
kernel void ssm_verify(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                       device const ushort4 *wa,F a,device const ushort4 *wb,F b,ID,LANE){
    uint row=i/32;
    if(row<1536) dense<4>(c,w,x,y,row,l);
    else if(row<1560) dense<4>(c+3,wa,x,a,row-1536,l);
    else dense<4>(c+6,wb,x,b,row-1560,l);
}
// Lossless 12-bit BF16 tiles: retain the sign and seven mantissa bits;
// encode the exponent relative to the smallest exponent in 128 weights.
// Outlier tiles read the original matrix instead of rounding any value.
kernel void pack_bf(device const ushort4 *w,device uint *low,device ushort *high,device uchar *base,ID,LANE){
    ushort4 bits=w[i],e=(bits>>7)&255;
    ushort lo=simd_min(min(min(e.x,e.y),min(e.z,e.w)));
    ushort hi=simd_max(max(max(e.x,e.y),max(e.z,e.w)));
    if(!l) base[i/32]=hi-lo>15?255:lo;
    low[i]=as_type<uint>(uchar4((bits&127)|((bits>>8)&128)));
    e-=lo;
    high[i]=e.x|(e.y<<4)|(e.z<<8)|(e.w<<12);
}
template<uint N>
inline void packed_dense(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                         device const uint *low,device const ushort *high,device const uchar *base,uint i,ushort l){
    uint row=i/32,k=c[0]/4;
    float s[N]={};
    for(uint j=l;j<k;j+=32){
        uint b=row*k+j;
        ushort start=base[b/32];
        ushort4 bits=ushort4(as_type<uchar4>(low[b]));
        ushort4 e=start+((ushort4(high[b])>>ushort4(0,4,8,12))&15);
        ushort4 v=(bits&127)|((bits&128)<<8)|(e<<7);
        if(start==255) v=w[b];
        float4 val=as_type<float4>(uint4(v)<<16);
        FOR_UNROLL(uint t=0;t<N;t++) s[t]+=dot(val,x[t*k+j]);
    }
    FOR_UNROLL(uint t=0;t<N;t++){
        float out=simd_sum(s[t]);
        if(!l) y[t*c[2]+row]=out;
    }
}
// Independent output rows share one activation load. Unlike packed_pair,
// each accumulator retains the original single-dot loop and stride.
template<uint N,uint Rows>
inline void row12(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                  device const uint *low,device const ushort *high,device const uchar *base,uint i,ushort l){
    uint row=i/32*Rows,k=c[0]/4;
    float sums[N*Rows]={};
    for(uint j=l;j<k;j+=32){
        FOR_UNROLL(uint r=0;r<Rows;r++){
            uint b=(row+r)*k+j;
            ushort start=base[b/32];
            ushort4 bits=as_type<ushort4>(short4(as_type<char4>(low[b])))&0x807f;
            ushort4 e=start+((ushort4(high[b])>>ushort4(0,4,8,12))&15);
            ushort4 v=bits|(e<<7);
            if(start==255) v=w[b];
            float4 val=as_type<float4>(uint4(v)<<16);
            FOR_UNROLL(uint t=0;t<N;t++) sums[r*N+t]+=dot(val,x[t*k+j]);
        }
    }
    FOR_UNROLL(uint r=0;r<Rows;r++) FOR_UNROLL(uint t=0;t<N;t++){
        float out=simd_sum(sums[r*N+t]);
        if(!l) y[t*c[2]+row+r]=out;
    }
}
#define R12(name,N,Rows) kernel void name(constant uint *c,device const ushort4 *w,device const float4 *x,F y, \
     device const uint *low,device const ushort *high,device const uchar *base,ID,LANE){ \
     row12<N,Rows>(c,w,x,y,low,high,base,i,l); }
R12(row12_mv2,1,2)
R12(row12_verify2,4,2)
// Replace the config binding with three contiguous packed planes.
constant uint gate_dims[9]={3072,1536,1536,3072,24,24,3072,72,72};
template<uint N>
inline void packed_gate(device const uint *low,device const ushort4 *w,device const float4 *x,F y,
                        device const ushort4 *wa,F a,device const ushort4 *wb,F b,uint i,ushort l){
    uint row=i/32;
    if(row<1536){
        device const ushort *high=(device const ushort *)(low+1536*768);
        device const uchar *base=(device const uchar *)(high+1536*768);
        packed_dense<N>(gate_dims,w,x,y,low,high,base,i,l);
    }else if(row<1560) dense<N>(gate_dims+3,wa,x,a,row-1536,l);
    else dense<N>(gate_dims+6,wb,x,b,row-1560,l);
}
kernel void packed_gates(device const uint *low,device const ushort4 *w,device const float4 *x,F y,
                         device const ushort4 *wa,F a,device const ushort4 *wb,F b,ID,LANE){
    packed_gate<1>(low,w,x,y,wa,a,wb,b,i,l);
}
kernel void packed_gates4(device const uint *low,device const ushort4 *w,device const float4 *x,F y,
                          device const ushort4 *wa,F a,device const ushort4 *wb,F b,ID,LANE){
    packed_gate<4>(low,w,x,y,wa,a,wb,b,i,l);
}
kernel void packed_mv(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                      device const uint *low,device const ushort *high,device const uchar *base,ID,LANE){
    packed_dense<1>(c,w,x,y,low,high,base,i,l);
}
kernel void packed_verify(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                          device const uint *low,device const ushort *high,device const uchar *base,ID,LANE){
    packed_dense<4>(c,w,x,y,low,high,base,i,l);
}
// Two independent 128-weight loads per iteration; sign extend the low
// byte to restore the BF16 sign, retaining just the seven mantissa bits.
// Keep the original per-lane dot order and raw outlier fallback.
template<uint N>
inline void packed_pair(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                        device const uint *lo,device const ushort *hi,device const uchar *base,uint i,ushort l){
    uint row=i/32,k=c[0]/4;
    float sums[N]={};
    for(uint at=0;at<k;at+=64){
        uint b=row*k+at;
        FOR_UNROLL(uint r=0;r<2;r++){
            uint j=at+l+r*32,index=b+l+32*r;
            ushort start=base[b/32+r];
            ushort4 m=as_type<ushort4>(short4(as_type<char4>(lo[index])))&0x807f;
            ushort4 e=(ushort4(hi[index])>>ushort4(0,4,8,12))&15;
            ushort4 val=m|((e+start)<<7);
            if(start==255) val=w[index];
            float4 v=as_type<float4>(uint4(val)<<16);
            FOR_UNROLL(uint t=0;t<N;t++) sums[t]+=dot(v,x[t*k+j]);
        }
    }
    FOR_UNROLL(uint t=0;t<N;t++){
        float v=simd_sum(sums[t]);
        if(!l) y[t*c[2]+row]=v;
    }
}
kernel void packed_pair_mv(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                           device const uint *lo,device const ushort *hi,device const uchar *base,ID,LANE){
    packed_pair<1>(c,w,x,y,lo,hi,base,i,l);
}
kernel void packed_pair_verify(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                               device const uint *lo,device const ushort *hi,device const uchar *base,ID,LANE){
    packed_pair<4>(c,w,x,y,lo,hi,base,i,l);
}
// The auxiliary int8 index only rejects impossible candidates. Bound the
// residual dot product by ||w-dequant(q)|| * ||x||, with an FP32 guard for
// both reductions. Always sample from the original BF16 dot products.
kernel void head_pack(device const bfloat4 *w,device char4 *q,device float2 *bounds,ID,LANE){
    uint row=i/32,base=row*768;
    float peak=0,norm=0,err=0;
    for(uint j=l;j<768;j+=32){
        float4 v=float4(w[base+j]);
        peak=max(peak,max(max(abs(v.x),abs(v.y)),max(abs(v.z),abs(v.w))));
        norm+=dot(v,v);
    }
    float scale=max(simd_max(peak)/127.f,1e-20f);
    for(uint j=l;j<768;j+=32){
        float4 v=float4(w[base+j]);
        char4 z=char4(rint(v/scale));
        q[base+j]=z;
        v-=scale*float4(z);
        err+=dot(v,v);
    }
    float e=sqrt(simd_sum(err))*1.001f+sqrt(simd_sum(norm))*0.0001f;
    if(!l) bounds[row]=float2(scale,e);
}
kernel void head_screen(device const char4 *q,device const float2 *bounds,
                        device const float4 *x,F z,ID,LANE){
    uint row=i/32;
    float sum=0;
    for(uint j=l;j<768;j+=32) sum+=dot(float4(q[row*768+j]),x[j]);
    sum=simd_sum(sum);
    if(!l) z[row]=sum*bounds[row].x;
}
kernel void head_screen4(device const char4 *q,device const float2 *bounds,
                        device const float4 *x,F z,ID,LANE){
    uint row=i/32;
    float s[4]={};
    for(uint j=l;j<768;j+=32){
        float4 w=float4(q[row*768+j]);
        FOR_UNROLL(uint t=0;t<4;t++) s[t]+=dot(w,x[t*768+j]);
    }
    FOR_UNROLL(uint t=0;t<4;t++){
        float v=simd_sum(s[t]);
        if(!l) z[row+t*262144]=v*bounds[row].x;
    }
}
kernel void head_cut(R z,device const float2 *bounds,R x,R margin,F cut,GRID,LANE){
    uint i=grid.x%256,chunk=grid.x/256;
    x+=grid.y*3072;z+=grid.y*262144;
    threadgroup float tmp[8];
    float sum=0;
    for(uint j=i;j<3072;j+=256) sum+=x[j]*x[j];
    sum=simd_sum(sum);
    if(!l) tmp[i/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm=sqrt(simd_sum(l<8?tmp[l]:0.f))*1.001f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lower=-INFINITY;
    for(uint j=grid.x;j<262144;j+=65536) lower=max(lower,z[j]-norm*bounds[j].y);
    lower=simd_max(lower);
    if(!l) tmp[i/32]=lower;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lower=simd_max(l<8?tmp[l]:-INFINITY);
    if(!i){
        if(!chunk) cut[2*grid.y]=norm;
        cut[8+grid.y*256+chunk]=fma(margin[0],margin[1],lower)-0.0001f;
    }
}
kernel void head_merge(F cut,GRID,LANE){
    threadgroup float tmp[8];
    float z=simd_max(cut[8+grid.y*256+grid.x]);
    if(!l) tmp[grid.x/32]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    z=simd_max(l<8?tmp[l]:-INFINITY);
    if(!grid.x) cut[2*grid.y+1]=z;
}
inline void rescore_head(constant uint *c,device const ushort4 *w,device const float4 *x,F z,
                       device const float2 *bounds,R cut,device uint *ballots,uint2 grid,ushort l){
    uint row=grid.x;
    x+=grid.y*768;z+=grid.y*262144;cut+=grid.y*2;
    bool keep=z[row]+cut[0]*bounds[row].y>=cut[1];
    // Only the CPU's mask-aware single-row sampler may leave rejected
    // logits untouched. Dense consumers still require -INFINITY sentinels.
    if(!ballots && !keep) z[row]=-INFINITY;
    // One SIMD group screens 32 adjacent rows, then cooperates on just
    // the survivors using the same dot products as the full projection.
    uint mask=simd_sum(keep?(1u<<l):0u);
    if(ballots && !l) ballots[grid.y*8192+row/32]=mask;
    while(mask){
        dense<1>(c,w,x,z,(row&~31u)+ctz(mask),l);
        mask&=mask-1;
    }
}
kernel void head_exact(constant uint *c,device const ushort4 *w,device const float4 *x,F z,
                       device const float2 *bounds,R cut,GRID,LANE){
    rescore_head(c,w,x,z,bounds,cut,nullptr,grid,l);
}
kernel void head_mask(constant uint *c,device const ushort4 *w,device const float4 *x,F z,
                      device const float2 *bounds,R cut,device uint *ballots,GRID,LANE){
    rescore_head(c,w,x,z,bounds,cut,ballots,grid,l);
}
kernel void bf_block(constant uint *c,device const ushort4 *w,device const float4 *x,F y,ID,LANE){
    dense<8>(c,w,x,y,i/32,l);
}
kernel void bf_verify(constant uint *c,device const ushort4 *w,device const float4 *x,F y,ID,LANE){
    dense<4>(c,w,x,y,i/32,l);
}
kernel void bf_small(constant uint *c,device const ushort4 *w,device const float4 *x,F y,GRID,LANE){
    dense<32>(c,w,x+grid.y*8*c[0],y+grid.y*32*c[2],grid.x/32,l);
}
// Metal 4 tile for full prompt blocks. The GGUF matrix is already row-major BF16.
kernel void bf_prefill(constant uint *cfg,device bfloat *w,F x,F y,uint2 group [[threadgroup_position_in_grid]]){
    uint tile=group.x;
    x+=group.y*32*cfg[0];
    y+=group.y*32*cfg[2];
    constexpr auto desc=matmul2d_descriptor(32,32,32,false,true,false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> mul;
    using Shape=extents<int32_t,32,32>;
    using W=tensor<device bfloat,Shape,tensor_inline>;
    auto left=mul.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto low=left;
    auto acc=mul.get_destination_cooperative_tensor<decltype(left),W,float>();
    for(ushort j=0;j<acc.get_capacity();j++) acc[j]=0;
    array<int32_t,2> stride={1,int(cfg[0])};
    for(uint k=0;k<cfg[0];k+=32){
        for(ushort i=0;i<left.get_capacity();i+=4){
            auto ix=left.get_multidimensional_index(i);
            float4 v=*(device float4 *)(x+ix[1]*cfg[0]+k+ix[0]);
            bfloat4 hi=bfloat4(v),lo=bfloat4(v-float4(hi));
            for(ushort j=0;j<4;j++){ left[i+j]=hi[j]; low[i+j]=lo[j]; }
        }
        W right(w+tile*32*cfg[0]+k,Shape(),stride);
        mul.run(left,right,acc);
        mul.run(low,right,acc);
    }
    for(ushort j=0;j<acc.get_capacity();j++){
        auto at=acc.get_multidimensional_index(j);
        y[at[1]*cfg[2]+tile*32+at[0]]=acc[j];
    }
}
kernel void embed(device const ushort *w, F s, constant uint2 *params, GRID) {
    uint i=grid.x+3072*grid.y;
    uint2 p=params[grid.y];
    s[3*i]=s[3*i+1]=s[3*i+2]=as_type<float>(uint(w[p.x*3072+grid.x])<<16);
}
// One 256-thread group. Keep all partial sums in registers until the final reduction.
inline float inv_rms(float sum, uint n, uint i, threadgroup float *a) {
    sum=simd_sum(sum);
    if (!(i%32)) a[i/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rsqrt(simd_sum(i%32<8 ? a[i%32] : 0.f)/float(n)+1e-5f);
}
template<bool Mirror>
inline void read_hc_row(R s,R w,R norm,F x,F ring,uint2 grid,threadgroup float *a) {
    uint i=grid.x;
    s+=grid.y*9216; x+=grid.y*3072;
    float v[12],sum=0;
    for(uint j=0;j<12;j++){
        v[j]=dot(packed_float3(s[3*(i+256*j)],s[3*(i+256*j)+1],s[3*(i+256*j)+2]),float3(w[0],w[1],w[2]));
        sum+=v[j]*v[j];
    }
    float r=inv_rms(sum,3072,i,a);
    for(uint j=0;j<12;j++){
        float z=v[j]*r*norm[i+256*j];
        x[i+256*j]=z;
        if(Mirror) ring[i+256*j]=z;
    }
}
kernel void read_hc(R s,R w,R norm,F x,GRID) {
    threadgroup float a[8];
    read_hc_row<false>(s,w,norm,x,x,grid,a);
}
kernel void write_hc(F s,R m,R w,R x,R extra,GRID) {
    uint i=grid.x+3072*grid.y;
    float3 v=float3(s[3*i],s[3*i+1],s[3*i+2]);
    for(uint j=0;j<3;j++)
        s[3*i+j]=dot(v,float3(m[3*j],m[3*j+1],m[3*j+2]))+w[j]*(x[i]+extra[i]);
}
kernel void conv(F x,R w,F history,constant uint2 &p,ID) {
    device float *prev=history+(p.y&7)*50688;
    history+=((p.y+1)&7)*50688;
    // Absolute position zero starts a request. Slot zero at wrap is live.
    float4 v=float4(p.y?float3(prev[3*i],prev[3*i+1],prev[3*i+2]):float3(0),x[i]);
    history[3*i]=v.y; history[3*i+1]=v.z; history[3*i+2]=v.w;
    float z=dot(v,((device const float4 *)w)[i]);
    x[i]=z/(1+exp(-z));
}
kernel void conv_block(F x,R w,F history,constant uint2 *p,ID){
    device float *src=history+(p[0].y&7)*50688+3*i;
    float3 prev=p[0].y?float3(src[0],src[1],src[2]):float3(0);
    float4 coeff=((device const float4 *)w)[i];
    for(uint t=0;t<p[MAX_BATCH].x;t++){
        if(p[MAX_BATCH].y==2 && t>1 && p[16+t].x!=t-1){
            device float *parent=history+((p[0].y+p[16+t].x+1)&7)*50688+3*i;
            prev=float3(parent[0],parent[1],parent[2]);
        }
        float4 v=float4(prev,x[t*16896+i]);
        prev=v.yzw;
        float z=dot(v,coeff);
        x[t*16896+i]=z/(1+exp(-z));
        if(p[MAX_BATCH].y || t+1==p[MAX_BATCH].x){
            device float *slot=history+((p[0].y+t+1)&7)*50688+3*i;
            slot[0]=prev.x;slot[1]=prev.y;slot[2]=prev.z;
        }
    }
}
// One SIMD group per value channel; only the first of three updates decays state.
inline float4 update_state(device const float4 *x,R alpha,R beta,R dt,R A,float4 s,F y,uint i,ushort l) {
    uint row=i/32,h=row/64;
    float z=alpha[h]+dt[h];
    s*=exp(A[h]*(max(z,0.f)+log(1+exp(-abs(z)))));
    for(uint j=0;j<3;j++){
        uint t=j*24+h;
        float4 k=x[(24+t)*32+l];
        k*=rsqrt(simd_sum(dot(k,k))+1e-6f);
        float v=((R)x)[12288+j*1536+row];
        s+=k*((v-simd_sum(dot(s,k)))/(1+exp(-beta[t])));
    }
    float4 q=x[h*32+l];
    float out=simd_sum(dot(q,s))*rsqrt(128.f*(simd_sum(dot(q,q))+1e-6f));
    if(!l) y[row]=out;
    return s;
}
kernel void gdp(device const float4 *x,R alpha,R beta,R dt,R A,device float4 *state,F y,constant uint2 &p,ID,LANE){
    float4 s=p.y?state[i+(p.y&7)*49152]:float4(0);
    state[i+((p.y+1)&7)*49152]=update_state(x,alpha,beta,dt,A,s,y,i,l);
}
kernel void gdp_block(device const float4 *x,R alpha,R beta,R dt,R A,device float4 *state,F y,constant uint2 *p,ID,LANE){
    uint at=i+(p[0].y&7)*49152;
    float4 s=p[0].y?state[at]:float4(0);
    for(uint t=0;t<p[MAX_BATCH].x;t++){
        if(p[MAX_BATCH].y==2 && t>1 && p[16+t].x!=t-1)
            s=state[i+((p[0].y+p[16+t].x+1)&7)*49152];
        s=update_state(x+4224*t,alpha+24*t,beta+72*t,dt,A,s,y+1536*t,i,l);
        if(p[MAX_BATCH].y || t+1==p[MAX_BATCH].x) state[i+((p[0].y+t+1)&7)*49152]=s;
    }
}
kernel void gate_norm(F y,R g,R w,GRID,LANE) {
    uint i=grid.x;
    y+=grid.y*1536; g+=grid.y*1536;
    uint j=(i/32)*64+l;
    float2 a=float2(g[j],g[j+32]);
    float2 v=float2(y[j],y[j+32])*a/(1+exp(-a));
    v*=rsqrt(simd_sum(dot(v,v))/64.f+1e-5f);
    y[j]=v.x*w[j]; y[j+32]=v.y*w[j+32];
}
kernel void cache_kv(R k,R v,device half *kv,constant uint2 *params,GRID) {
    uint i=grid.x;
    uint2 p=params[grid.y];
    k+=grid.y*16896; v+=grid.y*16896;
    kv[p.y*512+i]=k[i]; kv[p.y*512+256+i]=v[i];
}
inline float reduce_sum(float x,uint i,uint count,threadgroup float *tmp){
    float sum=simd_sum(x);
    if(!(i%32)) tmp[i/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=simd_sum(i%32<count?tmp[i%32]:0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}
kernel void index_key(R x,R w,R bias,device half *keys,constant uint2 *p,GRID){
    threadgroup float tmp[4];
    uint i=grid.x;
    float v=x[grid.y*128+i];
    v-=reduce_sum(v,i,4,tmp)/128.f;
    v*=rsqrt(reduce_sum(v*v,i,4,tmp)/128.f+1e-6f);
    keys[p[grid.y].y*128+i]=half(v*w[i]+bias[i]);
}
kernel void index_query(R x,R w,R bias,F y,GRID){
    threadgroup float tmp[8];
    uint i=grid.x;
    x+=grid.y*3072; y+=grid.y*3072;
    float sum=0;
    for(uint j=i;j<3072;j+=256) sum+=x[j];
    float mean=reduce_sum(sum,i,8,tmp)/3072.f;
    sum=0;
    for(uint j=i;j<3072;j+=256){ float v=x[j]-mean; sum+=v*v; }
    float scale=rsqrt(reduce_sum(sum,i,8,tmp)/3072.f+1e-6f);
    for(uint j=i;j<3072;j+=256) y[j]=(x[j]-mean)*scale*w[j]+bias[j];
}
kernel void index_weights(device const float4 *x,device const float4 *w,F y,GRID,LANE){
    uint h=grid.x/32;
    float s=0;
    for(uint j=l;j<768;j+=32) s+=dot(x[grid.y*768+j],w[h*768+j]);
    s=simd_sum(s);
    if(!l) y[grid.y*4+h]=s*rsqrt(512.f);
}
// A tree occupies consecutive physical slots. The indexer and attention see
// only ancestors in chronological order, including when crossing top-2048.
inline uint causalEnd(constant uint2 *p,uint row){
    return p[MAX_BATCH].y==2?p[0].y+p[16+row].y:p[row].y;
}
inline uint physicalKey(constant uint2 *p,uint row,uint j){
    if(p[MAX_BATCH].y!=2 || j<p[0].y) return j;
    return p[0].y+((p[20+row].x>>(2*(j-p[0].y)))&3);
}
kernel void index_score(device const float4 *q,device const half4 *keys,R weights,
                        device uint *scores,constant uint2 *p,GRID,LANE){
    uint j=grid.x/32,t=grid.y;
    if(j>causalEnd(p,t)) return;
    float4 key=float4(keys[physicalKey(p,t,j)*32+l]);
    float s=0;
    for(uint h=0;h<4;h++)
        s+=max(0.f,simd_sum(dot(key,q[t*128+h*32+l])))*weights[t*4+h];
    // Sortable unsigned keys preserve ordering across negative scores.
    uint bits=as_type<uint>(s);
    if(!l) scores[t*65536+j]=bits^((bits>>31)?0xffffffffu:0x80000000u);
}
// Radix-select the exact 2048th largest score, including deterministic ties.
kernel void index_top(device const uint *scores,device uint *indices,constant uint2 *p,GRID){
    uint i=grid.x,t=grid.y,n=causalEnd(p,t)+1;
    if(n<=2048) return;
    scores+=t*65536; indices+=t*2048;
    threadgroup atomic_uint hist[256];
    threadgroup uint cutoff,rank;
    if(!i){ cutoff=0; rank=2048; }
    uint mask=0;
    for(int shift=24;shift>=0;shift-=8){
        atomic_store_explicit(hist+i,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint prefix=cutoff;
        for(uint j=i;j<n;j+=256){
            uint v=scores[j];
            if((v&mask)==prefix) atomic_fetch_add_explicit(hist+((v>>shift)&255),1,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!i) for(int b=255;b>=0;b--){
            uint count=atomic_load_explicit(hist+b,memory_order_relaxed);
            if(rank<=count){ cutoff|=uint(b)<<shift; break; }
            rank-=count;
        }
        mask|=255u<<shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Stable compaction in position order keeps attention reductions reproducible.
    threadgroup uint offset,eq;
    threadgroup uint2 groups[8];
    if(!i){ offset=0; eq=0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint base=0;base<n;base+=256){
        uint j=base+i;
        uint2 hit=uint2(j<n && scores[j]>cutoff,j<n && scores[j]==cutoff);
        uint2 before=simd_prefix_exclusive_sum(hit);
        if(i%32==31) groups[i/32]=before+hit;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint b=0;b<i/32;b++) before+=groups[b];
        uint ties=eq+before.y;
        if(hit.x || (hit.y && ties<rank))
            indices[offset+before.x+min(ties,rank)]=j;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(i==255){ offset+=before.x+hit.x; eq+=before.y+hit.y; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// A single query otherwise exposes just 16 workgroups and a serial 2048-value
// accumulation. Stripe each head across 32 SIMD groups, then merge their
// unnormalized values using the global softmax maximum.
kernel void mqa_part(device const float4 *q,device const half4 *kv,device float4 *part,constant uint2 *params,
                     device const uint *indices,GRID,LANE){
    uint g=grid.x/32,h=g/32,n=causalEnd(params,grid.y)+1;
    q+=grid.y*4224;indices+=grid.y*2048;part+=grid.y*16*32*65;
    uint b=h*64+l;
    float4 a=0,v=0;
    float peak=-INFINITY,sum=0;
    float4 q0=q[b],q1=q[b+32];
    for(uint j=g%32;j<min(n,2048u);j+=32){
        uint t=physicalKey(params,grid.y,n<=2048?j:indices[j])*128+l;
        float score=simd_sum(dot(q0,float4(kv[t]))+dot(q1,float4(kv[t+32])))/16.f;
        float next=max(peak,score),scale=exp(peak-next),w=exp(score-next);
        a=fma(w,float4(kv[t+64]),a*scale);
        v=fma(w,float4(kv[t+96]),v*scale);
        sum=fma(sum,scale,w);
        peak=next;
    }
    part[g*65+l]=a;
    part[g*65+l+32]=v;
    if(!l) part[g*65+64]=float4(peak,sum,0,0);
}
kernel void mqa_join(device const float4 *part,device float4 *out,GRID,LANE){
    uint i=grid.x;
    out+=grid.y*1024;part+=grid.y*16*32*65;
    uint h=i/256,c=i%256;
    part+=h*32*65;
    float2 local=part[l*65+64].xy;
    float peak=simd_max(local.x);
    float w=exp(local.x-peak);
    float total=simd_sum(local.y*w),v=0;
    FOR_UNROLL(uint j=0;j<32;j++) v+=simd_broadcast(w,ushort(j))*((R)part)[j*260+c];
    ((F)out)[i]=v/total;
}
kernel void mqa(device const float4 *q,device const half4 *kv,device float4 *y,constant uint2 *params,
                device const uint *indices,
                uint2 group [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]],LANE) {
    uint h=group.x;
    uint2 p=params[group.y];
    indices+=group.y*2048;
    uint count=min(p.y+1,2048u);
    q+=group.y*4224; y+=group.y*1024;
    threadgroup float scores[2048],tmp[8];
    uint b=h*64+l;
    float peak=-INFINITY;
    for(uint j=i/32;j<count;j+=8){
        uint t=(p.y<2048?j:indices[j])*128+l;
        float score=simd_sum(dot(q[b],float4(kv[t]))+dot(q[b+32],float4(kv[t+32])))/16.f;
        if(!l) scores[j]=score;
        peak=max(peak,score);
    }
    if(!l) tmp[i/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=simd_max(l<8?tmp[l]:-INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum=0;
    for(uint j=i;j<count;j+=256){
        scores[j]=exp(scores[j]-peak);
        sum+=scores[j];
    }
    sum=simd_sum(sum);
    if(!l) tmp[i/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=simd_sum(l<8?tmp[l]:0.f);
    float v=0;
    // Issue independent KV loads ahead of the serial accumulation.
    #pragma unroll 8
    for(uint j=0;j<count;j++) v+=scores[j]*float(((device const half *)kv)[(p.y<2048?j:indices[j])*512+256+i]);
    ((F)y)[h*256+i]=v/total;
}
kernel void activate(F x,GRID,uint2 size [[threads_per_grid]]) {
    uint i=grid.x+size.x*grid.y;
    float v=max(0.f,16*tanh(x[i]/16.f)); x[i]=v*v;
}
kernel void router(device const float4 *w,device const float4 *x,F prob,GRID,LANE) {
    uint i=grid.x;
    x+=grid.y*768; prob+=grid.y*512;
    float v=0;
    for(uint j=l;j<768;j+=32) v+=dot(w[(i/32)*768+j],x[j]);
    v=simd_sum(v);
    if(!l) prob[i/32]=1/(1+exp(-v));
}
kernel void router16(device const ushort4 *w,device const float4 *x,F prob,GRID,LANE){
    uint row=grid.x/32;
    float v=0;
    for(uint j=l;j<768;j+=32){
        float4 a=as_type<float4>(uint4(w[row*768+j])<<16);
        v+=dot(a,x[grid.y*768+j]);
    }
    v=simd_sum(v);
    if(!l) prob[grid.y*512+row]=1/(1+exp(-v));
}
// One SIMD group per expert and group of verifier tokens. Keep each
// token's dot chain and reduction in the same order as router16.
template<uint N>
inline void router_batch(device const ushort4 *w,device const float4 *x,F prob,uint i,ushort l){
    uint row=(i/32)%512,first=(i/32/512)*N;
    float sums[N]={};
    for(uint j=l;j<768;j+=32){
        float4 a=as_type<float4>(uint4(w[row*768+j])<<16);
        FOR_UNROLL(uint t=0;t<N;t++) sums[t]+=dot(a,x[(first+t)*768+j]);
    }
    FOR_UNROLL(uint t=0;t<N;t++){
        float v=simd_sum(sums[t]);
        if(!l) prob[(first+t)*512+row]=1/(1+exp(-v));
    }
}
kernel void router16_pair(device const ushort4 *w,device const float4 *x,F prob,ID,LANE){
    router_batch<2>(w,x,prob,i,l);
}
kernel void router16_quad(device const ushort4 *w,device const float4 *x,F prob,ID,LANE){
    router_batch<4>(w,x,prob,i,l);
}
struct Picks { uint ids[10]; float weights[10]; };
kernel void trace_up(R x,device const uint *p,F y,device uint *routes,ID){
    y[i]=x[i];
    if(i<80) routes[i]=p[i];
}
// Group by expert once per layer. Both projections share the same route map;
// each output is scattered to its original (token, top-10 rank) slot.
struct RouteMap {
    uint count;
    uint slots[MAX_BATCH*10];
    uint4 tile[512+MAX_BATCH*10/16];
};
kernel void route_map(device const Picks *p,device RouteMap *map,constant uint2 *params,ID){
    threadgroup atomic_uint bins[512],tiles;
    threadgroup uint totals[16];
    uint n=params[MAX_BATCH].x*10;
    atomic_store_explicit(bins+i,0,memory_order_relaxed);
    if(!i) atomic_store_explicit(&tiles,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=i;j<n;j+=512)
        atomic_fetch_add_explicit(bins+p[j/10].ids[j%10],1,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count=atomic_load_explicit(bins+i,memory_order_relaxed);
    uint offset=simd_prefix_exclusive_sum(count);
    if(i%32==31) totals[i/32]=offset+count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<i/32;j++) offset+=totals[j];
    atomic_store_explicit(bins+i,offset,memory_order_relaxed);
    if(count){
        uint first=atomic_fetch_add_explicit(&tiles,(count+15)/16,memory_order_relaxed);
        for(uint j=0;j<count;j+=16) map->tile[first+j/16]=uint4(i,offset+j,min(16u,count-j),0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!i) map->count=atomic_load_explicit(&tiles,memory_order_relaxed);
    for(uint j=i;j<n;j+=512){
        uint at=atomic_fetch_add_explicit(bins+p[j/10].ids[j%10],1,memory_order_relaxed);
        map->slots[at]=j;
    }
}
// A SIMD group shares 16 routed inputs across one 32-channel GGUF tile
// or two adjacent 32-channel tiles from the transposed down projection.
template<uint K,uint N,bool transposed=false>
inline void expert_tile(device const block_mxfp4 *w,R x,F y,device const RouteMap *map,uint2 g,
                        device const uchar *scales=nullptr){
    if(g.y>=map->count) return;
    uint4 tile=map->tile[g.y];
    device const uint *slots=map->slots+tile.y;
    if(!transposed) w+=(tile.x*N+g.x*32)*(K/32);
    constexpr uint channels=transposed?64:32;
    constexpr auto desc=matmul2d_descriptor(16,32,32,false,!transposed,false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> mul;
    auto a=mul.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto low=a;
    auto b=mul.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto c=mul.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    for(ushort i=0;i<c.get_capacity();i++) c[i]=0;
    auto other=c;
    for(uint k=0;k<K;k+=32){
        for(ushort i=0;i<a.get_capacity();i+=4){
            auto ix=a.get_multidimensional_index(i);
            uint e=slots[min(uint(ix[1]),tile.z-1)];
            float4 v=*(device const float4 *)(x+(K==768?e/10:e)*K+k+ix[0]);
            bfloat4 hi=bfloat4(v),lo=bfloat4(v-float4(hi));
            for(ushort j=0;j<4;j++){ a[i+j]=hi[j]; low[i+j]=lo[j]; }
        }
        if(transposed){
            // K x N instead of N x K: each cooperative register holds
            // four adjacent output channels from the same input column.
            uint base=(tile.x*(K/32)+k/32)*N;
            FOR_UNROLL(uint side=0;side<2;side++){
                FOR_UNROLL(ushort i=0;i<32;i+=4){
                    auto ix=b.get_multidimensional_index(i);
                    uint row=g.x*channels+ix[0]+side*32;
                    uint off=base*8+(row/128)*1024+ix[1]*32+(row%128)/4;
                    uint bits=((device const ushort *)w)[off];
                    bits=(bits|(bits<<8))&0x00ff00ff;
                    bits=(bits|(bits<<4))&0x0f0f0f0f;
                    uint4 e=uint4(((device const uchar4 *)scales)[(base+row)/4]);
                    float4 scale=as_type<float4>(select(e<<23,uint4(0x00400000u),e==0));
                    bfloat4 v=bfloat4(fp4(bits)*(scale*16384.f));
                    for(ushort j=0;j<4;j++) b[i+j]=v[j];
                }
                if(!side){
                    mul.run(a,b,other);
                    mul.run(low,b,other);
                }
            }
        }else for(ushort i=0;i<16;i+=4){
            auto ix=b.get_multidimensional_index(i);
            device const block_mxfp4 &blk=w[ix[1]*(K/32)+k/32];
            device const uchar *q=blk.qs+ix[0];
            uint bits=as_type<uint>(uchar4(q[0],q[1],q[2],q[3]));
            float scale=e8m0_to_fp32(blk.e)*16384.f;
            bfloat4 lo=bfloat4(fp4(bits)*scale),hi=bfloat4(fp4(bits>>4)*scale);
            for(ushort j=0;j<4;j++){ b[i+j]=lo[j]; b[i+j+16]=hi[j]; }
        }
        mul.run(a,b,c);
        mul.run(low,b,c);
    }
    for(ushort i=0;i<c.get_capacity();i++){
        auto ix=c.get_multidimensional_index(i);
        if(uint(ix[1])>=tile.z) continue;
        float v=c[i];
        if(K==768){ v=max(0.f,16.f*tanh(v/16.f)); v*=v; }
        uint dst=slots[ix[1]]*N+g.x*channels+ix[0];
        if(transposed) y[dst]=other[i];
        y[dst+(transposed?32:0)]=v;
    }
}
kernel void tiled_up(device const block_mxfp4 *w,R x,F y,device const RouteMap *map,
                     uint2 g [[threadgroup_position_in_grid]]){ expert_tile<768,4096>(w,x,y,map,g); }
kernel void tiled_down(device const block_mxfp4 *w,R x,F y,device const RouteMap *map,
                       uint2 g [[threadgroup_position_in_grid]]){ expert_tile<4096,768>(w,x,y,map,g); }
kernel void group_routes(device const Picks *p,device uint *order,ID,uint n [[threads_per_grid]]) {
    threadgroup uint keys[320];
    uint key=(p[i/10].ids[i%10]<<10)|i;
    keys[i]=key;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank=0;
    for(uint j=0;j<n;j++) rank+=keys[j]<key;
    order[rank]=i;
}
// Group both occurrences of a shared expert into adjacent threadgroups.
kernel void pair_routes(device const Picks *p,device uint *order,ID){
    threadgroup uint keys[40];
    uint id=p[i/10].ids[i%10],key=id*64+i;
    keys[i]=key;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank=0,before=0,next=40;
    for(uint j=0;j<40;j++){
        rank+=keys[j]<key;
        if(keys[j]/64==id){
            before+=j<i;
            if(j>i) next=min(next,j);
        }
    }
    order[rank]=i;
    order[80+rank]=(before&1)?41:next;
}
kernel void paired_up(device const block_mxfp4 *w,device const float4 *x,F y,device const Picks *p,
                       device const uint *order,ID,LANE){
    uint row=i/32*4,slot=row/4096,e=order[slot],second=order[80+slot];
    if(second==41) return;
    w+=(p[e/10].ids[e%10]*4096+row%4096)*24;
    y+=row%4096;
    if(second==40) nano_experts<24,4>(w,x+(e/10)*192,y+e*4096,l,true);
    else nano_experts<24,4,true>(w,x+(e/10)*192,y+e*4096,l,true,x+(second/10)*192,y+second*4096);
}
kernel void grouped_up(device const block_mxfp4 *w,device const float4 *x,F y,device const Picks *p,
                       device const uint *order,ID,LANE) {
    uint row=i/32*4, e=order[row/4096];
    nano_experts<24,4>(w+(p[e/10].ids[e%10]*4096+row%4096)*24,x+(e/10)*192,y+e*4096+row%4096,l,true);
}
// Decode two E2M1 codes per integer instruction into the two halves of
// a uint. The 17-byte GGUF block requires byte-aligned loads.
inline float4 byte_pairs(uint a,uint b){
    half2 u=as_type<half2>(a),v=as_type<half2>(b);
    return float4(u.x,v.x,u.y,v.y);
}
inline float4 byte_lo(uint w){
    return byte_pairs(((w<<9)&0x0e000e00u)|((w<<12)&0x80008000u),
                      ((w<<1)&0x0e000e00u)|((w<<4)&0x80008000u));
}
inline float4 byte_hi(uint w){
    return byte_pairs(((w<<5)&0x0e000e00u)|((w<<8)&0x80008000u),
                      ((w>>3)&0x0e000e00u)|(w&0x80008000u));
}
inline float word_dot(float4 x,float4 w){
#pragma METAL fp math_mode(safe)
    return fma(x.w,w.w,fma(x.z,w.z,fma(x.y,w.y,x.x*w.x)));
}
inline float byte_block(device const uchar *w,thread const float4 *x){
#pragma METAL fp math_mode(safe)
    device const packed_uchar4 *p=(device const packed_uchar4 *)(w+1);
    uint4 bits=uint4(as_type<uint>(uchar4(p[0])),as_type<uint>(uchar4(p[1])),
                     as_type<uint>(uchar4(p[2])),as_type<uint>(uchar4(p[3])));
    float scale=e8m0_to_fp32(w[0])*16384.f;
    float s=word_dot(x[0],byte_lo(bits.x));
    s+=word_dot(x[1],byte_lo(bits.y));
    s+=word_dot(x[4],byte_hi(bits.x));
    s+=word_dot(x[2],byte_lo(bits.z));
    s+=word_dot(x[5],byte_hi(bits.y));
    s+=word_dot(x[3],byte_lo(bits.w));
    s+=word_dot(x[6],byte_hi(bits.z));
    s+=word_dot(x[7],byte_hi(bits.w));
    return s*scale;
}
inline void byte_up(device const uchar *w,device const float4 *x,F y,device const Picks *p,uint e,uint row,ushort l){
    uint at=(p[e/10].ids[e%10]*4096+row)*24+l;
    float s[4]={};
    if(l<24){
        float4 in[8];
        FOR_UNROLL(uint j=0;j<8;j++) in[j]=x[(e/10)*192+l*8+j];
        FOR_UNROLL(uint j=0;j<4;j++) s[j]=byte_block(w+(at+j*24)*17,in);
    }
    FOR_UNROLL(uint j=0;j<4;j++){
        float v=simd_sum(s[j]);
        if(!l){
            v=max(0.f,tanh(v*.0625f)*16.f);
            y[e*4096+row+j]=v*v;
        }
    }
}
kernel void byte_up_single(device const uchar *w,device const float4 *x,F y,device const Picks *p,ID,LANE){
    uint row=i/32*4;
    byte_up(w,x,y,p,row/4096,row%4096,l);
}
kernel void byte_up_group(device const uchar *w,device const float4 *x,F y,device const Picks *p,
                          device const uint *order,ID,LANE){
    uint row=i/32*4;
    byte_up(w,x,y,p,order[row/4096],row%4096,l);
}
kernel void grouped_down(device const block_mxfp4 *w,device const float4 *x,F y,device const Picks *p,
                         device const uint *order,ID,LANE) {
    uint row=i/32*4, e=order[row/768];
    nano_experts<128,4>(w+(p[e/10].ids[e%10]*768+row%768)*128,x+e*1024,y+e*768+row%768,l,false);
}
kernel void select10(R prob,R bias,device Picks *p,GRID,LANE) {
    prob+=grid.y*512; p+=grid.y;
    float scores[16],total=0;
    for(uint j=0;j<16;j++) scores[j]=prob[j*32+l]+bias[j*32+l];
    for(uint k=0;k<10;k++){
        float best=-INFINITY; uint idx=0;
        for(uint j=0;j<16;j++) if(scores[j]>best){ best=scores[j];idx=j; }
        float top=simd_max(best);
        uint winner=simd_min(best==top ? idx*32+l : 512u);
        if(l==winner%32) scores[idx]=-INFINITY;
        total+=prob[winner];
        if(!l){ p->ids[k]=winner; p->weights[k]=prob[winner]; }
    }
    if(!l) for(uint k=0;k<10;k++) p->weights[k]*=3.16f/max(total,1e-8f);
}
kernel void expert_up(device const block_mxfp4 *w,device const float4 *x,F y,device const Picks *p,ID,LANE) {
    uint row=i/32*4, e=row/4096;
    nano_experts<24,4>(w+(p->ids[e]*4096+row%4096)*24,x,y+row,l,true);
}
kernel void expert_down(device const block_mxfp4 *w,device const float4 *x,F y,device const Picks *p,ID,LANE) {
    uint row=i/32*4,e=row/768;
    nano_experts<128,4>(w+(p->ids[e]*768+row%768)*128,x+e*1024,y+row,l,false);
}
template<uint K>
inline void reduce_experts(R y,device const Picks *p,R norm,F x,uint2 grid,threadgroup float *a) {
    uint i=grid.x;
    y+=grid.y*7680; p+=grid.y; x+=grid.y*768;
    float v[3]={},sum=0;
    for(uint j=0;j<3;j++){
        for(uint k=0;k<K;k++) v[j]+=y[k*768+i+j*256]*p->weights[k];
        sum+=v[j]*v[j];
    }
    float r=inv_rms(sum,768,i,a);
    for(uint j=0;j<3;j++) x[i+j*256]=v[j]*r*norm[i+j*256];
}
kernel void reduce10(R y,device const Picks *p,R norm,F x,GRID) {
    threadgroup float a[8];
    reduce_experts<10>(y,p,norm,x,grid,a);
}
