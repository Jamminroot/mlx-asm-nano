// Prompt attention with the arithmetic of mqa_part + mqa_join. Append after
// nano.metal. 32 stripes of one head share a 1024-thread group, so partials
// never reach device memory. N adjacent rows share each KV load.
struct StripeState { float4 q0,q1,a,v; float peak,sum; };
// Fast math may contract a*scale+w*v either way, and the choice changed with N.
// Keep the same explicit contraction as mqa_part.
inline void stripe_add(thread StripeState &s,float4 k0,float4 k1,float4 v0,float4 v1){
    float score=simd_sum(dot(s.q0,k0)+dot(s.q1,k1))/16.f;
    float next=max(s.peak,score),scale=exp(s.peak-next),w=exp(score-next);
    s.a=fma(w,v0,s.a*scale);
    s.v=fma(w,v1,s.v*scale);
    s.sum=fma(s.sum,scale,w);
    s.peak=next;
}
inline float4 stripe_join(threadgroup const float4 *part,threadgroup const float2 *stats,ushort l){
    float2 local=stats[l];
    float peak=simd_max(local.x);
    float w=exp(local.x-peak);
    float total=simd_sum(local.y*w);
    float4 v=0;
    FOR_UNROLL(uint j=0;j<32;j++) v+=simd_broadcast(w,ushort(j))*part[j*32+l];
    return v/total;
}
// Bindings match mqa. Rows of a tile must have increasing positions. N>1 needs
// every position <2048; N=1 also reads the sparse index like mqa does.
template<uint N>
kernel void mqa_exact(device const float4 *q,device const half4 *kv,device float4 *y,constant uint2 *params,
                      device const uint *indices,
                      uint2 group [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]],LANE){
    uint h=group.x,first=group.y*N,g=i/32,b=h*64+l;
    q+=first*4224;y+=first*1024;params+=first;indices+=first*2048;
    StripeState s[N];
    FOR_UNROLL(uint r=0;r<N;r++) s[r]={q[r*4224+b],q[r*4224+b+32],0,0,-INFINITY,0};
    uint all=min(params[0].y+1,2048u),end=min(params[N-1].y+1,2048u),j=g;
    bool sparse=N==1 && params[0].y>=2048;
    for(;j<all;j+=32){
        uint t=(sparse?indices[j]:j)*128+l;
        float4 k0=float4(kv[t]),k1=float4(kv[t+32]),v0=float4(kv[t+64]),v1=float4(kv[t+96]);
        FOR_UNROLL(uint r=0;r<N;r++) stripe_add(s[r],k0,k1,v0,v1);
    }
    // Keys inside the tile itself are visible only to its later rows.
    for(;j<end;j+=32){
        uint t=j*128+l;
        float4 k0=float4(kv[t]),k1=float4(kv[t+32]),v0=float4(kv[t+64]),v1=float4(kv[t+96]);
        FOR_UNROLL(uint r=1;r<N;r++) if(j<=params[r].y) stripe_add(s[r],k0,k1,v0,v1);
    }
    // Two 16 KiB halves: all partials plus stats would exceed 32 KiB.
    threadgroup float4 part[1024];
    threadgroup float2 stats[32];
    for(uint r=0;r<N;r++){
        if(!l) stats[g]=float2(s[r].peak,s[r].sum);
        for(uint half_=0;half_<2;half_++){
            part[i]=half_?s[r].v:s[r].a;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(!g) y[r*1024+h*64+half_*32+l]=stripe_join(part,stats,l);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#define MQA_EXACT(N) template [[host_name("mqa_exact" #N)]] kernel void mqa_exact<N>(device const float4 *, \
    device const half4 *,device float4 *,constant uint2 *,device const uint *, \
    uint2 group [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]],LANE);
MQA_EXACT(1) MQA_EXACT(2) MQA_EXACT(4)
#undef MQA_EXACT
