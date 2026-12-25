// NANO_LONG: the causal top 2048 of the sparse attention index for prompt
// blocks, with the positions index_score + index_top would select. Append after
// nano.metal. Replaces three steps of the block graph in place:
//
//   index_weights -> long_prep  also splits every query into two half vectors
//                               and bounds the error of the approximate scores
//   index_score   -> long_dot   approximate scores, 32 keys x 8 rows per matmul
//   index_top     -> long_top   takes what is certainly in; only positions the
//                               bound cannot decide are scored exactly
//
// Attention uses the positions only, never the scores. With |a-s| <= E for the
// approximate a and exact s, the two 2048th largest values differ by at most E,
// so a position is decided unless a lies within 2E of the approximate one.
// Queries of row t: 4 heads x 128; keys are half, 128 per position.
#define LONG_BINS 1024u
#define LONG_OPEN 1024u
// The library is built with fast math, which may drop isfinite().
inline bool long_finite(float v){ return (as_type<uint>(v)&0x7f800000u)!=0x7f800000u; }
// 2^-r <= |v| < 2^(r+1). Rows outside such windows are scored the old way, so
// that no product or bound below overflows or is flushed to zero.
inline bool long_window(float v,uint r){ return ((as_type<uint>(v)>>23)&255u)-(127u-r)<=2u*r; }
struct LongRow { float4 weight;float error;uint bad;uint2 pad; };
#define LONG_LOW (MAX_BATCH*128u) // half4 values between hi and lo
// Grid of index_weights: one SIMD group per head, four in a group per row.
// c bounds the norm of any key.
kernel void long_prep(device const float4 *x,device const float4 *mix,F y,device const float4 *q,device half4 *split,
                      device LongRow *rows,constant float &c,uint2 g [[threadgroup_position_in_grid]],
                      ushort h [[simdgroup_index_in_threadgroup]],LANE){
    const uint row=g.y;
    float raw=0;
    for(uint j=l;j<768;j+=32) raw+=dot(x[row*768+j],mix[h*768+j]);
    raw=simd_sum(raw)*rsqrt(512.f);
    if(!l) y[row*4+h]=raw;
    threadgroup float weight[4];
    threadgroup float2 part[4]; // 1/scale, error
    float4 v=q[row*128+h*32+l];
    float4 m=abs(v);
    float top=simd_max(max(max(m.x,m.y),max(m.z,m.w)));
    uint e=(as_type<uint>(top)>>23)&255u;
    // The largest component lands in [2048,4096): hi keeps 11 bits, lo the next.
    bool bad=(as_type<uint>(top)<<1) && !long_window(top,60);
    float s=top==0.f || bad?1.f:as_type<float>((127u+138u-e)<<23);
    v=bad?0.f:v*s;
    half4 a=half4(v),b=half4(v-float4(a));
    split[row*128+h*32+l]=a;split[LONG_LOW+row*128+h*32+l]=b;
    float norm=sqrt(simd_sum(dot(v,v)))*1.001f;
    // Per |weight|, in scaled units: 2^-15 |q||k| covers 256 FP32 accumulations
    // and the exact side; components of lo and k below 2^-14 may be flushed.
    float err=norm*(c*0x1p-15f+0x1p-14f*11.32f)+c*11.32f*0x1p-12f;
    if(!l){ part[h]=float2(bad?0.f:1.f/s,err);weight[h]=raw; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(l || h) return;
    float4 scaled;float error=0;uint broken=0;
    for(uint k=0;k<4;k++){
        broken|=part[k].x==0.f || !long_finite(weight[k]) || !long_finite(part[k].y);
        scaled[k]=weight[k]*part[k].x;
        broken|=(as_type<uint>(weight[k])<<1) && !long_window(scaled[k],60);
        error+=abs(scaled[k])*part[k].y;
    }
    rows[row].weight=scaled;rows[row].error=error*1.01f;rows[row].bad=broken || !long_finite(error);
}
// CTX/64 x ceil(rows/16) groups of 128 threads; every SIMD group multiplies the
// four heads of 8 rows by 32 keys. Groups past the last position end at once.
kernel void long_dot(device half *split,device half *keys,device const LongRow *rows,F scores,constant uint2 *p,
                     uint2 g [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],LANE){
    threadgroup float slab[4][32*32];
    const uint first=(g.x*2+(sg&1))*32,row=(g.y*2+sg/2)*8,width=p[MAX_BATCH].x;
    if(row>=width || first>p[width-1].y) return;
    constexpr auto desc=matmul2d_descriptor(32,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> mul;
    using Shape=extents<int32_t,32,32>;
    using T=tensor<device half,Shape,tensor_inline>;
    array<int32_t,2> stride={1,128};
    auto acc=mul.get_destination_cooperative_tensor<T,T,float>();
    for(ushort j=0;j<acc.get_capacity();j++) acc[j]=0;
    device half *hi=split+row*512,*lo=hi+LONG_LOW*4;
    for(uint k=0;k<128;k+=32){
        T key(keys+first*128+k,Shape(),stride),a(hi+k,Shape(),stride),b(lo+k,Shape(),stride);
        mul.run(a,key,acc);
        mul.run(b,key,acc);
    }
    for(ushort j=0;j<acc.get_capacity();j++){
        auto at=acc.get_multidimensional_index(j);
        slab[sg][at[1]*32+at[0]]=acc[j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t=0;t<8;t++){
        threadgroup const float *v=slab[sg]+t*128+l;
        float4 s=float4(v[0],v[32],v[64],v[96]);
        // max() may turn NaN into zero. Infinity makes long_top score the row exactly.
        bool odd=any((as_type<uint4>(s)&0x7f800000u)==0x7f800000u);
        scores[(row+t)*65536+first+l]=odd?as_type<float>(0x7f800000u):dot(max(s,0.f),rows[row+t].weight);
    }
}
// index_score of one position, by one SIMD group.
inline uint long_exact(device const float4 *q,device const half4 *keys,R weights,uint j,ushort l){
    float4 key=float4(keys[j*32+l]);
    float s=0;
    for(uint h=0;h<4;h++) s+=max(0.f,simd_sum(dot(key,q[h*32+l])))*weights[h];
    uint bits=as_type<uint>(s);
    return bits^((bits>>31)?0xffffffffu:0x80000000u);
}
inline uint long_bin(float v,float low,float scale){ return uint(clamp((v-low)*scale,0.f,float(LONG_BINS-1))); }
// index_top, used when the bound leaves too many positions open.
inline void long_radix(device const uint *scores,device uint *indices,uint n,uint i,threadgroup atomic_uint *hist,
                       threadgroup uint2 *groups,threadgroup uint &cutoff,threadgroup uint &rank,
                       threadgroup uint &offset,threadgroup uint &eq){
    if(!i){ cutoff=0;rank=2048; }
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
            if(rank<=count){ cutoff|=uint(b)<<shift;break; }
            rank-=count;
        }
        mask|=255u<<shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!i){ offset=0;eq=0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint base=0;base<n;base+=256){
        uint j=base+i;
        uint2 hit=uint2(j<n && scores[j]>cutoff,j<n && scores[j]==cutoff);
        uint2 before=simd_prefix_exclusive_sum(hit);
        if(i%32==31) groups[i/32]=before+hit;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint b=0;b<i/32;b++) before+=groups[b];
        uint ties=eq+before.y;
        if(hit.x || (hit.y && ties<rank)) indices[offset+before.x+min(ties,rank)]=j;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(i==255){ offset+=before.x+hit.x;eq+=before.y+hit.y; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Grid of index_top. stats: sparse rows, open positions, rows done the old way.
kernel void long_top(F scores,device uint *indices,constant uint2 *p,device const float4 *q,device const half4 *keys,
                     R weights,device const LongRow *rows,device atomic_uint *stats,
                     uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]],LANE){
    const uint t=g.y,n=p[t].y+1;
    if(n<=2048) return;
    scores+=t*65536;indices+=t*2048;q+=t*128;weights+=t*4;
    threadgroup atomic_uint hist[LONG_BINS],bits[2048],count[2]; // certain, open
    threadgroup uint open[LONG_OPEN],exact[LONG_OPEN],bin,cutoff,rank,offset,eq;
    threadgroup float2 edge[8];
    threadgroup uint2 groups[8];
    // Every SIMD group owns one run of whole 32-key words.
    const uint sg=i/32,run=(n+255)/256,begin=sg*run,end=min(begin+run,(n+31)/32);
    float low=FLT_MAX,high=-FLT_MAX;
    uint odd=0;
    for(uint k=begin;k<end;k++) if(k*32+l<n){ float v=scores[k*32+l];odd|=!long_finite(v);low=min(low,v);high=max(high,v); }
    if(simd_max(odd)){ low=-FLT_MAX;high=FLT_MAX; } // an infinite range falls back
    else{ low=simd_min(low);high=simd_max(high); }
    if(!l) edge[sg]=float2(low,high);
    for(uint k=i;k<LONG_BINS;k+=256) atomic_store_explicit(hist+k,0,memory_order_relaxed);
    if(i<2) atomic_store_explicit(count+i,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    low=FLT_MAX;high=-FLT_MAX;
    for(uint k=0;k<8;k++){ low=min(low,edge[k].x);high=max(high,edge[k].y); }
    const float error=2.f*rows[t].error+4e-7f*max(abs(low),abs(high));
    const float scale=(LONG_BINS-1)/(high-low);
    // An error of the whole range would leave every position open anyway.
    bool fallback=rows[t].bad || !(high>low) || !long_finite(high-low) || !long_finite(scale) ||
        ((as_type<uint>(max(abs(low),abs(high)))>>23)&255u)>227u || !long_window(error,100) || !(error<high-low);
    if(!fallback){
        for(uint k=begin;k<end;k++) if(k*32+l<n)
            atomic_fetch_add_explicit(hist+long_bin(scores[k*32+l],low,scale),1,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!i){
            uint left=2048,b=LONG_BINS;
            while(b){ uint c=atomic_load_explicit(hist+--b,memory_order_relaxed);if(left<=c) break;left-=c; }
            bin=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The approximate 2048th value is somewhere in this bin.
        uint certain=0;
        for(uint k=begin;k<end;k++){
            uint j=k*32+l;
            float v=j<n?scores[j]:0.f;
            bool in=j<n && long_bin(v-error,low,scale)>bin;
            bool maybe=j<n && !in && long_bin(v+error,low,scale)>=bin;
            if(maybe){
                uint at=atomic_fetch_add_explicit(count+1,1,memory_order_relaxed);
                if(at<LONG_OPEN) open[at]=j;
            }
            uint word=simd_sum(in?1u<<l:0u);
            if(!l){ atomic_store_explicit(bits+k,word,memory_order_relaxed);certain+=popcount(word); }
        }
        if(!l) atomic_fetch_add_explicit(count,certain,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint taken=atomic_load_explicit(count,memory_order_relaxed),maybe=atomic_load_explicit(count+1,memory_order_relaxed);
        if(!i) atomic_fetch_add_explicit(stats+1,maybe,memory_order_relaxed);
        fallback=maybe>LONG_OPEN || taken>2048 || taken+maybe<2048;
        if(!fallback){
            const uint need=2048-taken;
            for(uint k=sg;k<maybe;k+=8){
                uint v=long_exact(q,keys,weights,open[k],l);
                if(!l) exact[k]=v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Highest score first, then the lowest position, as index_top.
            for(uint k=i;k<maybe;k+=256){
                uint v=exact[k],j=open[k],before=0;
                for(uint m=0;m<maybe;m++) before+=exact[m]>v || (exact[m]==v && open[m]<j);
                if(before<need) atomic_fetch_or_explicit(bits+j/32,1u<<(j%32),memory_order_relaxed);
            }
            if(!i) offset=0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint words=(n+31)/32;
            for(uint base=0;base<words;base+=256){
                uint k=base+i,word=k<words?atomic_load_explicit(bits+k,memory_order_relaxed):0u;
                uint own=popcount(word),before=simd_prefix_exclusive_sum(own);
                if(l==31) groups[sg].x=before+own;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for(uint b=0;b<sg;b++) before+=groups[b].x;
                uint at=offset+before;
                while(word){ indices[at++]=k*32+ctz(word);word&=word-1; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if(i==255) offset+=before+own;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if(!i) atomic_fetch_add_explicit(stats,1,memory_order_relaxed);
    if(!fallback) return;
    if(!i) atomic_fetch_add_explicit(stats+2,1,memory_order_relaxed);
    device uint *full=(device uint *)scores;
    for(uint j=sg;j<n;j+=8){
        uint v=long_exact(q,keys,weights,j,l);
        if(!l) full[j]=v;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    long_radix(full,indices,n,i,hist,groups,cutoff,rank,offset,eq);
}
