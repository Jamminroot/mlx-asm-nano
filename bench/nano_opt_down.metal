// Fused variants of sp_masks + sp_dual_span + sp_join (nano_sparse.metal).
// Appended to the worker's library when NANO_OPT_DOWN is set. The arithmetic
// is that of the original: the same FMA chains in the same order, the same
// block and lane sums, the same final simd_sum. Only loads, stores and
// dispatches change:
//  * the mask comes from the activations already in the SIMD registers, which
//    also supply each active input by broadcast instead of a uniform load;
//  * with SP_PAIRED one load per lane fetches both spans (128 bytes per input);
//  * sp_opt_tile keeps the partial sums in threadgroup memory. The original
//    writes and reads back 98 KB of them per routed expert, against about
//    250 KB of weights at 84% zero activations.

// The code words of rows 4r..4r+3 in two adjacent 128-row spans.
inline uint sp_opt_load(device const ushort *q,uint base,uint span,uint j,uint r){
#ifdef SP_PAIRED
    return ((device const uint *)q)[SP_AT(base,span,j,r)/2];
#else
    return uint(q[SP_AT(base,span,j,r)])|(uint(q[SP_AT(base,span+1,j,r)])<<16);
#endif
}
// Lane block `lane` of 32: input blocks lane, lane+32, lane+64 and lane+96.
inline void sp_opt_sum(device const ushort *q,device const uchar4 *ex,R x,
                       uint expert,uint span,uint lane,uint r,ushort l,thread float4 *sum){
#pragma METAL fp math_mode(safe)
    sum[0]=0;sum[1]=0;
    for(uint b=lane;b<128;b+=32){
        float input=x[b*32+l];
        uint mask=simd_sum(input!=0.f?(1u<<l):0u);
        if(!mask) continue;
        // Order of the eight float4 dots, see sp_masks.
        mask=(mask&0xff0000ffu)|((mask&0xf0000u)>>8)|
            ((mask&0xf00u)<<4)|((mask&0xf00000u)>>4)|((mask&0xf000u)<<8);
        uint base=(expert*128+b)*192;
        // part[n] holds row 4r+n of both spans.
        float2 part[4]={};
        while(mask){
            uint g=ctz(mask)/4,offset=((0x76352410u>>(g*4))&15)*4,active=(mask>>(g*4))&15;
            mask&=~(15u<<(g*4));
            float2 dot4[4]={};
            do{
                uint j=offset+ctz(active);
                float2 v=float2(simd_broadcast(input,ushort(j)));
                uint w=sp_opt_load(q,base*32,span,j,r);
                dot4[0]=fma(float2(as_type<half2>(((w<<9)&0x0e000e00u)|((w<<12)&0x80008000u))),v,dot4[0]);
                dot4[1]=fma(float2(as_type<half2>(((w<<5)&0x0e000e00u)|((w<<8)&0x80008000u))),v,dot4[1]);
                dot4[2]=fma(float2(as_type<half2>(((w<<1)&0x0e000e00u)|((w<<4)&0x80008000u))),v,dot4[2]);
                dot4[3]=fma(float2(as_type<half2>(((w>>3)&0x0e000e00u)|(w&0x80008000u))),v,dot4[3]);
                active&=active-1;
            }while(active);
            FOR_UNROLL(uint n=0;n<4;n++) part[n]+=dot4[n];
        }
        FOR_UNROLL(uint t=0;t<2;t++){
            uint4 k=uint4(ex[base+(span+t)*32+r]);
            float4 p=float4(part[0][t],part[1][t],part[2][t],part[3][t]);
            sum[t]+=p*as_type<float4>(min(k+14,255u)<<23);
        }
    }
}
// Step 1: no separate mask pass. Same grid and output as sp_dual_span.
kernel void sp_opt_span(device const ushort *q,device const uchar4 *ex,R x,device const Picks *p,
                        device const uint *order,device float4 *tmp,ID,LANE){
    uint r=i%32,span=i/32%3*2,lane=i/96%32,e=order[i/3072];
    float4 sum[2];
    sp_opt_sum(q,ex,x+e*4096,p[e/10].ids[e%10],span,lane,r,l,sum);
    FOR_UNROLL(uint t=0;t<2;t++) tmp[(e*32+lane)*192+(span+t)*32+r]=sum[t];
}
// Step 2: one dispatch. A threadgroup owns 256 outputs of one routed expert
// (three per expert), its SIMD groups share the 32 lane blocks, then the 64
// float4 reductions. Uses all 32 KB of threadgroup memory; any group size of
// 32*2^n threads up to 1024 gives the same result.
kernel void sp_opt_tile(device const ushort *q,device const uchar4 *ex,R x,device const Picks *p,
                        device const uint *order,device float4 *y,LANE,
                        uint group [[threadgroup_position_in_grid]],
                        ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort groups [[simdgroups_per_threadgroup]]){
    threadgroup float4 part[32*64];
    uint span=group%3*2,e=order[group/3],expert=p[e/10].ids[e%10];
    for(uint lane=sg;lane<32;lane+=groups){
        float4 sum[2];
        sp_opt_sum(q,ex,x+e*4096,expert,span,lane,l,l,sum);
        FOR_UNROLL(uint t=0;t<2;t++) part[lane*64+t*32+l]=sum[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint o=sg;o<64;o+=groups){
        float4 v=simd_sum(part[uint(l)*64+o]);
        if(!l) y[e*192+span*32+o]=v;
    }
}
