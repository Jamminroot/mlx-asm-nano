kernel void sp_tiled_down(device const block_mxfp4 *w, R x,F y,device const RouteMap *map,
                          device const uchar *ex,uint2 g [[threadgroup_position_in_grid]]){
    expert_tile<4096,768,true>(w,x,y,map,g,ex);
}
// Transpose only within the down projection; each MX block retains its
// original E8M0 scale. Mode 1 packs four output rows per active input,
// mode 4 packs four input channels per output row.
// Each group transposes 128 rows x 8 MX blocks in local memory so both
// GGUF reads and the 64-byte output column writes are contiguous.
kernel void sp_tile_pack(device const block_mxfp4 *w,device ushort *q,
                         device uchar4 *ex,ID){
    threadgroup ushort tile[32*256];
    threadgroup uchar4 scales[256];
    uint group=i/256,t=i%256,chunk=group%16,rows=group/16;
    uint b=t%8,r=t/8,slot=b*32+r;
    uint at=(rows*128+4*r)*128+chunk*8+b;
    scales[slot]=uchar4(w[at].e,w[at+128].e,w[at+256].e,w[at+384].e);
    FOR_UNROLL(uint j=0;j<16;j++){
        uint4 a=uint4(w[at].qs[j],w[at+128].qs[j],w[at+256].qs[j],w[at+384].qs[j]);
        uint4 v=(a&15u)<<uint4(0,4,8,12);
        uint4 u=(a>>4)<<uint4(0,4,8,12);
        tile[j*256+slot]=ushort(v.x|v.y|v.z|v.w);
        tile[(j+16)*256+slot]=ushort(u.x|u.y|u.z|u.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mx=(rows/6*128+chunk*8+t/32),lane=t%32,range=rows%6;
    ex[mx*192+range*32+lane]=scales[t];
    uint base=(mx*6+range)*1024+lane;
    FOR_UNROLL(uint j=0;j<32;j++) q[base+j*32]=tile[j*256+t];
}
// Reference four-channel packing used only by bench/nano_sparse.m.
kernel void sp_pack4(device const block_mxfp4 *w,device ushort *q,device uchar *exp,ID){
    uint block=i%128,row=i/128%768,e=i/(768*128);
    uint base=(e*128+block)*768;
    exp[base+row]=w[i].e;
    for(uint j=0;j<4;j++){
        uint a=0,b=0;
        for(uint t=0;t<4;t++){
            uint v=w[i].qs[4*j+t];
            a|=(v&15)<<(4*t);b|=(v>>4)<<(4*t);
        }
        q[base*8+j*768+row]=ushort(a);
        q[base*8+(j+4)*768+row]=ushort(b);
    }
}
inline float4 sp_decode(ushort a){
    uint v=a;
    v=(v|(v<<8))&0x00ff00ff;
    v=(v|(v<<4))&0x0f0f0f0f;
    return e2m1_lo4(v);
}
kernel void sp_masks(R x,device uint *masks,ID,LANE){
    uint mask=simd_sum(x[i]!=0.f?(1u<<l):0u);
    if(!l){
        // The compiled four-row MXFP4 kernel folds its eight float4 dots
        // in order 0,1,4,2,5,3,6,7. Permute mask nibbles to that order.
        masks[i/32]=(mask&0xff0000ffu)|((mask&0xf0000u)>>8)|
            ((mask&0xf00u)<<4)|((mask&0xf00000u)>>4)|((mask&0xf000u)<<8);
    }
}
// One lane per four output rows. The variable-length loop is uniform
// across a SIMD group, so zero activations skip whole memory transactions.
kernel void sp_scalar(device const ushort *q,device const uchar4 *ex,R x,
                      device const uint *masks,device const Picks *p,
                      device const uint *order,device float4 *tmp,ID){
    uint row=i%192,lane=i/192%32,e=order[i/(192*32)],expert=p[e/10].ids[e%10];
    float4 sum=0;
    for(uint b=lane;b<128;b+=32){
        uint mask=masks[e*128+b],base=(expert*128+b)*192;
        float4 partial=0;
        while(mask){
            uint index=ctz(mask),g=index/4;
            uint offset=((0x76352410u>>(g*4))&15)*4;
            uint active=(mask>>(g*4))&15;
            mask&=~(15u<<(g*4));
            float4 dot4=0;
            do{
                uint j=offset+ctz(active);
                uint off=base*32+(row/32)*1024+j*32+row%32;
                dot4=fma(sp_decode(q[off]),float4(x[(e*128+b)*32+j]),dot4);
                active&=active-1;
            }while(active);
            partial+=dot4;
        }
        uint4 exp=uint4(ex[base+row]);
        float4 s=as_type<float4>(select(exp<<23,uint4(0x00400000u),exp==0));
        sum+=partial*(s*16384.f);
    }
    tmp[(e*32+lane)*192+row]=sum;
}
// Two adjacent spans share a mask walk and all activation loads. Decode
// a pair of half values per word, preserving the scalar kernel's FMA order.
inline float4 sp_pairs(ushort a){
    uint t=uint(a)|(uint(a)<<8);
    return byte_pairs(((t<<9)&0x0e000e00u)|((t<<12)&0x80008000u),
                      ((t<<5)&0x0e000e00u)|((t<<8)&0x80008000u));
}
kernel void sp_dual_span(device const ushort *q,device const uchar4 *ex,R x,device const uint *masks,
                         device const Picks *p,device const uint *order,device float4 *tmp,ID){
#pragma METAL fp math_mode(safe)
    uint r=i%32,span=i/32%3*2,lane=i/96%32,e=order[i/3072];
    uint expert=p[e/10].ids[e%10];
    float4 sum[2]={};
    for(uint b=lane;b<128;b+=32){
        uint mask=masks[e*128+b],base=(expert*128+b)*192;
        if(!mask) continue;
        float4 partial[2]={};
        while(mask){
            uint g=ctz(mask)/4,offset=((0x76352410u>>(g*4))&15)*4,active=(mask>>(g*4))&15;
            mask&=~(15u<<(g*4));
            float4 dot4[2]={};
            do{
                uint j=offset+ctz(active);
                float v=x[(e*128+b)*32+j];
                FOR_UNROLL(uint t=0;t<2;t++)
                    dot4[t]=fma(sp_pairs(q[base*32+(span+t)*1024+j*32+r]),float4(v),dot4[t]);
                active&=active-1;
            }while(active);
            FOR_UNROLL(uint t=0;t<2;t++) partial[t]+=dot4[t];
        }
        FOR_UNROLL(uint t=0;t<2;t++){
            uint4 k=uint4(ex[base+(span+t)*32+r]);
            // E8M0 scale times 2^14; exponent zero maps to 2^-113.
            sum[t]+=partial[t]*as_type<float4>(min(k+14,255u)<<23);
        }
    }
    FOR_UNROLL(uint t=0;t<2;t++) tmp[(e*32+lane)*192+(span+t)*32+r]=sum[t];
}
// Preserve the two float4 dot products, the order of all four block
// contributions and the final simd_sum of nano_experts<128,4>.
kernel void sp_four(device const ushort *q,device const uchar *ex,device const float4 *x,
                    device const uint *masks,device const Picks *p,
                    device const uint *order,F tmp,ID){
    uint row=i%768,lane=i/768%32,e=order[i/(768*32)],expert=p[e/10].ids[e%10];
    float sum=0;
    for(uint b=lane;b<128;b+=32){
        uint mask=masks[e*128+b],base=(expert*128+b)*768;
        float partial=0;
        FOR_UNROLL(uint g=0;g<8;g++){
            uint j=(0x76352410u>>(g*4))&15;
            float4 a=0;
            if(mask&(15u<<(g*4))) a=sp_decode(q[base*8+j*768+row]);
            partial+=dot(x[(e*128+b)*8+j],a);
        }
        sum+=partial*(e8m0_to_fp32(ex[base+row])*16384.f);
    }
    tmp[(e*32+lane)*768+row]=sum;
}
kernel void sp_join(R tmp,F out,ID,LANE){
    uint row=i/32,e=row/768;
    float v=simd_sum(tmp[(e*32+l)*768+row%768]);
    if(!l) out[row]=v;
}
