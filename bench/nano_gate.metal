// Lossless 12-bit attn_gate inside the fused ssm_gates/ssm_verify dispatch.
// Appended to nano.metal by bench/nano_gate.m; not part of the worker.
// A dispatch may bind eight buffers, so the matrix sizes are constants and
// the packed gate is one buffer: low bytes, exponent nibbles, tile bases.
constant uint gate_cfg[9]={3072,1536,1536,3072,24,24,3072,72,72};
enum { gate_words=1536*768, gate_tiles=1536*24 };
// As pack_bf, except that tiles with a zero exponent or one beyond the
// reach of the half decoder also fall back to the original weights.
kernel void gate_pack(device const ushort4 *w,device uint *low,ID,LANE){
    device ushort *high=(device ushort *)(low+gate_words);
    device uchar *base=(device uchar *)(high+gate_words);
    ushort4 bits=w[i],e=(bits>>7)&255;
    ushort lo=simd_min(min(min(e.x,e.y),min(e.z,e.w)));
    ushort hi=simd_max(max(max(e.x,e.y),max(e.z,e.w)));
    if(!l) base[i/32]=hi-lo>15 || lo==0 || lo>240?255:lo;
    low[i]=as_type<uint>(uchar4((bits&127)|((bits>>8)&128)));
    e-=lo;
    high[i]=e.x|(e.y<<4)|(e.z<<8)|(e.w<<12);
}
inline float4 gate_shift(uint lo,ushort hi,ushort start){
    ushort4 m=as_type<ushort4>(short4(as_type<char4>(lo)))&0x807f;
    ushort4 e=(ushort4(hi)>>ushort4(0,4,8,12))&15;
    return as_type<float4>(uint4(m|((e+start)<<7))<<16);
}
// Twelve bits fit a half with exponent 1..16; the tile exponent is an exact
// power of two. Two weights per 32-bit operation.
inline float4 gate_half(uint lo,ushort hi,ushort start){
    uint t=uint(hi)|(uint(hi)<<16>>8);
    uint a=((lo<<3)&0x03f803f8u)|((lo<<8)&0x80008000u)|((t<<10)&0x3c003c00u);
    uint b=((lo>>5)&0x03f803f8u)|(lo&0x80008000u)|((t<<6)&0x3c003c00u);
    half2 u=as_type<half2>(a+0x04000400u),v=as_type<half2>(b+0x04000400u);
    return float4(u.x,v.x,u.y,v.y)*as_type<float>((uint(start)+14)<<23);
}
// P tiles per iteration; the additions keep the order of dense<N>.
template<uint N,uint P,bool HALF,bool BRANCH>
inline void gate_rows(device const ushort4 *w,device const uint *low,device const float4 *x,F y,uint row,ushort l){
    device const ushort *high=(device const ushort *)(low+gate_words);
    device const uchar *base=(device const uchar *)(high+gate_words);
    float sums[N]={};
    for(uint at=0;at<768;at+=32*P) FOR_UNROLL(uint r=0;r<P;r++){
        uint j=at+r*32+l,b=row*768+j;
        ushort start=base[b/32];
        float4 v;
        if(BRANCH && start==255) v=as_type<float4>(uint4(w[b])<<16);
        else{
            v=HALF?gate_half(low[b],high[b],start):gate_shift(low[b],high[b],start);
            if(!BRANCH && start==255) v=as_type<float4>(uint4(w[b])<<16);
        }
        FOR_UNROLL(uint t=0;t<N;t++) sums[t]+=dot(v,x[t*768+j]);
    }
    FOR_UNROLL(uint t=0;t<N;t++){
        float v=simd_sum(sums[t]);
        if(!l) y[t*1536+row]=v;
    }
}
#define GATE(NAME,N,BODY) \
kernel void NAME##_##N(device const ushort4 *w,device const float4 *x,F y,device const ushort4 *wa,F a, \
                       device const ushort4 *wb,F b,device const uint *q,ID,LANE){ \
    uint row=i/32; \
    if(row<1536) BODY; \
    else if(row<1560) dense<N>(gate_cfg+3,wa,x,a,row-1536,l); \
    else dense<N>(gate_cfg+6,wb,x,b,row-1560,l); \
}
#define GATES(N) \
GATE(gate_plain,N,(dense<N>(gate_cfg,w,x,y,row,l))) \
GATE(gate_select,N,(gate_rows<N,1,false,false>(w,q,x,y,row,l))) \
GATE(gate_branch,N,(gate_rows<N,1,false,true>(w,q,x,y,row,l))) \
GATE(gate_branch2,N,(gate_rows<N,2,false,true>(w,q,x,y,row,l))) \
GATE(gate_half1,N,(gate_rows<N,1,true,true>(w,q,x,y,row,l))) \
GATE(gate_half2,N,(gate_rows<N,2,true,true>(w,q,x,y,row,l)))
GATES(1)
GATES(4)
