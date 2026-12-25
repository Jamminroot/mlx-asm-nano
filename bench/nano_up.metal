// Exact MXFP4 up projection experiments. Appended to nano.metal by
// bench/nano_up.m; not part of the worker.
// q holds the 32 FP4 codes of one MX block as an aligned uint4, ex the four
// scales of a four-row group. 17 bytes per block, as in the GGUF.
// Read every weight byte of the routed experts and nothing else.
kernel void up_floor(device const uint4 *q,device const uint *ex,F y,device const Picks *p,
                     device const uint *order,ID,LANE){
    uint group=i/32,e=order[group/128],at=(p[e/10].ids[e%10]*128+group%128)*32;
    uint4 v=0;
    for(uint j=0;j<24;j++) v^=q[(at+j*0)*24+(l*24+j)];
    uint s=v.x^v.y^v.z^v.w^ex[at/32*192+l*6]^ex[at/32*192+l*6+3];
    s=simd_xor(s);
    if(!l) y[group]=as_type<float>(s&0x3fffffffu);
}
inline float up_act(float v){ v=max(0.f,fast::tanh(v*.0625f)*16.f);return v*v; }
inline float up_scale(uchar e){ return e8m0_to_fp32(e)*16384.f; }
// Bit exactness depends on the order of additions. The compiled reference
// evaluates each four-column dot as an fma chain and folds the eight dots of
// a block as 0,1,4,2,5,3,6,7. Safe math keeps the order written here.
inline float up_dot(float4 x,float4 w){
#pragma METAL fp math_mode(safe)
    return fma(x.w,w.w,fma(x.z,w.z,fma(x.y,w.y,x.x*w.x)));
}
inline float up_block(device const float4 *x,uint4 bits){
#pragma METAL fp math_mode(safe)
    float s=up_dot(x[0],e2m1_lo4(bits.x));
    s+=up_dot(x[1],e2m1_lo4(bits.y));
    s+=up_dot(x[4],e2m1_hi4(bits.x));
    s+=up_dot(x[2],e2m1_lo4(bits.z));
    s+=up_dot(x[5],e2m1_hi4(bits.y));
    s+=up_dot(x[3],e2m1_lo4(bits.w));
    s+=up_dot(x[6],e2m1_hi4(bits.z));
    return s+up_dot(x[7],e2m1_hi4(bits.w));
}
// Same work split as grouped_up, aligned loads: 24 of 32 lanes own a block.
kernel void up_aligned(device const uint4 *q,device const uchar4 *ex,device const float4 *x,F y,
                       device const Picks *p,device const uint *order,ID,LANE){
    uint row=i/32*4,e=order[row/4096],at=p[e/10].ids[e%10]*4096+row%4096;
    float s[4]={};
    if(l<24){
        x+=(e/10)*192+l*8;
        uchar4 scale=ex[at/4*24+l];
        FOR_UNROLL(int r=0;r<4;r++) s[r]=up_block(x,q[(at+r)*24+l])*up_scale(scale[r]);
    }
    y+=e*4096+row%4096;
    FOR_UNROLL(int r=0;r<4;r++){
        float v=simd_sum(s[r]);
        if(!l) y[r]=up_act(v);
    }
}
// Decode two codes per 32-bit operation: E2M1 fields land on half2 lanes.
inline float4 up_pairs(uint a,uint b){
    half2 u=as_type<half2>(a),v=as_type<half2>(b);
    return float4(u.x,v.x,u.y,v.y);
}
inline float4 up_lo(uint w){
    return up_pairs(((w<<9)&0x0e000e00u)|((w<<12)&0x80008000u),((w<<1)&0x0e000e00u)|((w<<4)&0x80008000u));
}
inline float4 up_hi(uint w){
    return up_pairs(((w<<5)&0x0e000e00u)|((w<<8)&0x80008000u),((w>>3)&0x0e000e00u)|(w&0x80008000u));
}
// One block against N inputs; x[n] are the eight float4 of this lane's block.
template<int N>
inline void up_blockN(thread const float4 (&x)[N][8],uint4 bits,float scale,thread float (&out)[N]){
#pragma METAL fp math_mode(safe)
    const float4 w[8]={up_lo(bits.x),up_lo(bits.y),up_lo(bits.z),up_lo(bits.w),
                       up_hi(bits.x),up_hi(bits.y),up_hi(bits.z),up_hi(bits.w)};
    FOR_UNROLL(int n=0;n<N;n++){
        float s=up_dot(x[n][0],w[0]);
        s+=up_dot(x[n][1],w[1]);s+=up_dot(x[n][4],w[4]);s+=up_dot(x[n][2],w[2]);
        s+=up_dot(x[n][5],w[5]);s+=up_dot(x[n][3],w[3]);s+=up_dot(x[n][6],w[6]);
        out[n]=(s+up_dot(x[n][7],w[7]))*scale;
    }
}
template<int N>
inline void up_group(device const uint4 *q,device const uchar4 *ex,device const float4 *x,F y,
                     uint4 e,uint at,uint row,ushort l){
    float s[4][N]={};
    if(l<24){
        float4 in[N][8];
        FOR_UNROLL(int n=0;n<N;n++) FOR_UNROLL(int j=0;j<8;j++) in[n][j]=x[(e[n]/10)*192+l*8+j];
        uchar4 scale=ex[at/4*24+l];
        FOR_UNROLL(int r=0;r<4;r++) up_blockN<N>(in,q[(at+r)*24+l],up_scale(scale[r]),s[r]);
    }
    FOR_UNROLL(int r=0;r<4;r++) FOR_UNROLL(int n=0;n<N;n++){
        float v=simd_sum(s[r][n]);
        if(!l) y[e[n]*4096+row+r]=up_act(v);
    }
}
kernel void up_half(device const uint4 *q,device const uchar4 *ex,device const float4 *x,F y,
                    device const Picks *p,device const uint *order,ID,LANE){
    uint row=i/32*4,e=order[row/4096];
    up_group<1>(q,ex,x,y,uint4(e),p[e/10].ids[e%10]*4096+row%4096,row%4096,l);
}
// share[slot]: up to four routes to one expert, one byte each, 255 = none.
kernel void up_share(device const uint4 *q,device const uchar4 *ex,device const float4 *x,F y,
                     device const Picks *p,device const uchar4 *share,ID,LANE){
    uint row=i/32*4;
    uint4 e=uint4(share[row/4096]);
    if(e.x==255) return;
    uint at=p[e.x/10].ids[e.x%10]*4096+row%4096;row%=4096;
    if(e.y==255) up_group<1>(q,ex,x,y,e,at,row,l);
    else if(e.z==255) up_group<2>(q,ex,x,y,e,at,row,l);
    else if(e.w==255) up_group<3>(q,ex,x,y,e,at,row,l);
    else up_group<4>(q,ex,x,y,e,at,row,l);
}
// The same decode straight from the 17-byte GGUF blocks, no repacking.
// WORDS: aligned 32-bit reads and a funnel shift instead of byte reads.
template<bool WORDS>
inline uint4 up_load(device const uchar *w,uint k){
    uint at=k*17+1;
    if(!WORDS){
        device const packed_uchar4 *p=(device const packed_uchar4 *)(w+at);
        return uint4(as_type<uint>(uchar4(p[0])),as_type<uint>(uchar4(p[1])),
                     as_type<uint>(uchar4(p[2])),as_type<uint>(uchar4(p[3])));
    }
    device const uint *p=(device const uint *)w+at/4;
    uint s=at%4*8;
    uint4 a(p[0],p[1],p[2],p[3]);
    return (a>>s)|((uint4(a.yzw,p[4])<<1)<<(31-s));
}
template<bool WORDS>
inline void up_raw(device const uchar *w,device const float4 *x,F y,device const Picks *p,
                   device const uint *order,uint i,ushort l){
    uint row=i/32*4,e=order[row/4096],at=(p[e/10].ids[e%10]*4096+row%4096)*24+l;
    float s[4][1]={};
    if(l<24){
        float4 in[1][8];
        FOR_UNROLL(int j=0;j<8;j++) in[0][j]=x[(e/10)*192+l*8+j];
        FOR_UNROLL(int r=0;r<4;r++)
            up_blockN<1>(in,up_load<WORDS>(w,at+r*24),up_scale(w[(at+r*24)*17]),s[r]);
    }
    y+=e*4096+row%4096;
    FOR_UNROLL(int r=0;r<4;r++){
        float v=simd_sum(s[r][0]);
        if(!l) y[r]=up_act(v);
    }
}
kernel void up_bytes(device const uchar *w,device const float4 *x,F y,device const Picks *p,
                     device const uint *order,ID,LANE){ up_raw<false>(w,x,y,p,order,i,l); }
kernel void up_words(device const uchar *w,device const float4 *x,F y,device const Picks *p,
                     device const uint *order,ID,LANE){ up_raw<true>(w,x,y,p,order,i,l); }
