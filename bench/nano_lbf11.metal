// Eight weights/lane, two consecutive dots. The escape stream is ordered
// by (tile, lane, dot, element); no reference to the original BF16 matrix.
template<uint N>
inline void compact11(constant uint *cfg,device const uint *low,device const ushort *lo,
                      device const uchar *hi,device const uint *meta,device const uchar *exc,
                      device const float4 *x,F y,uint i,ushort l){
    uint row=i/32,k=cfg[0]/4;
    float sums[N]={};
    for(uint j=0;j<k;j+=64){
        uint b=row*k+j,index=b/2+l;
        uint word=lo[index]|(uint(hi[index])<<16);
        uint header=meta[b/64];
        ushort4 a=ushort4(uint4(word)>>uint4(0,3,6,9))&7;
        ushort4 d=ushort4(uint4(word)>>uint4(12,15,18,21))&7;
        uint flags=word&(word>>1)&(word>>2)&0x249249u;
        uint at=(header>>8)+simd_prefix_exclusive_sum(popcount(flags));
        a+=ushort(header&255);
        d+=ushort(header&255);
        if(flags){
            FOR_UNROLL(uint t=0;t<4;t++) if(flags&(1u<<(3*t))) a[t]=exc[at++];
            FOR_UNROLL(uint t=0;t<4;t++) if(flags&(1u<<(12+3*t))) d[t]=exc[at++];
        }
        FOR_UNROLL(uint u=0;u<2;u++){
            uint h=j+32*u+l;
            ushort4 m=as_type<ushort4>(short4(as_type<char4>(low[row*k+h])))&0x807f;
            float4 w=as_type<float4>(uint4(m|((u?d:a)<<7))<<16);
            FOR_UNROLL(uint t=0;t<N;t++) sums[t]+=dot(w,x[t*k+h]);
        }
    }
    FOR_UNROLL(uint t=0;t<N;t++){
        float v=simd_sum(sums[t]);
        if(!l) y[t*cfg[1]+row]=v;
    }
}
#define LBF11(name,N) kernel void name(constant uint *cfg,device const uint *low,device const ushort *lo, \
    device const uchar *hi,device const uint *meta,device const uchar *exc,device const float4 *x,F y,ID,LANE){ \
    compact11<N>(cfg,low,lo,hi,meta,exc,x,y,i,l); }
LBF11(compact11_mv,1)
LBF11(compact11_verify,4)
