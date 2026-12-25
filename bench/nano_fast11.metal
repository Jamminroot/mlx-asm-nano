// Lossless BF16 for matrices with near-dead input columns. packed_pair's
// 12-bit tiles plus one exponent offset per column: e=base[tile]+col[j]+code.
// The offsets are shared by all rows, so they stay in cache next to x.
// Tiles that still span more than 16 exponents (base 255) read BF16.
template<uint N>
inline void col12(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                  device const uint *lo,device const ushort *hi,device const uchar *base,
                  device const uchar4 *col,uint i,ushort l){
    uint row=i/32,k=c[0]/4;
    float sums[N]={};
    for(uint at=0;at<k;at+=64){
        uint b=row*k+at;
        FOR_UNROLL(uint r=0;r<2;r++){
            uint j=at+l+r*32,index=b+l+32*r;
            ushort start=base[b/32+r];
            ushort4 m=as_type<ushort4>(short4(as_type<char4>(lo[index])))&0x807f;
            ushort4 e=(ushort4(hi[index])>>ushort4(0,4,8,12))&15;
            // Exponents add modulo 256; bits above the field are masked off.
            ushort4 val=m|(((e+start+ushort4(col[j]))<<7)&0x7f80);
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
#define COL12(name,N) kernel void name(constant uint *c,device const ushort4 *w,device const float4 *x,F y, \
    device const uint *lo,device const ushort *hi,device const uchar *base,device const uchar4 *col,ID,LANE){ \
    col12<N>(c,w,x,y,lo,hi,base,col,i,l); }
COL12(col12_mv,1)
COL12(col12_verify,4)
#undef COL12
// Rows output rows per SIMD group share every activation and column load. As in
// row12, each output keeps dense<1>'s order. raw: BF16 control.
struct FastSource { device const ushort4 *w; device const uint *lo; device const ushort *hi;
                    device const uchar *base; device const uchar4 *col; };
enum FastFormat { FAST_RAW, FAST_TILE, FAST_ESCAPE };
template<FastFormat P>
inline float4 fast_weight(thread const FastSource &s,uint at,ushort4 col){
    if(P==FAST_RAW) return as_type<float4>(uint4(s.w[at])<<16);
    ushort h=s.hi[at],start=P==FAST_TILE?s.base[at/32]:0;
    ushort4 m=as_type<ushort4>(short4(as_type<char4>(s.lo[at])))&0x807f;
    ushort4 val=m|((((ushort4(h)>>ushort4(0,4,8,12))&15)+start+col)<<7&0x7f80);
    // Escape: a nibble of 15 sends its group of four weights to BF16.
    if(P==FAST_TILE?start==255:(h&(h>>1)&(h>>2)&(h>>3)&0x1111)!=0) val=s.w[at];
    return as_type<float4>(uint4(val)<<16);
}
template<FastFormat P,uint N,uint Rows>
inline void fast_rows(constant uint *c,FastSource s,device const float4 *x,F y,uint i,ushort l){
    uint row=i/32*Rows,k=c[0]/4;
    float sums[N*Rows]={};
    for(uint j=l;j<k;j+=32){
        ushort4 col=P==FAST_RAW?ushort4(0):ushort4(s.col[j]);
        float4 in[N];
        FOR_UNROLL(uint t=0;t<N;t++) in[t]=x[t*k+j];
        FOR_UNROLL(uint r=0;r<Rows;r++){
            float4 v=fast_weight<P>(s,(row+r)*k+j,col);
            FOR_UNROLL(uint t=0;t<N;t++) sums[r*N+t]+=dot(v,in[t]);
        }
    }
    FOR_UNROLL(uint r=0;r<Rows;r++) FOR_UNROLL(uint t=0;t<N;t++){
        float v=simd_sum(sums[r*N+t]);
        if(!l) y[t*c[2]+row+r]=v;
    }
}
#define FAST(name,P,N,Rows) kernel void name(constant uint *c,device const ushort4 *w,device const float4 *x,F y, \
    device const uint *lo,device const ushort *hi,device const uchar4 *col,device const uchar *base,ID,LANE){ \
    fast_rows<P,N,Rows>(c,FastSource{w,lo,hi,base,col},x,y,i,l); }
FAST(raw16x2_mv,FAST_RAW,1,2) FAST(raw16x2_verify,FAST_RAW,4,2)
FAST(raw16x4_mv,FAST_RAW,1,4) FAST(raw16x4_verify,FAST_RAW,4,4)
FAST(tile12x2_mv,FAST_TILE,1,2) FAST(tile12x2_verify,FAST_TILE,4,2)
FAST(tile12x4_mv,FAST_TILE,1,4) FAST(tile12x4_verify,FAST_TILE,4,4)
FAST(esc12x1_mv,FAST_ESCAPE,1,1) FAST(esc12x1_verify,FAST_ESCAPE,4,1)
FAST(esc12x2_mv,FAST_ESCAPE,1,2) FAST(esc12x2_verify,FAST_ESCAPE,4,2)
FAST(esc12x4_mv,FAST_ESCAPE,1,4) FAST(esc12x4_verify,FAST_ESCAPE,4,4)
#undef FAST
