// Exact dense decode with more rows per SIMD group and small threadgroups.
// Two or four output rows share every activation load; each output keeps
// dense<1>'s accumulator order. Append after nano.metal. 12-bit planes as
// pack_bf (tile: one exponent base per 128 weights) or esc12_pack (one base
// per input column, nibble 15 reads the original four weights).
// QUAD layout: tile j of rows 4r..4r+3 is contiguous in both planes, so a
// SIMD group reads one 512-byte and one 256-byte run per step.
enum OdFormat { OD_TILE, OD_ESC };
inline uint od_index(bool quad,uint row,uint j,uint k){ // k and j in float4 units
    return quad?row/4*4*k+j/32*128+row%4*32+j%32:row*k+j;
}
template<OdFormat P,bool Quad,uint Rows,uint N>
kernel void od_dense(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                     device const uint *lo,device const ushort *hi,device const uchar *base,ID,LANE){
    uint row=i/32*Rows,k=c[0]/4;
    float sums[Rows*N]={};
    for(uint j=l;j<k;j+=32){
        float4 in[N];
        FOR_UNROLL(uint t=0;t<N;t++) in[t]=x[t*k+j];
        ushort4 col=P==OD_ESC?ushort4(((device const uchar4 *)base)[j]):ushort4(0);
        FOR_UNROLL(uint r=0;r<Rows;r++){
            uint at=od_index(Quad,row+r,j,k);
            ushort h=hi[at],start=P==OD_TILE?base[at/32]:0;
            ushort4 v=(as_type<ushort4>(short4(as_type<char4>(lo[at])))&0x807f)|
                      ((col+start+((ushort4(h)>>ushort4(0,4,8,12))&15))<<7);
            if(P==OD_TILE?start==255:(h&(h>>1)&(h>>2)&(h>>3)&0x1111)!=0) v=w[(row+r)*k+j];
            float4 val=as_type<float4>(uint4(v)<<16);
            FOR_UNROLL(uint t=0;t<N;t++) sums[r*N+t]+=dot(val,in[t]);
        }
    }
    FOR_UNROLL(uint r=0;r<Rows;r++) FOR_UNROLL(uint t=0;t<N;t++){
        float out=simd_sum(sums[r*N+t]);
        if(!l) y[t*c[2]+row+r]=out;
    }
}
#define OD_KERNEL(name,P,Quad,Rows,N) template [[host_name(name)]] kernel void od_dense<P,Quad,Rows,N>( \
    constant uint *,device const ushort4 *,device const float4 *,F,device const uint *,device const ushort *, \
    device const uchar *,ID,LANE);
OD_KERNEL("od_tile2_mv",OD_TILE,false,2,1) OD_KERNEL("od_tile2_verify",OD_TILE,false,2,4)
OD_KERNEL("od_tile4_mv",OD_TILE,false,4,1) OD_KERNEL("od_tile4_verify",OD_TILE,false,4,4)
OD_KERNEL("od_tileq_mv",OD_TILE,true,4,1) OD_KERNEL("od_tileq_verify",OD_TILE,true,4,4)
OD_KERNEL("od_esc2_mv",OD_ESC,false,2,1) OD_KERNEL("od_esc2_verify",OD_ESC,false,2,4)
OD_KERNEL("od_esc4_mv",OD_ESC,false,4,1) OD_KERNEL("od_esc4_verify",OD_ESC,false,4,4)
OD_KERNEL("od_escq_mv",OD_ESC,true,4,1) OD_KERNEL("od_escq_verify",OD_ESC,true,4,4)
#undef OD_KERNEL
// pack_bf and esc12_pack writing either layout. pack_tile computes the base
// of its tile; pack_esc reads the column bases. One argument order for both.
template<OdFormat P,bool Quad>
kernel void od_pack(constant uint *c,device const ushort4 *w,device uint *lo,device ushort *hi,
                    device uchar *base,ID,LANE){
    uint k=c[0]/4,at=od_index(Quad,i/k,i%k,k);
    ushort4 v=w[i],e=(v>>7)&255,d;
    if(P==OD_TILE){
        ushort low=simd_min(min(min(e.x,e.y),min(e.z,e.w)));
        ushort high=simd_max(max(max(e.x,e.y),max(e.z,e.w)));
        if(!l) base[at/32]=high-low>15?255:low;
        d=(e-low)&15;
    }else d=min(ushort4(e-ushort4(((device const uchar4 *)base)[i%k])),ushort4(15));
    lo[at]=as_type<uint>(uchar4((v&127)|((v>>8)&128)));
    hi[at]=d.x|(d.y<<4)|(d.z<<8)|(d.w<<12);
}
#define OD_PACK(name,P,Quad) template [[host_name(name)]] kernel void od_pack<P,Quad>( \
    constant uint *,device const ushort4 *,device uint *,device ushort *,device uchar *,ID,LANE);
OD_PACK("od_pack_tile",OD_TILE,false) OD_PACK("od_pack_tileq",OD_TILE,true)
OD_PACK("od_pack_esc",OD_ESC,false) OD_PACK("od_pack_escq",OD_ESC,true)
#undef OD_PACK
