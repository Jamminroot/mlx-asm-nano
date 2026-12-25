// MoE prompt projections with the arithmetic of decode, driven by RouteMap.
// Append after nano.metal. Up to C routes to one expert share each MXFP4
// load and decode; block order and FMA chains are those of byte_block.
struct ExpertBlock { float4 d[8]; float scale; };
inline ExpertBlock expert_block(device const uchar *w){
    device const packed_uchar4 *p=(device const packed_uchar4 *)(w+1);
    ExpertBlock b;
    FOR_UNROLL(uint j=0;j<4;j++){
        uint bits=as_type<uint>(uchar4(p[j]));
        b.d[j]=byte_lo(bits);b.d[j+4]=byte_hi(bits);
    }
    b.scale=e8m0_to_fp32(w[0])*16384.f;
    return b;
}
inline float expert_dot(thread const float4 *x,thread const ExpertBlock &b,float sum){
#pragma METAL fp math_mode(safe)
    float s=word_dot(x[0],b.d[0]);
    s+=word_dot(x[1],b.d[1]);
    s+=word_dot(x[4],b.d[4]);
    s+=word_dot(x[2],b.d[2]);
    s+=word_dot(x[5],b.d[5]);
    s+=word_dot(x[3],b.d[3]);
    s+=word_dot(x[6],b.d[6]);
    s+=word_dot(x[7],b.d[7]);
    return sum+s*b.scale;
}
// Four output rows of one expert for C routes. K=768: up, K=4096: down.
template<uint K,uint N,uint C>
inline void expert_share(device const uchar *w,device const float4 *x,F y,device const uint *slots,uint row,ushort l){
    float s[C*4]={};
    for(uint b=l;b<K/32;b+=32){
        float4 in[C*8];
        FOR_UNROLL(uint c=0;c<C;c++){
            uint e=slots[c],at=(K==768?e/10:e)*(K/4)+b*8;
            FOR_UNROLL(uint j=0;j<8;j++) in[c*8+j]=x[at+j];
        }
        FOR_UNROLL(uint r=0;r<4;r++){
            ExpertBlock block=expert_block(w+((row+r)*(K/32)+b)*17);
            FOR_UNROLL(uint c=0;c<C;c++) s[c*4+r]=expert_dot(in+c*8,block,s[c*4+r]);
        }
    }
    FOR_UNROLL(uint c=0;c<C;c++) FOR_UNROLL(uint r=0;r<4;r++){
        float v=simd_sum(s[c*4+r]);
        if(!l){
            if(K==768){ v=max(0.f,tanh(v*.0625f)*16.f); v*=v; }
            y[slots[c]*N+row+r]=v;
        }
    }
}
template<uint K,uint N,uint C>
inline void expert_routes(device const uchar *w,device const float4 *x,F y,device const RouteMap *map,uint2 grid,ushort l){
    if(grid.y>=map->count) return;
    uint4 tile=map->tile[grid.y];
    device const uint *slots=map->slots+tile.y;
    uint row=grid.x/32*4,left=tile.z;
    w+=ulong(tile.x)*N*(K/32)*17;
    if(C>=4) for(;left>=4;left-=4,slots+=4) expert_share<K,N,4>(w,x,y,slots,row,l);
    for(;left>=2;left-=2,slots+=2) expert_share<K,N,2>(w,x,y,slots,row,l);
    if(left) expert_share<K,N,1>(w,x,y,slots,row,l);
}
#define EXPERT_EXACT(name,K,N,C) kernel void name(device const uchar *w,device const float4 *x,F y, \
    device const RouteMap *map,GRID,LANE){ expert_routes<K,N,C>(w,x,y,map,grid,l); }
EXPERT_EXACT(expert_exact_up2,768,4096,2)
#ifdef NANO_EXPERT_VARIANTS
EXPERT_EXACT(expert_exact_up4,768,4096,4)
EXPERT_EXACT(expert_exact_down2,4096,768,2)
EXPERT_EXACT(expert_exact_down4,4096,768,4)
#endif
#undef EXPERT_EXACT
