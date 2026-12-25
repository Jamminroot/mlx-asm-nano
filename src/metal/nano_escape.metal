// One group per 16 columns. Choose a 15-exponent window for every column;
// ties prefer the lower base. No weight is rounded or permuted.
kernel void esc12_columns(constant uint *c,device const ushort *w,device uchar *col,
                          uint g [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
    threadgroup atomic_uint hist[16*256];
    threadgroup uint best[256];
    for(uint i=t;i<4096;i+=256) atomic_store_explicit(hist+i,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j=t%16,l=t/16,b=j*256;
    for(uint i=l;i<c[1];i+=16){
        uint e=(w[i*c[0]+16*g+j]>>7)&255;
        atomic_fetch_add_explicit(hist+b+e,1,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint start=l*16,sum=0,win=0;
    for(uint i=start;i<start+15;i++) sum+=atomic_load_explicit(hist+b+i,memory_order_relaxed);
    win=(sum<<8)|(255-start);
    for(uint i=start+1;i<min(start+16,242u);i++){
        sum-=atomic_load_explicit(hist+b+i-1,memory_order_relaxed);
        sum+=atomic_load_explicit(hist+b+i+14,memory_order_relaxed);
        win=max(win,(sum<<8)|(255-i));
    }
    best[t]=win;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!l){
        for(uint i=1;i<16;i++) win=max(win,best[i*16+j]);
        col[16*g+j]=uchar(255-(win&255));
    }
}
kernel void esc12_pack(constant uint *c,device const ushort4 *w,device uint *lo,device ushort *hi,
                       device const uchar4 *col,ID){
    ushort4 v=w[i];
    lo[i]=as_type<uint>(uchar4((v&127)|((v>>8)&128)));
    ushort4 d=min(ushort4(((v>>7)&255)-ushort4(col[i%(c[0]/4)])),ushort4(15));
    hi[i]=d.x|(d.y<<4)|(d.z<<8)|(d.w<<12);
}
// Paired output rows, as in bench/nano_fast11.metal. Escape the entire
// four-weight load if any nibble is 15. Both accumulators keep dot order.
template<uint N>
inline void esc12(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                  device const uint *lo,device const ushort *hi,device const uchar4 *col,uint i,ushort l){
    uint row=i/32*2,k=c[0]/4;
    float sums[N*2]={};
    for(uint j=l;j<k;j+=32){
        ushort4 start=ushort4(col[j]);
        FOR_UNROLL(uint r=0;r<2;r++){
            uint at=(row+r)*k+j;
            ushort h=hi[at];
            ushort4 m=as_type<ushort4>(short4(as_type<char4>(lo[at])))&0x807f;
            ushort4 v=m|((start+((ushort4(h)>>ushort4(0,4,8,12))&15))<<7);
            if(h&(h>>1)&(h>>2)&(h>>3)&0x1111) v=w[at];
            float4 val=as_type<float4>(uint4(v)<<16);
            FOR_UNROLL(uint t=0;t<N;t++) sums[r*N+t]+=dot(val,x[t*k+j]);
        }
    }
    FOR_UNROLL(uint r=0;r<2;r++) FOR_UNROLL(uint t=0;t<N;t++){
        float out=simd_sum(sums[r*N+t]);
        if(!l) y[t*c[2]+row+r]=out;
    }
}
#define ESC12(name,N) kernel void name(constant uint *c,device const ushort4 *w,device const float4 *x,F y, \
     device const uint *lo,device const ushort *hi,device const uchar4 *col,ID,LANE){ \
     esc12<N>(c,w,x,y,lo,hi,col,i,l); }
ESC12(esc12_mv,1)
ESC12(esc12_verify,4)
#undef ESC12
