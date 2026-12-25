kernel void zero_stats(R x,device atomic_uint *stats,constant uint2 &cfg,ID,LANE){
    uint zero=uint(x[i]==0.f);
    uint count=simd_sum(zero);
    uint group=simd_sum(uint(!((i%4)) && all(((device const float4 *)x)[i/4]==float4(0))));
    if(!l){
        stats+=cfg.x*4;
        atomic_fetch_add_explicit(stats,1u,memory_order_relaxed);
        atomic_fetch_add_explicit(stats+1,count,memory_order_relaxed);
        atomic_fetch_add_explicit(stats+2,uint(count==32),memory_order_relaxed);
        atomic_fetch_add_explicit(stats+3,group,memory_order_relaxed);
    }
}
kernel void ane_input(BR src,device half *dst,ID){
    dst[(i%3072)*16+i/3072]=half(float(src[i]));
}
kernel void ane_sum(BW y,device const half *src,ID){
    y[i]=bfloat(float(y[i])+float(src[(i%3072)*16+i/3072]));
}
// One 64-byte row per channel, including padding, for the ANE layout.
kernel void ane_pack_context(BR src,device half *dst,ID){
    dst[(i%15360)*32+i/15360]=half(float(src[i]));
}
kernel void ane_gather_context(device const half *src,device const uint *ctl,
                               BW k,BW v,constant uint2 &cfg,ID){
    uint row=i/1024, j=i%1024;
    if(row>=ctl[24]){
        k[i]=v[i]=bfloat(0.f);
        return;
    }
    uint off=(cfg.y*2048+j)*32+ctl[20+row];
    k[i]=bfloat(float(src[off]));
    v[i]=bfloat(float(src[off+1024*32]));
}
