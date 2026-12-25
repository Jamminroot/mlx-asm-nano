// Single-row Preview nextn adapter, following the mlx-asm-quality probe.
// Linear verification may write a rejected suffix. Only the accepted
// prefix advances mtpCount; subsequent target steps overwrite the rest.
kernel void mtp_linear_hc(R s,R w,R norm,F x,F ring,constant uint2 *p,constant uint &capacity,GRID){
    threadgroup float a[8];
    read_hc_row<true>(s,w,norm,x,ring+((p[0].y+grid.y)%capacity)*3072,grid,a);
}
// Replace DFlash tap compaction in the commit wave. Source rows follow
// the accepted path, which may jump directly from root to sibling.
kernel void mtp_gather(device const uint4 *hidden,device uint4 *ring,constant uint2 *p,
                       device const uint *ctl,constant uint &capacity,ID){
    for(uint j=0;j<ctl[24];j++)
        ring[((p[0].y+j)%capacity)*768+i]=hidden[ctl[20+j]*768+i];
}
kernel void mtp_input(device const bfloat *emb,R hidden,R en,R hn,F x,constant uint2 &p,ID){
    float e[12],h[12],se=0,sh=0;
    for(uint j=0;j<12;j++){
        uint t=i+j*256;
        e[j]=float(emb[p.x*3072+t]);h[j]=hidden[t];
        se+=e[j]*e[j];sh+=h[j]*h[j];
    }
    threadgroup float a[8],b[8];
    float re=inv_rms(se,3072,i,a),rh=inv_rms(sh,3072,i,b);
    for(uint j=0;j<12;j++){
        uint t=i+j*256;
        x[t]=e[j]*re*en[t];x[3072+t]=h[j]*rh*hn[t];
    }
}
kernel void mtp_norm(R x,R w,F y,ID){
    float sum=0;
    for(uint t=i;t<3072;t+=256) sum+=x[t]*x[t];
    threadgroup float a[8];
    float r=inv_rms(sum,3072,i,a);
    for(uint t=i;t<3072;t+=256) y[t]=x[t]*r*w[t];
}
kernel void mtp_add(R x,R y,R z,F out,ID){out[i]=x[i]+(y[i]+z[i]);}
// 64 peaks from the short 65536-entry head. Break ties by Tekken ID.
kernel void mtp_pick(device const float2 *peaks,device uint2 *next,device uint2 *p,LANE){
    float2 a=peaks[l],b=peaks[l+32];
    float m=simd_max(max(a.x,b.x));
    uint id=simd_min(a.x==m?uint(a.y):b.x==m?uint(b.y):65536u);
    if(!l){next[1]=uint2(id,next[0].y+1);p[1].x=id;}
}
// Only the winning tile can hide a runner-up behind the first pick.
kernel void mtp_fork(device const float2 *peaks,device uint2 *next,device uint2 *p,R z,LANE){
    float2 a=peaks[l],b=peaks[l+32];
    float m=simd_max(max(a.x,b.x));
    uint id=simd_min(a.x==m?uint(a.y):b.x==m?uint(b.y):65536u);
    if(uint(a.y)==id) a.x=-INFINITY;
    if(uint(b.y)==id) b.x=-INFINITY;
    float best=max(a.x,b.x);
    uint second=uint(a.x>=b.x?a.y:b.y);
    uint base=id&~1023u;
    for(uint j=base+l;j<base+1024;j+=32){
        float v=z[j];
        if(j!=id && (v>best || (v==best && j<second))){best=v;second=j;}
    }
    float peak=simd_max(best);
    second=simd_min(best==peak?second:65536u);
    if(!l){
        next[1]=uint2(id,next[0].y+1);
        p[1].x=id;p[3].x=second;
    }
}
