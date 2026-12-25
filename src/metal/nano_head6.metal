// Keep the drafter's first 65536 INT8 rows. For other rows, pack four
// signed 6-bit codes into three coalesced streams, 512 weights per scale.
// The screen never emits target probabilities: BF16 still scores survivors.
kernel void h6_pack(device const bfloat4 *w,device uint *q,device float2 *bounds,F scales,ID,LANE){
    uint row=i/32;
    w+=(row+65536)*768+l;
    q+=row*576+l;
    float norm=0,err=0;
    for(uint j=0;j<6;j++){
        float4 a[4];float peak=0;
        FOR_UNROLL(uint t=0;t<4;t++){
            float4 v=float4(w[j*128+t*32]);
            a[t]=v;norm+=dot(v,v);
            peak=max(peak,max(max(abs(v.x),abs(v.y)),max(abs(v.z),abs(v.w))));
        }
        float scale=max(simd_max(peak)/31.f,1e-20f);
        if(!l) scales[row*6+j]=scale;
        uint z[4];
        FOR_UNROLL(uint t=0;t<4;t++){
            char4 v=char4(rint(a[t]/scale));
            z[t]=as_type<uint>(v)&0x3f3f3f3f;
            float4 d=a[t]-scale*float4(v);err+=dot(d,d);
        }
        FOR_UNROLL(uint t=0;t<3;t++) q[j*96+t*32]=(z[t]<<2)|((z[3]>>(2*t))&0x03030303);
    }
    float e=sqrt(simd_sum(err))*1.001f+sqrt(simd_sum(norm))*0.0001f;
    if(!l) bounds[row+65536]=float2(1,e);
}
template<uint N>
inline void h6_dot(device const uint *q,R scales,device const float4 *x,F z,uint i,ushort l){
    uint row=i/32;
    q+=row*576+l;
    float sums[N]={};
    for(uint j=0;j<6;j++){
        uint a=q[j*96],b=q[j*96+32],c=q[j*96+64];
        uint d=((a&0x03030303)<<2)|((b&0x03030303)<<4)|((c&0x03030303)<<6);
        float4 w[4]={float4(as_type<char4>(a)>>2),float4(as_type<char4>(b)>>2),
                     float4(as_type<char4>(c)>>2),float4(as_type<char4>(d)>>2)};
        FOR_UNROLL(uint t=0;t<N;t++){
            float s=0;
            FOR_UNROLL(uint u=0;u<4;u++) s+=dot(w[u],x[t*768+j*128+u*32+l]);
            sums[t]+=s*scales[row*6+j];
        }
    }
    FOR_UNROLL(uint t=0;t<N;t++){
        float v=simd_sum(sums[t]);
        if(!l) z[t*262144+row+65536]=v;
    }
}
kernel void h6_one(device const uint *q,R scales,device const float4 *x,F z,ID,LANE){
    h6_dot<1>(q,scales,x,z,i,l);
}
kernel void h6_four(device const uint *q,R scales,device const float4 *x,F z,ID,LANE){
    h6_dot<4>(q,scales,x,z,i,l);
}

// Track one promising index per chunk. Any exact logit is a valid lower
// bound, even if the approximate argmax is not the actual winning token.
kernel void h6_cut(R z,device const float2 *bounds,R x,R margin,F cut,GRID,LANE){
    uint i=grid.x%256,chunk=grid.x/256;
    x+=grid.y*3072;z+=grid.y*262144;
    threadgroup float tmp[8];
    threadgroup uint winner[8];
    float sum=0;
    for(uint j=i;j<3072;j+=256) sum+=x[j]*x[j];
    sum=simd_sum(sum);
    if(!l) tmp[i/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm=sqrt(simd_sum(l<8?tmp[l]:0.f))*1.001f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lower=-INFINITY;
    uint best=grid.x;
    for(uint j=grid.x;j<262144;j+=65536){
        float v=z[j]-norm*bounds[j].y;
        if(v>lower){lower=v;best=j;}
    }
    float peak=simd_max(lower);
    best=simd_min(lower==peak?best:262144u);
    if(!l){tmp[i/32]=peak;winner[i/32]=best;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v=l<8?tmp[l]:-INFINITY;
    peak=simd_max(v);
    best=simd_min(l<8 && v==peak?winner[l]:262144u);
    if(!i){
        if(!chunk) cut[2*grid.y]=norm;
        cut[8+grid.y*256+chunk]=peak;
        cut[1032+grid.y*256+chunk]=float(best);
    }
}
kernel void h6_merge(F cut,device const ushort4 *w,device const float4 *x,R margin,GRID,LANE){
    threadgroup float tmp[8];
    threadgroup uint winner[8];
    uint i=grid.x,off=grid.y*256+i;
    float v=cut[8+off],peak=simd_max(v);
    uint best=simd_min(v==peak?uint(cut[1032+off]):262144u);
    if(!l){tmp[i/32]=peak;winner[i/32]=best;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(i>=32) return;
    v=l<8?tmp[l]:-INFINITY;
    peak=simd_max(v);
    best=simd_min(l<8 && v==peak?winner[l]:262144u);
    float sum=0;
    for(uint j=l;j<768;j+=32)
        sum+=dot(as_type<float4>(uint4(w[min(best,262143u)*768+j])<<16),x[grid.y*768+j]);
    float exact=simd_sum(sum);
    if(!i) cut[2*grid.y+1]=fma(margin[0],margin[1],max(peak,exact))-0.0001f;
}
