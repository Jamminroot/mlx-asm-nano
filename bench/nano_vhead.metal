// Verifier output head, four rows, 262144 tokens, in three stages:
//   1. 4-bit codes of every row on the M5 matrix units (int8 x int4 -> int32,
//      exact arithmetic), 403 MB instead of 654 MB of INT8/INT6;
//   2. two more bits per weight, only for rows stage 1 cannot reject;
//   3. the BF16 dot product of head_exact for what is left.
// h6_cut and h6_merge set the threshold as before. Probabilities still come
// from the BF16 weights; the codes only reject impossible tokens.
//
// Bound. Columns are balanced by c: v = w*c, y = x/c, w.x = v.y. One scale per
// row: v = s*q + d, and v = s*(q + (f+.5)/4) + e with f in -2..1. The input is
// y = r*(128*hi+lo) + u with |u| <= r/2 per element, r = max|y|/16256, so
// |u| <= 0.00171*|y|. Hence
//   |v.y - s*r*q.(128*hi+lo)| <= |d||y| + 0.00171*(|v|+|d|)*|y|,
// and with the correction s*(f+.5)/4 . y the same with |e| for the first |d|.
// The rest of the margins covers FP32 rounding, also of the BF16 product.
constant uint vhead_dims[3]={3072,262144,262144};
kernel void vhead_pack(device const bfloat4 *w,device const float4 *c,device ushort *q,device uint *rest,
                       device float2 *bounds,F fine,ID,LANE){
    uint row=i/32;
    w+=row*768;q+=row*768;rest+=row*192;
    float peak=0,norm=0;
    for(uint j=l;j<768;j+=32){
        float4 v=float4(w[j])*c[j],a=abs(v);
        peak=max(peak,max(max(a.x,a.y),max(a.z,a.w)));
        norm+=dot(v,v);
    }
    peak=max(simd_max(peak),1e-20f);norm=simd_sum(norm);
    // Clipping rare large weights costs less than a coarse step for all. The
    // weight of the 6-bit error trades stage 2 against stage 3.
    float best=INFINITY,scale=0,coarse=0,small=0;
    for(uint k=0;k<12;k++){
        float s=peak*(1.f-0.06f*k)/7.f,d=0,e=0;
        for(uint j=l;j<768;j+=32){
            float4 v=float4(w[j])*c[j],a=v-s*clamp(rint(v/s),-8.f,7.f);
            float4 b=a-s*.25f*(clamp(floor(a*4.f/s),-2.f,1.f)+.5f);
            d+=dot(a,a);e+=dot(b,b);
        }
        d=simd_sum(d);e=simd_sum(e);
        if(d+4.8f*e<best){best=d+4.8f*e;scale=s;coarse=d;small=e;}
    }
    for(uint b=0;b<6;b++){
        uint word=0;
        FOR_UNROLL(uint u=0;u<4;u++){
            uint j=(b*4+u)*32+l;
            float4 v=float4(w[j])*c[j],z=clamp(rint(v/scale),-8.f,7.f);
            float4 f=clamp(floor((v-scale*z)*4.f/scale),-2.f,1.f);
            uint4 n=uint4(int4(z))&15;
            q[j]=n.x|(n.y<<4)|(n.z<<8)|(n.w<<12);
            word|=as_type<uint>(uchar4(f+2.f))<<(2*u);
        }
        rest[b*32+l]=word;
    }
    coarse=sqrt(coarse);norm=sqrt(norm);
    if(!l){
        bounds[row]=float2(scale,coarse*1.004f+norm*0.0025f);
        fine[row]=sqrt(small)*1.001f+coarse*0.002f+norm*0.0022f;
    }
}
// Rows 0-3 of the matrix input hold the high digits, rows 4-7 the low ones.
kernel void vhead_quant(device const float4 *x,device const float4 *c,device float4 *y,device char4 *q,F scale,ID,LANE){
    uint row=i/32;
    x+=row*768;y+=row*768;q+=row*768;
    float peak=0;
    for(uint j=l;j<768;j+=32){
        float4 v=x[j]/c[j],a=abs(v);
        y[j]=v;
        peak=max(peak,max(max(a.x,a.y),max(a.z,a.w)));
    }
    float r=max(simd_max(peak),1e-20f)/16256.f;
    if(!l) scale[row]=r;
    for(uint j=l;j<768;j+=32){
        int4 v=int4(rint(clamp(x[j]/c[j]/r,-16256.f,16256.f))),hi=(v+64)>>7;
        q[j]=char4(hi);
        q[j+3072]=char4(v-hi*128);
    }
}
kernel void vhead_four(device uchar *w,device const float2 *bounds,device int8_t *x,
                       R scale,F z,uint g [[threadgroup_position_in_grid]],LANE){
    constexpr auto desc=matmul2d_descriptor(8,32,dynamic_length_v<int>,false,true);
    matmul2d<desc,execution_simdgroup> mul;
    using S=dextents<int,2>;
    auto a=tensor(x,S(3072,8));
    auto b=tensor<device int4b_format,S,tensor_inline>(w+ulong(g)*32*1536,S(3072,32));
    auto c=mul.get_destination_cooperative_tensor<decltype(a),decltype(b),int>();
    mul.run(a,b,c);
    threadgroup int digits[256];
    for(ushort i=0;i<c.get_capacity();i++) if(c.is_valid_element(i)){
        auto ix=c.get_multidimensional_index(i);
        digits[ix[1]*32+ix[0]]=c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row=g*32+l;
    FOR_UNROLL(uint t=0;t<4;t++)
        z[t*262144+row]=float(digits[t*32+l]*128+digits[(t+4)*32+l])*(bounds[row].x*scale[t]);
}
// Stages 2 and 3. One SIMD group screens 32 rows for all four inputs, then
// cooperates on the survivors; the extra bits are read once for all inputs.
kernel void vhead_exact(device const ushort4 *w,device const float4 *x,F z,device const float2 *bounds,
                        R cut,device const uint *rest,device const float4 *y,R fine,ID,LANE){
    uint mask[4],any=0;
    FOR_UNROLL(uint t=0;t<4;t++){
        bool keep=z[t*262144+i]+cut[2*t]*bounds[i].y>=cut[2*t+1];
        if(!keep) z[t*262144+i]=-INFINITY;
        mask[t]=simd_sum(keep?(1u<<l):0u);
        any|=mask[t];
    }
    while(any){
        uint k=ctz(any),row=(i&~31u)+k;
        any&=any-1;
        float s[4]={};
        for(uint b=0;b<6;b++){
            uint word=rest[row*192+b*32+l];
            FOR_UNROLL(uint u=0;u<4;u++){
                float4 v=float4(as_type<uchar4>((word>>(2*u))&0x03030303))-1.5f;
                FOR_UNROLL(uint t=0;t<4;t++) s[t]+=dot(v,y[t*768+(b*4+u)*32+l]);
            }
        }
        FOR_UNROLL(uint t=0;t<4;t++) s[t]=simd_sum(s[t]);
        for(uint t=0;t<4;t++) if((mask[t]>>k)&1){
            float v=simd_broadcast_first(z[t*262144+row]+s[t]*(bounds[row].x*.25f));
            if(v+cut[2*t]*fine[row]>=cut[2*t+1]) dense<1>(vhead_dims,w,x+t*768,z+t*262144,row,l);
            else if(!l) z[t*262144+row]=-INFINITY;
        }
    }
}
