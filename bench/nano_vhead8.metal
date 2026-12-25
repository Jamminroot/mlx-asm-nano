// Verifier output head, four rows: INT8 rows of all 262144 tokens on the M5
// matrix units, int8 x int8 -> int32, one 8 x 32 tile per SIMD group. The
// input is r*(128*hi+lo), so four inputs fill eight tile rows. h6_cut,
// h6_merge and head_exact follow unchanged. Bound as in nano_vhead.metal:
// |w.x - z| <= |d||x| + 0.00171*(|w|+|d|)*|x|, d = w - scale*q.
kernel void vhead8_pack(device const bfloat4 *w,device char4 *q,device float2 *bounds,ID,LANE){
    uint row=i/32;
    w+=row*768;q+=row*768;
    float peak=0,norm=0,err=0;
    for(uint j=l;j<768;j+=32){
        float4 v=float4(w[j]),a=abs(v);
        peak=max(peak,max(max(a.x,a.y),max(a.z,a.w)));
        norm+=dot(v,v);
    }
    float scale=max(simd_max(peak)/127.f,1e-20f);
    for(uint j=l;j<768;j+=32){
        float4 v=float4(w[j]);
        char4 z=char4(int4(rint(v/scale)));
        q[j]=z;
        v-=scale*float4(z);
        err+=dot(v,v);
    }
    float d=sqrt(simd_sum(err)),n=sqrt(simd_sum(norm));
    if(!l) bounds[row]=float2(scale,d*1.004f+n*0.0025f);
}
// Rows 0-3 of the matrix input hold the high digits, rows 4-7 the low ones.
kernel void vhead8_quant(device const float4 *x,device char4 *q,F scale,ID,LANE){
    uint row=i/32;
    x+=row*768;q+=row*768;
    float peak=0;
    for(uint j=l;j<768;j+=32){
        float4 a=abs(x[j]);
        peak=max(peak,max(max(a.x,a.y),max(a.z,a.w)));
    }
    float r=max(simd_max(peak),1e-20f)/16256.f;
    if(!l) scale[row]=r;
    for(uint j=l;j<768;j+=32){
        int4 v=int4(rint(clamp(x[j]/r,-16256.f,16256.f))),hi=(v+64)>>7;
        q[j]=char4(hi);
        q[j+3072]=char4(v-hi*128);
    }
}
kernel void vhead8_four(device int8_t *w,device const float2 *bounds,device int8_t *x,
                        R scale,F z,uint g [[threadgroup_position_in_grid]],LANE){
    constexpr auto desc=matmul2d_descriptor(8,32,dynamic_length_v<int>,false,true);
    matmul2d<desc,execution_simdgroup> mul;
    using S=dextents<int,2>;
    auto a=tensor(x,S(3072,8));
    auto b=tensor(w+ulong(g)*32*3072,S(3072,32));
    auto c=mul.get_destination_cooperative_tensor<decltype(a),decltype(b),int>();
    mul.run(a,b,c);
    threadgroup int digits[256];
    for(ushort i=0;i<c.get_capacity();i++) if(c.is_valid_element(i)){
        auto ix=c.get_multidimensional_index(i);
        digits[ix[1]*32+ix[0]]=c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row=g*32+l;
    // The high sum alone reaches 3072*127*127 = 2^25.6; times 128 needs FP32.
    FOR_UNROLL(uint t=0;t<4;t++)
        z[t*262144+row]=(float(digits[t*32+l])*128.f+float(digits[(t+4)*32+l]))*(bounds[row].x*scale[t]);
}
