// Prompt projection with the arithmetic of bf_mv. Append after nano.metal.
// A SIMD group computes M matrix rows for N tokens: one weight load serves N
// dots and one input load serves M. Every (row, token) sum keeps dense<1>'s
// order: lane l adds dot(w[j],x[j]) for j=l,l+32,..., then one simd_sum.
template<uint M,uint N>
kernel void dense_exact(constant uint *c,device const ushort4 *w,device const float4 *x,F y,GRID,LANE){
    uint k=c[0]/4,row=grid.x/32*M;
    w+=row*k;x+=grid.y*N*k;y+=grid.y*N*c[2]+row;
    float sums[M*N]={};
    for(uint j=l;j<k;j+=32){
        float4 v[M];
        FOR_UNROLL(uint m=0;m<M;m++) v[m]=as_type<float4>(uint4(w[m*k+j])<<16);
        FOR_UNROLL(uint t=0;t<N;t++){
            float4 in=x[t*k+j];
            FOR_UNROLL(uint m=0;m<M;m++) sums[t*M+m]+=dot(v[m],in);
        }
    }
    FOR_UNROLL(uint t=0;t<N;t++) FOR_UNROLL(uint m=0;m<M;m++){
        float out=simd_sum(sums[t*M+m]);
        if(!l) y[t*c[2]+m]=out;
    }
}
#define DENSE_EXACT(M,N) template [[host_name("dense_exact" #M "x" #N)]] kernel void dense_exact<M,N>( \
    constant uint *,device const ushort4 *,device const float4 *,F,GRID,LANE);
DENSE_EXACT(4,8)
#ifdef NANO_DENSE_VARIANTS
DENSE_EXACT(2,8) DENSE_EXACT(3,8) DENSE_EXACT(4,4) DENSE_EXACT(4,16)
DENSE_EXACT(6,4) DENSE_EXACT(6,8) DENSE_EXACT(8,4) DENSE_EXACT(8,8) DENSE_EXACT(2,16)
#endif
#undef DENSE_EXACT
