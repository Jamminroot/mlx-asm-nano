// Interleave 2 or 4 consecutive tiles per SIMD lane. Each lane still
// accumulates the same float4 dots in the same order as packed_dense.
template<uint P>
inline void reorder(device const uint *lo,device const ushort *hi,device uint *l2,device ushort *h2,uint i){
    uint j=i/(32*P)*(32*P)+(i%32)*P+(i/32)%P;
    l2[j]=lo[i];h2[j]=hi[i];
}
kernel void zip2(device const uint *lo,device const ushort *hi,device uint *l2,device ushort *h2,ID){
    reorder<2>(lo,hi,l2,h2,i);
}
kernel void zip4(device const uint *lo,device const ushort *hi,device uint *l2,device ushort *h2,ID){
    reorder<4>(lo,hi,l2,h2,i);
}
template<uint N,uint P,bool zip,bool branch>
inline void dense_try(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                      device const uint *lo,device const ushort *hi,device const uchar *base,uint i,ushort l){
    uint row=i/32,k=c[0]/4;
    float sums[N]={};
    for(uint at=0;at<k;at+=32*P){
        uint b=row*k+at;
        FOR_UNROLL(uint r=0;r<P;r++){
            uint j=at+l+r*32;
            uint index=b+(zip?l*P+r:l+32*r);
            ushort start=base[b/32+r];
            ushort4 val;
            if(branch && start==255) val=w[row*k+j];
            else{
                ushort4 m=as_type<ushort4>(short4(as_type<char4>(lo[index])))&0x807f;
                ushort4 e=(ushort4(hi[index])>>ushort4(0,4,8,12))&15;
                val=m|((e+start)<<7);
                if(!branch && start==255) val=w[row*k+j];
            }
            float4 v=as_type<float4>(uint4(val)<<16);
            FOR_UNROLL(uint t=0;t<N;t++) sums[t]+=dot(v,x[t*k+j]);
        }
    }
    FOR_UNROLL(uint t=0;t<N;t++){
        float v=simd_sum(sums[t]);
        if(!l) y[t*c[2]+row]=v;
    }
}
#define TRY_DENSE(name,n,p,z,b) \
kernel void name(constant uint *c,device const ushort4 *w,device const float4 *x,F y, \
                 device const uint *lo,device const ushort *hi,device const uchar *base,ID,LANE){ \
    dense_try<n,p,z,b>(c,w,x,y,lo,hi,base,i,l); \
}
#define DENSE_SET(n) \
TRY_DENSE(test1_##n,n,1,false,false) \
TRY_DENSE(test2_##n,n,2,false,false) \
TRY_DENSE(test3_##n,n,2,true,false) \
TRY_DENSE(test4_##n,n,4,false,false) \
TRY_DENSE(test5_##n,n,4,true,false) \
TRY_DENSE(test6_##n,n,2,false,true)
DENSE_SET(1)
DENSE_SET(4)
