// Verifier-only LBF12: specialize the common width and optionally fold
// the elementwise FFN activation into the same dispatch.
template<bool Fixed,bool Act>
inline void vd_dot(constant uint *cfg,device const ushort4 *w,device const float4 *x,F y,
                   device const uint *lo,device const ushort *hi,device const uchar *base,uint i,ushort l){
    uint row=i/32,k=Fixed?768:cfg[0]/4;
    float acc[4]={};
    #pragma clang loop unroll(disable)
    for(uint j=l;j<k;j+=32){
        uint b=row*k+j;
        ushort start=base[b/32];
        ushort4 mant=as_type<ushort4>(short4(as_type<char4>(lo[b])))&0x807f;
        ushort4 e=start+((ushort4(hi[b])>>ushort4(0,4,8,12))&15);
        ushort4 bits=mant|(e<<7);
        if(start==255) bits=w[b];
        float4 v=as_type<float4>(uint4(bits)<<16);
        FOR_UNROLL(uint t=0;t<4;t++) acc[t]+=dot(v,x[t*k+j]);
    }
    FOR_UNROLL(uint t=0;t<4;t++){
        float a=simd_sum(acc[t]);
        if(!l){
            if(Act){
                a=max(0.f,16*tanh(a/16.f));
                a*=a;
            }
            y[t*cfg[2]+row]=a;
        }
    }
}
#define VD(name,K,A) kernel void name(constant uint *cfg,device const ushort4 *w,device const float4 *x,F y, \
    device const uint *lo,device const ushort *hi,device const uchar *base,ID,LANE){ \
    vd_dot<K,A>(cfg,w,x,y,lo,hi,base,i,l); }
VD(vd_fixed,true,false)
VD(vd_act,true,true)
VD(vd_dynamic,false,false)
#undef VD
