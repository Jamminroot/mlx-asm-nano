// NANO_QUANT: smaller dense weights for decoding. Symmetric groups of 32
// weights share one half scale, stored times 1024 (times 64 for 4 bits,
// whose nibbles are read as 16*q) so that it stays a normal half.
// A word holds eight 4-bit weights: low nibbles are weights 0-3, high 4-7.
template<int Bits>
kernel void quant_pack(device const ushort *w,device uint *q,device half *scale,ID,LANE){
    float v=as_type<float>(uint(w[i])<<16),peak=simd_max(abs(v)),s=peak/127.f;
    if(Bits==4){
        // The largest weight maps to -8 or a little inside; refit by least
        // squares and keep the scale with the smallest squared error.
        float low=simd_min(v),high=simd_max(v),top=-low>=high?low:high,best=INFINITY;
        for(int k=0;k<32 && peak>0;k++){
            float t=top/(-8.5f+.125f*k),z=clamp(rint(v/t),-8.f,7.f);
            float zz=simd_sum(z*z),fit=zz>0?simd_sum(z*v)/zz:t;
            z=clamp(rint(v/fit),-8.f,7.f);
            float err=v-fit*z;err=simd_sum(err*err);
            if(err<best){best=err;s=fit;}
        }
    }
    half stored=half(s*(Bits==4?64.f:1024.f));
    s=float(stored)/(Bits==4?64.f:1024.f);
    int z=s!=0?int(clamp(rint(v/s),Bits==4?-8.f:-127.f,Bits==4?7.f:127.f)):0;
    if(!l) scale[i/32]=stored;
    uint at=i/32*(Bits==4?4:8);
    if(Bits==4){
        uint part=uint(z&15)<<((l%4)*8+(l%8)/4*4);
        for(ushort k=0;k<4;k++){uint word=simd_or(l/8==k?part:0u);if(!l) q[at+k]=word;}
    }else{
        uint part=uint(z&255)<<((l%4)*8);
        for(ushort k=0;k<8;k++){uint word=simd_or(l/4==k?part:0u);if(!l) q[at+k]=word;}
    }
}
template [[host_name("quant8_pack")]] kernel void quant_pack<8>(device const ushort *,device uint *,device half *,ID,LANE);
template [[host_name("quant4_pack")]] kernel void quant_pack<4>(device const ushort *,device uint *,device half *,ID,LANE);
template<int Bits,uint N,uint Rows>
inline void quant_dense(uint width,uint stride,device const uint *q,device const half *scale,
                        device const float4 *x,F y,uint row,ushort l){
    uint k=width/8;
    float sums[N*Rows]={};
    for(uint j=l;j<k;j+=32){
        float4 a[N],b[N];
        FOR_UNROLL(uint t=0;t<N;t++){a[t]=x[t*k*2+2*j];b[t]=x[t*k*2+2*j+1];}
        FOR_UNROLL(uint r=0;r<Rows;r++){
            uint at=(row+r)*k+j;
            float s=scale[at/4];
            float4 u,v;
            if(Bits==4){
                uint z=q[at];
                u=float4(as_type<char4>((z<<4)&0xf0f0f0f0u))*s;
                v=float4(as_type<char4>(z&0xf0f0f0f0u))*s;
            }else{
                uint2 z=((device const uint2 *)q)[at];
                u=float4(as_type<char4>(z.x))*s;v=float4(as_type<char4>(z.y))*s;
            }
            FOR_UNROLL(uint t=0;t<N;t++) sums[r*N+t]+=dot(u,a[t])+dot(v,b[t]);
        }
    }
    FOR_UNROLL(uint r=0;r<Rows;r++) FOR_UNROLL(uint t=0;t<N;t++){
        float out=simd_sum(sums[r*N+t]);
        if(!l) y[t*stride+row+r]=out*(1.f/1024.f);
    }
}
// Same bindings as esc12_*: the unused ones stay bound.
template<int Bits,uint N>
kernel void quant_mv(constant uint *c,device const ushort4 *,device const float4 *x,F y,
                     device const uint *q,device const half *scale,ID,LANE){
    quant_dense<Bits,N,2>(c[0],c[2],q,scale,x,y,i/32*2,l);
}
// packed_gates bindings: the 1536 gates, then the two narrow projections.
template<int Bits,uint N>
kernel void quant_gates(device const uint *q,device const ushort4 *,device const float4 *x,F y,
                        device const ushort4 *wa,F a,device const ushort4 *wb,F b,ID,LANE){
    uint row=i/32;
    if(row<1536) quant_dense<Bits,N,1>(3072,1536,q,(device const half *)(q+1536*768),x,y,row,l);
    else if(row<1560) dense<N>(gate_dims+3,wa,x,a,row-1536,l);
    else dense<N>(gate_dims+6,wb,x,b,row-1560,l);
}
#define QUANT(B,N,mv,gates) \
template [[host_name(mv)]] kernel void quant_mv<B,N>(constant uint *,device const ushort4 *,device const float4 *,F, \
    device const uint *,device const half *,ID,LANE); \
template [[host_name(gates)]] kernel void quant_gates<B,N>(device const uint *,device const ushort4 *,device const float4 *,F, \
    device const ushort4 *,F,device const ushort4 *,F,ID,LANE);
QUANT(8,1,"quant8_mv","quant8_gates") QUANT(8,4,"quant8_verify","quant8_gates4")
QUANT(4,1,"quant4_mv","quant4_gates") QUANT(4,4,"quant4_verify","quant4_gates4")
#undef QUANT
