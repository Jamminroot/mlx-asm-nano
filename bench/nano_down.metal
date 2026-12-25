// Exact sparse MXFP4 down projection experiments. Appended to nano.metal and
// nano_sparse.metal by bench/nano_down.m; not part of the worker.
// Four E2M1 codes of a packed ushort land on two half2 with shared masks.
inline float4 sd_decode(ushort a){
    uint t=uint(a)|(uint(a)<<8);
    half2 u=as_type<half2>(((t<<9)&0x0e000e00u)|((t<<12)&0x80008000u));
    half2 v=as_type<half2>(((t<<5)&0x0e000e00u)|((t<<8)&0x80008000u));
    return float4(u.x,v.x,u.y,v.y);
}
// sp_scalar with T ranges of 128 output rows per thread: they share the mask
// walk and the input reads. LEAN skips the scales of empty blocks and applies
// 2^14 in the exponent, exact for E8M0 codes up to 240.
template<bool LEAN,int T>
inline void sd_body(device const ushort *q,device const uchar4 *ex,R x,device const uint *masks,
                    device const Picks *p,device const uint *order,device float4 *tmp,uint i){
#pragma METAL fp math_mode(safe)
    const uint spans=6/T;
    uint r=i%32,span=i/32%spans*T,lane=i/(32*spans)%32,e=order[i/(1024*spans)];
    uint expert=p[e/10].ids[e%10];
    float4 sum[T]={};
    for(uint b=lane;b<128;b+=32){
        uint mask=masks[e*128+b],base=(expert*128+b)*192;
        if(LEAN && !mask) continue;
        float4 partial[T]={};
        while(mask){
            uint g=ctz(mask)/4,offset=((0x76352410u>>(g*4))&15)*4,active=(mask>>(g*4))&15;
            mask&=~(15u<<(g*4));
            float4 dot4[T]={};
            do{
                uint j=offset+ctz(active);
                float v=x[(e*128+b)*32+j];
                FOR_UNROLL(int t=0;t<T;t++)
                    dot4[t]=fma(sd_decode(q[base*32+(span+t)*1024+j*32+r]),float4(v),dot4[t]);
                active&=active-1;
            }while(active);
            FOR_UNROLL(int t=0;t<T;t++) partial[t]+=dot4[t];
        }
        FOR_UNROLL(int t=0;t<T;t++){
            uint4 k=uint4(ex[base+(span+t)*32+r]);
            sum[t]+=partial[t]*(LEAN?as_type<float4>((k+14)<<23):
                as_type<float4>(select(k<<23,uint4(0x00400000u),k==0))*16384.f);
        }
    }
    FOR_UNROLL(int t=0;t<T;t++) tmp[(e*32+lane)*192+(span+t)*32+r]=sum[t];
}
#define SD(NAME,LEAN,T) \
kernel void NAME(device const ushort *q,device const uchar4 *ex,R x,device const uint *masks, \
                 device const Picks *p,device const uint *order,device float4 *tmp,ID){ \
    sd_body<LEAN,T>(q,ex,x,masks,p,order,tmp,i); \
}
SD(sd_pairs1,false,1)
SD(sd_lean1,true,1)
SD(sd_lean2,true,2)
SD(sd_lean3,true,3)
