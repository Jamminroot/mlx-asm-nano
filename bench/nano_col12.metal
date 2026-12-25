// A shared upper exponent per column across 32 adjacent output rows.
// The actual dot products are still row-major. One exponent exception
// per horizontal SIMD tile fits in a ushort; more use the raw tile.
kernel void col12_pack(constant uint *c,device const ushort4 *w,device uint *low,
                       device ushort *high,device uchar4 *peak,device ushort *fix,ID,LANE){
    uint k=c[0]/4,at=(i/k)*32*k+i%k;
    ushort4 top=0;
    for(uint t=0;t<32;t++) top=max(top,(w[at+t*k]>>7)&255);
    peak[i]=uchar4(top);
    for(uint t=0;t<32;t++){
        uint b=at+t*k;
        ushort4 v=w[b],e=(v>>7)&255,d=top-e;
        low[b]=as_type<uint>(uchar4((v&127)|((v>>8)&128)));
        ushort4 r=d&15;
        high[b]=r.x|(r.y<<4)|(r.z<<8)|(r.w<<12);
        uint4 bad=uint4(d>15);
        uint count=simd_sum(bad.x+bad.y+bad.z+bad.w);
        uint code=0;
        FOR_UNROLL(uint u=0;u<4;u++) if(bad[u]) code=(uint(e[u])<<8)|(4*l+u+1);
        code=simd_max(code);
        if(!l) fix[b/32]=count>1?255:code;
    }
}
template<uint N,bool patch>
inline void col12(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                  device const uint *low,device const ushort *high,device const uchar4 *peak,
                  device const ushort *fix,uint i,ushort l){
    uint row=i/32,k=c[0]/4;
    float sums[N]={};
    for(uint j=l;j<k;j+=32){
        uint b=row*k+j;
        ushort flag=fix[b/32];
        ushort4 bits=as_type<ushort4>(short4(as_type<char4>(low[b])))&0x807f;
        ushort4 e=ushort4(peak[(row/32)*k+j])-((ushort4(high[b])>>ushort4(0,4,8,12))&15);
        if(patch) e=select(e,ushort4(flag>>8),ushort4((flag&255)-4*l)==ushort4(1,2,3,4));
        ushort4 v=bits|(e<<7);
        if(patch?flag==255:flag!=0) v=w[b];
        float4 val=as_type<float4>(uint4(v)<<16);
        FOR_UNROLL(uint t=0;t<N;t++) sums[t]+=dot(val,x[t*k+j]);
    }
    FOR_UNROLL(uint t=0;t<N;t++){
        float out=simd_sum(sums[t]);
        if(!l) y[t*c[2]+row]=out;
    }
}
#define C12(name,N,P) kernel void name(constant uint *c,device const ushort4 *w,device const float4 *x,F y, \
     device const uint *low,device const ushort *high,device const uchar4 *peak,device const ushort *fix,ID,LANE){ \
     col12<N,P>(c,w,x,y,low,high,peak,fix,i,l); }
C12(col12_mv,1,false)
C12(col12_verify,4,false)
C12(col12_fix_mv,1,true)
C12(col12_fix_verify,4,true)
// Two output rows share a column ceiling and the same activation loads.
template<uint N>
inline void col12_pair(constant uint *c,device const ushort4 *w,device const float4 *x,F y,
                      device const uint *low,device const ushort *high,device const uchar4 *peak,
                      device const ushort *fix,uint i,ushort l){
    uint row=i/32*2,k=c[0]/4;
    float sums[N*2]={};
    for(uint j=l;j<k;j+=32){
        ushort4 ceiling=ushort4(peak[(row/32)*k+j]);
        FOR_UNROLL(uint r=0;r<2;r++){
            uint b=(row+r)*k+j;
            ushort4 bits=as_type<ushort4>(short4(as_type<char4>(low[b])))&0x807f;
            ushort4 e=ceiling-((ushort4(high[b])>>ushort4(0,4,8,12))&15);
            ushort4 v=bits|(e<<7);
            if(fix[b/32]) v=w[b];
            float4 val=as_type<float4>(uint4(v)<<16);
            FOR_UNROLL(uint t=0;t<N;t++) sums[r*N+t]+=dot(val,x[t*k+j]);
        }
    }
    FOR_UNROLL(uint r=0;r<2;r++) FOR_UNROLL(uint t=0;t<N;t++){
        float out=simd_sum(sums[r*N+t]);
        if(!l) y[t*c[2]+row+r]=out;
    }
}
#define C12PAIR(name,N) kernel void name(constant uint *c,device const ushort4 *w,device const float4 *x,F y, \
     device const uint *low,device const ushort *high,device const uchar4 *peak,device const ushort *fix,ID,LANE){ \
     col12_pair<N>(c,w,x,y,low,high,peak,fix,i,l); }
C12PAIR(col12_pair_mv,1)
C12PAIR(col12_pair_verify,4)
R12(row12_mv4,1,4)
R12(row12_verify4,4,4)
