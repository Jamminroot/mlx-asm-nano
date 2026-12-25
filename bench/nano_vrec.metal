// Four verifier rows only. Retain parent states in registers; write all
// four slots since the sampling pass has not selected a path yet.
kernel void vr_conv(F x,R w,F hist,constant uint2 *p,ID){
    uint start=p[0].y;
    device float *h=hist+3*i;
    uint off=(start&7)*50688;
    float3 prev=start?float3(h[off],h[off+1],h[off+2]):float3(0);
    float4 coeff=((device const float4 *)w)[i];
    float3 root=0,child=0;
    FOR_UNROLL(uint t=0;t<4;t++){
        if(t==2 && !p[18].x) prev=root;
        if(t==3) prev=p[19].x==0?root:p[19].x==1?child:prev;
        float4 v=float4(prev,x[t*16896+i]);
        prev=v.yzw;
        if(t==0) root=prev;
        if(t==1) child=prev;
        float z=dot(v,coeff);
        x[t*16896+i]=z/(1+exp(-z));
        uint dest=((start+t+1)&7)*50688;
        h[dest]=prev.x;h[dest+1]=prev.y;h[dest+2]=prev.z;
    }
}
template<uint N>
inline void vr_step(device const float4 *x,R alpha,R beta,R dt,R A,device float4 *state,
                    F y,constant uint2 *p,uint i,ushort l){
    uint row=i/32*N,h=row/64,start=p[0].y;
    uint at=row*32+l;
    float4 s[N],root[N],child[N];
    FOR_UNROLL(uint r=0;r<N;r++) s[r]=start?state[(start&7)*49152+at+r*32]:float4(0);
    FOR_UNROLL(uint t=0;t<4;t++){
        float z=alpha[h]+dt[h];
        float decay=exp(A[h]*(max(z,0.f)+log(1+exp(-abs(z)))));
        FOR_UNROLL(uint r=0;r<N;r++){
            if(t==2 && !p[18].x) s[r]=root[r];
            if(t==3) s[r]=p[19].x==0?root[r]:p[19].x==1?child[r]:s[r];
            s[r]*=decay;
        }
        FOR_UNROLL(uint j=0;j<3;j++){
            uint b=j*24+h;
            float4 k=x[(24+b)*32+l];
            k*=rsqrt(simd_sum(dot(k,k))+1e-6f);
            float denom=1+exp(-beta[b]);
            FOR_UNROLL(uint r=0;r<N;r++){
                float v=((R)x)[12288+j*1536+row+r];
                s[r]+=k*((v-simd_sum(dot(s[r],k)))/denom);
            }
        }
        float4 q=x[h*32+l];
        float scale=rsqrt(128.f*(simd_sum(dot(q,q))+1e-6f));
        FOR_UNROLL(uint r=0;r<N;r++){
            float v=simd_sum(dot(q,s[r]))*scale;
            if(!l) y[row+r]=v;
            state[((start+t+1)&7)*49152+at+r*32]=s[r];
            if(!t) root[r]=s[r];
            if(t==1) child[r]=s[r];
        }
        x+=4224;alpha+=24;beta+=72;y+=1536;
    }
}
#define VR(name,N) kernel void name(device const float4 *x,R alpha,R beta,R dt,R A, \
    device float4 *state,F y,constant uint2 *p,ID,LANE){ \
    vr_step<N>(x,alpha,beta,dt,A,state,y,p,i,l); }
VR(vr_one,1)
VR(vr_two,2)
#undef VR
