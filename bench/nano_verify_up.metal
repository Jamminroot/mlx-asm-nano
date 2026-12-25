// Four-row verifier up projection, bit-exact with byte_up_group. Append after
// nano.metal. order comes from group_routes: equal experts are adjacent.
struct UpBlock { float4 d[8]; float scale; };
inline UpBlock up_block(device const uchar *w){
    device const packed_uchar4 *p=(device const packed_uchar4 *)(w+1);
    UpBlock b;
    FOR_UNROLL(uint j=0;j<4;j++){
        uint bits=as_type<uint>(uchar4(p[j]));
        b.d[j]=byte_lo(bits);b.d[j+4]=byte_hi(bits);
    }
    b.scale=e8m0_to_fp32(w[0])*16384.f;
    return b;
}
inline float up_dot(thread const float4 *x,thread const UpBlock &b){
#pragma METAL fp math_mode(safe)
    float s=word_dot(x[0],b.d[0]);
    s+=word_dot(x[1],b.d[1]);
    s+=word_dot(x[4],b.d[4]);
    s+=word_dot(x[2],b.d[2]);
    s+=word_dot(x[5],b.d[5]);
    s+=word_dot(x[3],b.d[3]);
    s+=word_dot(x[6],b.d[6]);
    s+=word_dot(x[7],b.d[7]);
    return s*b.scale;
}
inline void up_emit(F y,float lane,ushort l){
    float v=simd_sum(lane);
    if(!l){ v=max(0.f,tanh(v*.0625f)*16.f);*y=v*v; }
}
inline uint up_expert(device const Picks *p,uint e){ return p[e/10].ids[e%10]; }
// Routes [slot,slot+n) share an expert and belong to this group; n=0 means an
// earlier slot already owns them.
inline uint up_run(device const Picks *p,device const uint *order,uint slot,uint routes,uint most){
    uint id=up_expert(p,order[slot]),before=0,n=1;
    while(before<slot && up_expert(p,order[slot-before-1])==id) before++;
    if(before%most) return 0;
    while(n<most && slot+n<routes && up_expert(p,order[slot+n])==id) n++;
    return n;
}
// Lane l<24 owns MX block l of four rows, as in byte_up.
template<uint C>
inline void up_rows4(device const uchar *w,device const float4 *x,F y,device const uint *order,uint row,ushort l){
    float s[C*4]={};
    if(l<24){
        float4 in[C*8];
        FOR_UNROLL(uint c=0;c<C;c++) FOR_UNROLL(uint j=0;j<8;j++) in[c*8+j]=x[(order[c]/10)*192+l*8+j];
        FOR_UNROLL(uint r=0;r<4;r++){
            UpBlock b=up_block(w+((row+r)*24+l)*17);
            FOR_UNROLL(uint c=0;c<C;c++) s[c*4+r]=up_dot(in+c*8,b);
        }
    }
    FOR_UNROLL(uint c=0;c<C;c++) FOR_UNROLL(uint r=0;r<4;r++) up_emit(y+order[c]*4096+row+r,s[c*4+r],l);
}
// All 32 lanes work: eight rows are 192 blocks, six per lane. Lanes 0..23
// keep their own column for rows 0..5; lanes 24..31 take rows 6 and 7, three
// columns each, and shuffle results back so simd_sum sees the same operands.
template<uint C>
inline void up_rows8(device const uchar *w,device const float4 *x,F y,device const uint *order,uint row,ushort l){
    float s[C*6];
    bool own=l<24;
    FOR_UNROLL(uint m=0;m<3;m++){
        uint col=own?l:(l-24)*3+m;
        float4 in[C*8];
        FOR_UNROLL(uint c=0;c<C;c++) FOR_UNROLL(uint j=0;j<8;j++) in[c*8+j]=x[(order[c]/10)*192+col*8+j];
        FOR_UNROLL(uint t=0;t<2;t++){
            UpBlock b=up_block(w+((row+(own?m*2:6)+t)*24+col)*17);
            FOR_UNROLL(uint c=0;c<C;c++) s[c*6+m*2+t]=up_dot(in+c*8,b);
        }
    }
    ushort from=24+min(l,ushort(23))/3,m=l%3;
    FOR_UNROLL(uint c=0;c<C;c++){
        device float *out=y+order[c]*4096+row;
        FOR_UNROLL(uint r=0;r<6;r++) up_emit(out+r,own?s[c*6+r]:0.f,l);
        FOR_UNROLL(uint t=0;t<2;t++){
            float a=simd_shuffle(s[c*6+t],from),b=simd_shuffle(s[c*6+2+t],from),d=simd_shuffle(s[c*6+4+t],from);
            up_emit(out+6+t,own?(m==0?a:m==1?b:d):0.f,l);
        }
    }
}
#define UP_ARGS device const uchar *w,device const float4 *x,F y,device const Picks *p,device const uint *order, \
    uint2 grid [[thread_position_in_grid]],uint2 size [[threads_per_grid]],LANE
// grid.y is the route slot; grid.x/32 the row group.
kernel void verify_up_share2(UP_ARGS){
    uint n=up_run(p,order,grid.y,size.y,2);
    if(!n) return;
    order+=grid.y;w+=ulong(up_expert(p,order[0]))*4096*24*17;
    if(n==2) up_rows4<2>(w,x,y,order,grid.x/32*4,l);
    else up_rows4<1>(w,x,y,order,grid.x/32*4,l);
}
kernel void verify_up_share4(UP_ARGS){
    uint n=up_run(p,order,grid.y,size.y,4);
    if(!n) return;
    order+=grid.y;w+=ulong(up_expert(p,order[0]))*4096*24*17;
    uint row=grid.x/32*4;
    if(n==4) up_rows4<4>(w,x,y,order,row,l);
    else if(n==3) up_rows4<3>(w,x,y,order,row,l);
    else if(n==2) up_rows4<2>(w,x,y,order,row,l);
    else up_rows4<1>(w,x,y,order,row,l);
}
kernel void verify_up_full(UP_ARGS){
    order+=grid.y;w+=ulong(up_expert(p,order[0]))*4096*24*17;
    up_rows8<1>(w,x,y,order,grid.x/32*8,l);
}
kernel void verify_up_full2(UP_ARGS){
    uint n=up_run(p,order,grid.y,size.y,2);
    if(!n) return;
    order+=grid.y;w+=ulong(up_expert(p,order[0]))*4096*24*17;
    if(n==2) up_rows8<2>(w,x,y,order,grid.x/32*8,l);
    else up_rows8<1>(w,x,y,order,grid.x/32*8,l);
}
