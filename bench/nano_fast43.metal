// Fewer steps for the same bytes, and the draft's attention spread over the
// GPU. Append after nano.metal and nano_draft.metal. See nano_fast43.inc.

// mqa_part for one row of the MTP body: params points at that row's {token,
// position}, there is no tree to look through.
kernel void mtp_mqa_part(device const float4 *q,device const half4 *kv,device float4 *part,constant uint2 &p,
                         device const uint *indices,GRID,LANE){
    uint g=grid.x/32,h=g/32,n=min(p.y+1,2048u),b=h*64+l;
    bool all=p.y<2048;
    float4 a=0,v=0;
    float peak=-INFINITY,sum=0;
    float4 q0=q[b],q1=q[b+32];
    for(uint j=g%32;j<n;j+=32){
        uint t=(all?j:indices[j])*128+l;
        float score=simd_sum(dot(q0,float4(kv[t]))+dot(q1,float4(kv[t+32])))/16.f;
        float next=max(peak,score),scale=exp(peak-next),w=exp(score-next);
        a=fma(w,float4(kv[t+64]),a*scale);
        v=fma(w,float4(kv[t+96]),v*scale);
        sum=fma(sum,scale,w);
        peak=next;
    }
    part[g*65+l]=a;
    part[g*65+l+32]=v;
    if(!l) part[g*65+64]=float4(peak,sum,0,0);
}
// tree_state of up to five buffers of cfg.x*64 bytes per slot, cfg.y of them.
// cfg.x is a multiple of 32, so a SIMD group stays in one buffer.
kernel void tree_state5(device uint4 *d0,device uint4 *d1,device uint4 *d2,device uint4 *d3,device uint4 *d4,
                        constant uint2 *p,device const uint *ctl,constant uint2 &cfg,ID){
    uint n=ctl[24],src=ctl[19+n]+1;
    if(src==n) return;
    uint k=i/cfg.x,j=(i-k*cfg.x)*4,size=cfg.x*4;
    device uint4 *d=k==0?d0:k==1?d1:k==2?d2:k==3?d3:d4;
    uint to=((p[0].y+n)&7)*size+j,from=((p[0].y+src)&7)*size+j;
    for(uint w=0;w<4;w++) d[to+w]=d[from+w];
}
// tree_cache of up to five position-indexed buffers of cfg.x words per row.
kernel void tree_cache5(device uint *d0,device uint *d1,device uint *d2,device uint *d3,device uint *d4,
                        constant uint2 *p,device const uint *ctl,constant uint2 &cfg,ID){
    uint k=i/cfg.x,at=i-k*cfg.x,base=p[0].y;
    device uint *d=k==0?d0:k==1?d1:k==2?d2:k==3?d3:d4;
    for(uint j=1;j<ctl[24];j++){
        uint src=ctl[20+j];
        if(j!=src) d[(base+j)*cfg.x+at]=d[(base+src)*cfg.x+at];
    }
}
// index_top spread over the GPU: one row is no longer one thread group. Five
// steps with a barrier after each, the same 2048 positions in the same order.
//   wide_count   per 4096 positions, a histogram of 128 bins per octave
//   wide_cut     the bin that holds the 2048th score, and what every piece
//                has above and in it
//   wide_gather  the positions of that bin, in order
//   wide_rank    the exact 2048th among them: score, then the lowest position
//   wide_write   every piece writes its own part of the list
// Bins saturate at both ends. Scores outside the window only make the list of
// wide_gather longer, never wrong.
//
// info, 64 words per row: 0 bin, 1 rank in the bin, 2 its size, 3 cut score,
// 4 last position taken at that score; 16+c positions above the bin in piece c,
// 32+c where piece c starts in the gathered list, 48+c where it starts in the result.
enum { WIDE_PIECE=4096, WIDE_PIECES=16, WIDE_BINS=2048, WIDE_BASE=(0x80000000u|(121u<<23))>>16 };
inline uint wide_bin(uint key){ return uint(clamp(int(key>>16)-int(WIDE_BASE),0,int(WIDE_BINS)-1)); }
#define WIDE_ARGS constant uint2 *p,uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]],LANE
// One SIMD group owns 512 consecutive positions of a piece.
#define WIDE_RUN(k) for(uint k=g.x*WIDE_PIECE+(i/32)*512+l,wide_end=min(n,g.x*WIDE_PIECE+(i/32+1)*512);k<g.x*WIDE_PIECE+(i/32+1)*512;k+=32)

kernel void wide_count(device const uint *scores,device uint *counts,WIDE_ARGS){
    uint t=g.y,n=causalEnd(p,t)+1;
    if(n<=2048 || g.x*WIDE_PIECE>=n) return;
    scores+=t*65536;counts+=(t*WIDE_PIECES+g.x)*WIDE_BINS;
    threadgroup atomic_uint hist[WIDE_BINS];
    for(uint b=i;b<WIDE_BINS;b+=256) atomic_store_explicit(hist+b,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=g.x*WIDE_PIECE+i;j<min(n,(g.x+1)*WIDE_PIECE);j+=256)
        atomic_fetch_add_explicit(hist+wide_bin(scores[j]),1,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint b=i;b<WIDE_BINS;b+=256) counts[b]=atomic_load_explicit(hist+b,memory_order_relaxed);
}
kernel void wide_cut(device const uint *counts,device uint *info,WIDE_ARGS){
    uint t=g.y,n=causalEnd(p,t)+1;
    if(n<=2048) return;
    counts+=t*WIDE_PIECES*WIDE_BINS;info+=t*64;
    const uint pieces=(n+WIDE_PIECE-1)/WIDE_PIECE,sg=i/32;
    threadgroup uint sums[8],above[8][WIDE_PIECES],pick[3];
    // Thread i owns bins 8i..8i+7, so SIMD groups and lanes are in bin order.
    uint own[8],all=0;
    for(uint b=0;b<8;b++){
        uint v=0;
        for(uint c=0;c<pieces;c++) v+=counts[c*WIDE_BINS+i*8+b];
        own[b]=v;all+=v;
    }
    uint group=simd_sum(all);
    if(!l) sums[sg]=group;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before=group-simd_prefix_inclusive_sum(all); // above this thread's bins
    for(uint k=sg+1;k<8;k++) before+=sums[k];
    if(before<2048 && before+all>=2048){
        uint left=2048-before,b=8;
        while(b){ uint v=own[--b];if(left<=v) break;left-=v; }
        pick[0]=i*8+b;pick[1]=left;pick[2]=own[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bin=pick[0];
    for(uint c=0;c<pieces;c++){
        uint v=0;
        for(uint b=0;b<8;b++) v+=i*8+b>bin?counts[c*WIDE_BINS+i*8+b]:0u;
        v=simd_sum(v);
        if(!l) above[sg][c]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(i<32){
        uint v=0,in=0;
        if(l<pieces){
            for(uint k=0;k<8;k++) v+=above[k][l];
            in=counts[l*WIDE_BINS+bin];
        }
        uint start=simd_prefix_exclusive_sum(in);
        if(l<WIDE_PIECES){ info[16+l]=v;info[32+l]=start; }
        if(!l){ info[0]=bin;info[1]=pick[1];info[2]=pick[2]; }
    }
}
kernel void wide_gather(device const uint *scores,device const uint *info,device uint *open,WIDE_ARGS){
    uint t=g.y,n=causalEnd(p,t)+1;
    if(n<=2048 || g.x*WIDE_PIECE>=n) return;
    scores+=t*65536;open+=t*65536;info+=t*64;
    const uint bin=info[0];
    threadgroup uint found[8];
    uint own=0;
    WIDE_RUN(j) own+=j<wide_end && wide_bin(scores[j])==bin;
    own=simd_sum(own);
    if(!l) found[i/32]=own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at=info[32+g.x];
    for(uint k=0;k<i/32;k++) at+=found[k];
    if(own) WIDE_RUN(j){
        uint hit=j<wide_end && wide_bin(scores[j])==bin,mine=at+simd_prefix_exclusive_sum(hit);
        if(hit) open[mine]=j;
        at+=simd_sum(hit);
    }
}
kernel void wide_rank(device const uint *scores,device uint *info,device const uint *open,WIDE_ARGS){
    uint t=g.y,n=causalEnd(p,t)+1;
    if(n<=2048) return;
    scores+=t*65536;open+=t*65536;info+=t*64;
    const uint bin=info[0],m=info[2],sg=i/32;
    threadgroup atomic_uint hist[256],taken[WIDE_PIECES];
    threadgroup uint cutoff,rank,last,sums[8];
    // Inside the window all of them share the upper half of the score.
    const bool inner=bin>0 && bin<WIDE_BINS-1;
    if(!i){ cutoff=inner?(WIDE_BASE+bin)<<16:0u;rank=info[1]; }
    for(uint c=i;c<WIDE_PIECES;c+=256) atomic_store_explicit(taken+c,0,memory_order_relaxed);
    uint mask=inner?0xffff0000u:0u;
    for(int shift=inner?8:24;shift>=0;shift-=8){
        atomic_store_explicit(hist+i,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix=cutoff,want=rank;
        for(uint k=i;k<m;k+=256){
            uint v=scores[open[k]];
            if((v&mask)==prefix) atomic_fetch_add_explicit(hist+((v>>shift)&255),1,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint own=atomic_load_explicit(hist+i,memory_order_relaxed),group=simd_sum(own);
        if(!l) sums[sg]=group;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before=group-simd_prefix_inclusive_sum(own);
        for(uint k=sg+1;k<8;k++) before+=sums[k];
        if(before<want && before+own>=want){ cutoff=prefix|(i<<shift);rank=want-before; }
        mask|=255u<<shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The rank-th position with exactly that score.
    const uint key=cutoff,want=rank;
    uint done=0;
    for(uint base=0;base<m && done<want;base+=256){
        uint k=base+i,hit=k<m && scores[open[k]]==key,group=simd_sum(hit);
        if(!l) sums[sg]=group;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before=done+simd_prefix_exclusive_sum(hit),all=0;
        for(uint b=0;b<8;b++){ if(b<sg) before+=sums[b];all+=sums[b]; }
        if(hit && before+1==want) last=open[k];
        done+=all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint stop=last;
    for(uint k=i;k<m;k+=256){
        uint j=open[k],v=scores[j];
        if(v>key || (v==key && j<=stop)) atomic_fetch_add_explicit(taken+j/WIDE_PIECE,1,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(i<32){
        uint v=l<WIDE_PIECES?info[16+l]+atomic_load_explicit(taken+l,memory_order_relaxed):0u;
        uint start=simd_prefix_exclusive_sum(v);
        if(l<WIDE_PIECES) info[48+l]=start;
        if(!l){ info[3]=key;info[4]=stop; }
    }
}
kernel void wide_write(device const uint *scores,device const uint *info,device uint *indices,WIDE_ARGS){
    uint t=g.y,n=causalEnd(p,t)+1;
    if(n<=2048 || g.x*WIDE_PIECE>=n) return;
    scores+=t*65536;indices+=t*2048;info+=t*64;
    const uint key=info[3],stop=info[4];
    threadgroup uint found[8];
    uint own=0;
    WIDE_RUN(j){ if(j<wide_end){ uint v=scores[j];own+=v>key || (v==key && j<=stop); } }
    own=simd_sum(own);
    if(!l) found[i/32]=own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at=info[48+g.x];
    for(uint k=0;k<i/32;k++) at+=found[k];
    if(own) WIDE_RUN(j){
        uint hit=0;
        if(j<wide_end){ uint v=scores[j];hit=v>key || (v==key && j<=stop); }
        uint mine=at+simd_prefix_exclusive_sum(hit);
        if(hit) indices[mine]=j;
        at+=simd_sum(hit);
    }
}
