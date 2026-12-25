// One draft threadgroup per KV head, reusing its K and V across the three
// corresponding query heads. Keep the eight streaming sums per query.
kernel void df_gqa3(device const bfloat4 *q,device const bfloat4 *kv,device bfloat4 *y,
                    constant uint *p,constant uint2 &cfg,GRID,LANE){
    uint h=grid.x/256,g=grid.x%256/32,b=(grid.y*24+h*3)*32+l;
    float4 query[3],val[3]={};
    float peak[3],sum[3]={};
    FOR_UNROLL(uint r=0;r<3;r++){
        query[r]=float4(q[b+r*32]);
        peak[r]=-INFINITY;
    }
    uint start=cfg.y<4 && p[1]>4096?p[1]-4096:0;
    for(uint j=start+g;j<p[1]+16;j+=8){
        uint at=j*512+h*32+l;
        float4 k=float4(kv[at]),v=float4(kv[at+256]);
        FOR_UNROLL(uint r=0;r<3;r++){
            float z=simd_sum(dot(query[r],k))*0.08838834765f;
            float next=max(peak[r],z),scale=exp(peak[r]-next),w=exp(z-next);
            val[r]=val[r]*scale+w*v;
            sum[r]=sum[r]*scale+w;
            peak[r]=next;
        }
    }
    threadgroup float4 partial[3*256];
    threadgroup float2 stats[3*8];
    FOR_UNROLL(uint r=0;r<3;r++){
        partial[r*256+g*32+l]=val[r];
        if(!l) stats[r*8+g]=float2(peak[r],sum[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(g<3){
        float high=simd_max(l<8?stats[g*8+l].x:-INFINITY);
        float4 out=0;
        float norm=0;
        for(uint j=0;j<8;j++){
            float w=exp(stats[g*8+j].x-high);
            out+=partial[g*256+j*32+l]*w;
            norm+=stats[g*8+j].y*w;
        }
        y[b+g*32]=bfloat4(out/norm);
    }
}
