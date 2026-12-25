// TensorFold Nano DFlash2. Only proposals use these reduced-precision buffers.
#define BR device const bfloat *
#define BW device bfloat *
// Shared layout with initDraw/runTree in nano.m. p[0..3] = (token,physical
// position), p[16..19] = (parent,depth), p[20..23].x = packed ancestor IDs.
// ctl: 0 count, 1 EOS, 2 temperature, 3 log(min_p), 4..11 random draws,
// 12..19 output IDs, 20..23 accepted row indices, 24 accepted inputs,
// 25 side hits, 26 stop, 27 branches, 29 queued past EOS, 30 linear width,
// 32..39 independently sampled target IDs, 40..47 draft band variances.
// Only the accepted path advances
// the RNG, with siblings sharing a draw at the same logical depth.
// Three sorted lists of 32 candidates. First partition the vocabulary
// into 256 disjoint ranges and then merge their heads on the GPU.
kernel void tree_ranges(BR z,device uint *lists,ID,LANE){
    uint group=i/32,slot=group/256,base=(group%256)*256;
    z+=(slot+1)*65536;
    float a[8];
    for(uint j=0;j<8;j++) a[j]=float(z[base+j*32+l]);
    for(uint k=0;k<32;k++){
        uint best=0;
        for(uint j=1;j<8;j++) if(a[j]>a[best]) best=j;
        float peak=simd_max(a[best]);
        uint win=simd_min(a[best]==peak?best*32+l:256u);
        if(!l) lists[group*32+k]=base+min(win,255u);
        if(win%32==l) a[best]=-INFINITY;
    }
}
kernel void tree_merge(BR z,device const uint *lists,device uint *top,ID,LANE){
    uint slot=i/256,j=i%256;
    z+=(slot+1)*65536;lists+=i*32;
    threadgroup float peaks[8];
    threadgroup uint wins[8];
    uint rank=0;
    for(uint k=0;k<32;k++){
        uint id=lists[rank];
        float score=float(z[id]),peak=simd_max(score);
        uint win=simd_min(score==peak?id:65536u);
        if(!l){ peaks[j/32]=peak; wins[j/32]=win; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak=simd_max(l<8?peaks[l]:-INFINITY);
        win=simd_min(l<8 && peaks[l]==peak?wins[l]:65536u);
        if(!j) top[slot*32+k]=min(win,65535u);
        rank+=id==win;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// Best-first expansion. Each lane owns one selector candidate per frontier
// parent. Confident positions get depth, ambiguous positions get siblings.
kernel void tree_expand(BR z,BR h,BR pred,BR succ,device const uint *top,
                        device uint2 *p,device uint *ctl,
#ifdef NANO_LEX_COMPARE
                        device const uint *lex,
#endif
                        LANE){
    uint token[4]={p[0].x},dep[4]={},anc[4]={},start=p[0].y;
    float frontier[3]={},mass=0;
    for(uint node=1;node<4;node++){
        uint last=node-1,t=dep[last],localID=top[t*32+l];
        uint id=localID;
#ifdef NANO_LEX_COMPARE
        id=lex[localID];
#endif
        float s=float(z[(t+1)*65536+localID]);
        for(uint u=0;u<256;u++)
            s+=float(h[(t+1)*256+u])*float(pred[token[last]*256+u])*float(succ[id*256+u]);
#ifdef NANO_FRONTIER
        // Unused verifier parameter slots, separate from the parent table.
        p[32+last*32+l]=uint2(as_type<uint>(float(z[(t+1)*65536+localID])),as_type<uint>(s));
#endif
        s-=simd_max(s);
#ifdef NANO_BRANCH_COMPARE
        // Calibrate the relative odds of a sibling vs extending the path.
        // Never alter the verifier's temperature, uniforms or target logits.
        if(ctl[31]&1) s*=t==0?.72f:.85f;
#endif
        uint draw=ctl[0]+t;
        float variance=as_type<float>(ctl[40+draw]);
#ifdef NANO_BRANCH_COMPARE
        if(ctl[31]>=4 && (!t || (ctl[31]&2)) && as_type<float>(ctl[2])>0){
            float zt=s/as_type<float>(ctl[2]);
            float w=zt>=as_type<float>(ctl[3])?exp(zt):0.f;
            w*=(1.f-as_type<float>(ctl[28]))/simd_sum(w);
            float a=0;
            FOR_UNROLL(ushort j=0;j<32;j++){
                uint key=simd_shuffle(id,j);
                float v=simd_shuffle(w,j);
                if(key<id) a+=v;
            }
            float mid=a+.5f*w,c=.42f+.14f*t;
            float slope=1.702f*rsqrt(.0009f+c*c*mid*(1.f-mid));
            float u=as_type<float>(ctl[4+draw]);
            float score=1.f/(1.f+exp((a-u)*slope))-1.f/(1.f+exp((a+w-u)*slope));
            frontier[last]=mass+log(max(score,1.e-20f));
        }else
#endif
        if(variance>0){
            // Estimate the target sampler's interval in token-ID order, not
            // selector rank. Only the proposal changes: verify still samples
            // the full target and advances the seed by accepted depth.
            float w=exp(s/max(1.e-6f,as_type<float>(ctl[2])));
            w/=simd_sum(w);
            float prefix=0;
            FOR_UNROLL(ushort j=0;j<32;j++){
                uint key=simd_shuffle(id,j);
                float v=simd_shuffle(w,j);
                if(key<id) prefix+=v;
            }
            float a=prefix-as_type<float>(ctl[4+draw]),b=a+w;
            float band=max(0.f,b*rsqrt(b*b+variance)-a*rsqrt(a*a+variance));
            float score=.45f*band+.1f*w;
            frontier[last]=mass+log(max(score,1.e-20f)/simd_sum(score));
        }else frontier[last]=mass+s-log(simd_sum(exp(s)));
#ifdef NANO_BRANCH_COMPARE
        if((ctl[31]&6)==2 && t) frontier[last]+=.69314718f;
#endif
        uint parent=last;
        for(uint j=0;j<last;j++) if(frontier[j]>frontier[parent]) parent=j;
        mass=simd_max(frontier[parent]);
        uint pick=simd_min(frontier[parent]==mass?parent*32+l:96u);
        parent=min(pick/32,last);
        if(l==pick%32) frontier[parent]=-INFINITY;
        token[node]=top[dep[parent]*32+pick%32];
#ifdef NANO_LEX_COMPARE
        token[node]=lex[token[node]];
#endif
        dep[node]=dep[parent]+1;
        anc[node]=anc[parent]|(node<<(2*dep[node]));
        if(!l){
            p[node]=uint2(token[node],start+node);
            p[16+node]=uint2(parent,dep[node]);
            p[20+node]=uint2(anc[node],0);
            if(parent!=last) ctl[27]++;
        }
    }
    if(!l){ p[16]=p[20]=uint2(0);p[MAX_BATCH]=uint2(4,2);if(ctl[26]) ctl[29]=1; }
}
// Preserve token-ID order for min-p sampling. The CPU supplies the same
// sequence of uniforms as the scalar sampler, indexed by accepted depth.
// Reuse the peak scan to record which 4-logit groups contain any
// rescored values. Rejected logits are -inf in dense verifier output.
template<bool Compact>
inline void scan_peaks(R z,device float2 *peaks,device uint *live,uint i,ushort l,
                       threadgroup float *mx,threadgroup uint *ix){
    uint j=i*4;
    float4 a=*((device const float4 *)z+i);
    float localMax=max(max(a.x,a.y),max(a.z,a.w));
    if(Compact){
        uint mask=simd_sum(as_type<uint>(localMax)!=0xff800000u?(1u<<l):0u);
        if(!l) live[i/32]=mask;
    }
    float m=simd_max(localMax);
    uint win=simd_min(a.x==m?j:a.y==m?j+1:a.z==m?j+2:a.w==m?j+3:0xffffffffu);
    uint g=i%256/32;
    if(!l){mx[g]=m;ix[g]=win;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=simd_max(l<8?mx[l]:-INFINITY);
    win=simd_min(l<8 && mx[l]==m?ix[l]:0xffffffffu);
    if(!(i%256)) peaks[i/256]=float2(m,float(win%262144));
}
kernel void tree_peaks(R z,device float2 *peaks,ID,LANE){
    threadgroup float mx[8];threadgroup uint ix[8];
    scan_peaks<false>(z,peaks,nullptr,i,l,mx,ix);
}
kernel void tree_live(R z,device float2 *peaks,device uint *live,ID,LANE){
    threadgroup float mx[8];threadgroup uint ix[8];
    scan_peaks<true>(z,peaks,live,i,l,mx,ix);
}
template<bool Compact>
inline void sample_rows(R z,device const float2 *peaks,constant uint2 *p,
                        device uint *ctl,device uint *ids,device const uint *live,uint i,ushort l,
                        threadgroup float *tmp,threadgroup uint *idx,threadgroup uint *count){
    uint row=i/256,j=i%256;
    peaks+=row*256;z+=row*262144;ids+=row*262144;
    float2 pair=peaks[j];
    float m=simd_max(pair.x);
    uint best=simd_min(pair.x==m?uint(pair.y):262144u);
    if(!l){tmp[j/32]=m;idx[j/32]=best;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=simd_max(l<8?tmp[l]:-INFINITY);
    best=simd_min(l<8 && tmp[l]==m?idx[l]:262144u);
    float temp=as_type<float>(ctl[2]);
    if(temp<=0){ if(!j) ctl[32+row]=best;return; }
    // Same single rounding as the CPU sampler, including threshold ties.
    float cutoff=fma(temp,as_type<float>(ctl[3]),m);
    uint hits=0;
    if(Compact){
        live+=i*8;
        if(pair.x>=cutoff) for(uint b=0;b<8;b++){
            for(uint mask=live[b];mask;mask&=mask-1){
                uint base=j*1024+b*128+ctz(mask)*4;
                FOR_UNROLL(uint k=0;k<4;k++) hits+=z[base+k]>=cutoff;
            }
        }
    }else if(pair.x>=cutoff) for(uint k=0;k<1024;k++) hits+=z[j*1024+k]>=cutoff;
    uint at=0;
    if(Compact){
        at=simd_prefix_exclusive_sum(hits);
        if(l==31) count[j/32]=at+hits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<j/32;k++) at+=count[k];
    }else{
        count[j]=hits;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<j;k++) at+=count[k];
    }
    if(Compact){
        if(hits) for(uint b=0;b<8;b++){
            for(uint mask=live[b];mask;mask&=mask-1){
                uint base=j*1024+b*128+ctz(mask)*4;
                FOR_UNROLL(uint k=0;k<4;k++) if(z[base+k]>=cutoff) ids[at++]=base+k;
            }
        }
    }else if(hits) for(uint k=0;k<1024;k++) if(z[j*1024+k]>=cutoff) ids[at++]=j*1024+k;
    threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    if(j==255){
        float sum=0;
        for(uint k=0;k<at;k++) sum+=precise::exp((z[ids[k]]-m)/temp);
        uint depth=ctl[30]?row:p[16+row].y;
        float u=as_type<float>(ctl[4+ctl[0]+depth])*sum;
        for(uint k=0;k<at;k++){
            u-=precise::exp((z[ids[k]]-m)/temp);
            if(u<=0){best=ids[k];break;}
        }
        ctl[32+row]=best;
    }
}
kernel void tree_sample(R z,device const float2 *peaks,constant uint2 *p,
                        device uint *ctl,device uint *ids,ID,LANE){
    threadgroup float tmp[8];threadgroup uint idx[8],count[256];
    sample_rows<false>(z,peaks,p,ctl,ids,nullptr,i,l,tmp,idx,count);
}
kernel void tree_compact(R z,device const float2 *peaks,constant uint2 *p,
                         device uint *ctl,device uint *ids,device const uint *live,ID,LANE){
    threadgroup float tmp[8];threadgroup uint idx[8],count[8];
    sample_rows<true>(z,peaks,p,ctl,ids,live,i,l,tmp,idx,count);
}
kernel void tree_accept(constant uint2 *p,device uint *ctl){
    if(ctl[30]){
        for(uint j=0;j<ctl[30];j++){
            uint tok=ctl[32+j];
            ctl[12+j]=tok;ctl[0]=j+1;
            if(tok==ctl[1] || j+1==ctl[30] || p[j+1].x!=tok) break;
        }
        return;
    }
    uint node=0,n=0;
    for(uint d=0;d<4;d++){
        uint tok=ctl[32+node];
        ctl[20+n++]=node;
        if(!ctl[26]){
            ctl[12+ctl[0]]=tok;
            ctl[0]++;
            if(tok==ctl[1]) ctl[26]=1;
        }
        uint child=4;
        for(uint i=node+1;i<4;i++) if(p[16+i].x==node && p[i].x==tok) child=i;
        if(child==4 || ctl[26]) break;
        node=child;
        if(node!=d+1) ctl[25]++;
    }
    ctl[24]=n;
}
// Ancestors precede descendants, so forward compaction cannot clobber
// unread values. Only the final recurrent state needs to be relocated.
kernel void tree_state(device uint4 *data,constant uint2 *p,device const uint *ctl,
                       constant uint &size,ID){
    uint n=ctl[24],src=ctl[19+n]+1;
    if(src!=n) data[((p[0].y+n)&7)*size+i]=data[((p[0].y+src)&7)*size+i];
}
kernel void tree_cache(device uint *data,constant uint2 *p,device const uint *ctl,
                       constant uint2 &cfg,ID){
    uint base=cfg.y?p[0].y:0;
    for(uint j=1;j<ctl[24];j++){
        uint src=ctl[20+j];
        if(j!=src) data[(base+j)*cfg.x+i]=data[(base+src)*cfg.x+i];
    }
}
kernel void tree_advance(device uint2 *p,device const uint *ctl){
    p[0]=uint2(ctl[11+ctl[0]],p[0].y+ctl[24]);
}
kernel void tree_prefetch(device const uint4 *w,device uint *sink,ID,LANE){
    uint4 v=w[i];
    uint s=simd_sum(v.x^v.y^v.z^v.w);
    if(!l) sink[i/32]=s;
}
kernel void df_tap(R s,R weights,BW taps,constant uint &tap,GRID){
    uint j=grid.x+grid.y*3072;
    float3 v=float3(s[3*j],s[3*j+1],s[3*j+2]);
    taps[grid.y*15360+tap*3072+grid.x]=bfloat(dot(v,float3(weights[0],weights[1],weights[2])));
}
// TensorFold block_readout uses the following mixer's normalized input,
// or the final output_norm readout. Preserve taps at binding 2 for pause.
kernel void df_tap_norm(R s,R w,BW taps,constant uint &tap,R norm,GRID){
    uint i=grid.x;
    s+=grid.y*9216;
    float v[12],sum=0;
    for(uint j=0;j<12;j++){
        uint c=3*(i+256*j);
        v[j]=dot(packed_float3(s[c],s[c+1],s[c+2]),float3(w[0],w[1],w[2]));
        sum+=v[j]*v[j];
    }
    threadgroup float a[8];
    float r=inv_rms(sum,3072,i,a);
    for(uint j=0;j<12;j++){
        uint c=i+256*j;
        taps[grid.y*15360+tap*3072+c]=bfloat(v[j]*r*norm[c]);
    }
}
kernel void df_mm8(constant uint2 &dim,device int8_t *w,BW x,BW y,R scale,
                   uint2 g [[threadgroup_position_in_grid]]){
    constexpr auto desc=matmul2d_descriptor(16,32,dynamic_length_v<int>,false,true);
    matmul2d<desc,execution_simdgroup> mul;
    using S=dextents<int,2>;
    auto a=tensor(x+g.y*16*dim.x,S(dim.x,16));
    auto b=tensor(w+g.x*32*dim.x,S(dim.x,32));
    auto c=mul.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    mul.run(a,b,c);
    for(ushort i=0;i<c.get_capacity();i++){
        auto ix=c.get_multidimensional_index(i);
        uint row=g.x*32+ix[0];
        y[(g.y*16+ix[1])*dim.y+row]=bfloat(c[i]*scale[row]);
    }
}
// The body always processes one 16-row tile. Specialize the input stride
// for the convolution projections, attention output and MLP down pass.
template<int K>
inline void df_fixed8(uint n,device int8_t *w,BW x,BW y,R scale,uint group){
    constexpr auto desc=matmul2d_descriptor(16,32,dynamic_length_v<int>,false,true);
    matmul2d<desc,execution_simdgroup> mul;
    using S=dextents<int,2>;
    auto a=tensor(x,S(K,16));
    auto b=tensor(w+group*32*K,S(K,32));
    auto c=mul.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    mul.run(a,b,c);
    for(ushort i=0;i<c.get_capacity();i++){
        auto ix=c.get_multidimensional_index(i);
        uint row=group*32+ix[0];
        y[ix[1]*n+row]=bfloat(c[i]*scale[row]);
    }
}
kernel void df_fixed_small(constant uint2 &dim,device int8_t *w,BW x,BW y,R scale,
                           uint2 g [[threadgroup_position_in_grid]]){
    df_fixed8<3072>(dim.y,w,x,y,scale,g.x);
}
kernel void df_fixed_down(constant uint2 &dim,device int8_t *w,BW x,BW y,R scale,
                          uint2 g [[threadgroup_position_in_grid]]){
    df_fixed8<12288>(3072,w,x,y,scale,g.x);
}
// All Q/K/V matrices have the same inner width. One 32-channel tile per
// SIMD group; the output stays planar for the existing RoPE and KV passes.
kernel void df_qkv8(BW x,device int8_t *w,R scale,BW q,BW k,BW v,
                    uint2 g [[threadgroup_position_in_grid]]){
    constexpr auto desc=matmul2d_descriptor(16,32,dynamic_length_v<int>,false,true);
    matmul2d<desc,execution_simdgroup> mul;
    using S=dextents<int,2>;
    auto a=tensor(x,S(3072,16));
    auto b=tensor(w+g.x*32*3072,S(3072,32));
    auto c=mul.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    mul.run(a,b,c);
    uint first=g.x*32, stride=first<3072?3072:1024;
    BW y=first<3072?q:first<4096?k:v;
    uint offset=first<3072?first:first%1024;
    for(ushort i=0;i<c.get_capacity();i++){
        auto ix=c.get_multidimensional_index(i);
        y[ix[1]*stride+offset+ix[0]]=bfloat(c[i]*scale[first+ix[0]]);
    }
}
// Retain both intermediate BF16 rounding points before the activation.
kernel void df_swiglu8(BW x,device int8_t *gate,device int8_t *up,R gs,R us,BW y,
                       uint2 g [[threadgroup_position_in_grid]]){
    constexpr auto desc=matmul2d_descriptor(16,32,dynamic_length_v<int>,false,true);
    matmul2d<desc,execution_simdgroup> mul;
    using S=dextents<int,2>;
    auto a=tensor(x,S(3072,16));
    auto b=tensor(gate+g.x*32*3072,S(3072,32));
    auto u=tensor(up+g.x*32*3072,S(3072,32));
    auto c=mul.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    auto d=mul.get_destination_cooperative_tensor<decltype(a),decltype(u),float>();
    mul.run(a,b,c);
    mul.run(a,u,d);
    for(ushort i=0;i<c.get_capacity();i++){
        auto ix=c.get_multidimensional_index(i);
        uint row=g.x*32+ix[0];
        float z=float(bfloat(c[i]*gs[row])),v=float(bfloat(d[i]*us[row]));
        y[ix[1]*12288+row]=bfloat(z*v/(1.f+exp(-z)));
    }
}
kernel void df_mm(constant uint2 &dim,BW w,BW x,BW y,uint2 g [[threadgroup_position_in_grid]]){
    constexpr auto desc=matmul2d_descriptor(16,32,dynamic_length_v<int>,false,true);
    matmul2d<desc,execution_simdgroup> mul;
    using S=dextents<int,2>;
    auto a=tensor(x+g.y*16*dim.x,S(dim.x,16));
    auto b=tensor(w+g.x*32*dim.x,S(dim.x,32));
    auto c=mul.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    mul.run(a,b,c);
    for(ushort i=0;i<c.get_capacity();i++){
        auto ix=c.get_multidimensional_index(i);
        y[(g.y*16+ix[1])*dim.y+g.x*32+ix[0]]=bfloat(c[i]);
    }
}
// Only proposal slots 1..3 feed the four-node tree. Stream the existing
// int8 screening index once for all three; target verification stays exact.
#ifdef NANO_LEX_COMPARE
kernel void df_lex_pack(device const bfloat4 *w,device const uint *lex,
                        device char4 *q,device float2 *bounds,ID,LANE){
    uint row=i/32;
    w+=lex[row]*768;
    float peak=0;
    for(uint j=l;j<768;j+=32){
        float4 a=abs(float4(w[j]));
        peak=max(peak,max(max(a.x,a.y),max(a.z,a.w)));
    }
    float scale=max(simd_max(peak)/127.f,1e-20f);
    for(uint j=l;j<768;j+=32) q[row*768+j]=char4(rint(float4(w[j])/scale));
    if(!l) bounds[row]=float2(scale,0);
}
#endif
kernel void df_short_head(device const char4 *q,device const float2 *bounds,
                           device const bfloat4 *x,BW out,ID,LANE){
    uint row=i/32;
    float s[3]={};
    for(uint j=l;j<768;j+=32){
        float4 w=float4(q[row*768+j]);
        FOR_UNROLL(uint t=0;t<3;t++) s[t]+=dot(w,float4(x[(t+1)*768+j]));
    }
    FOR_UNROLL(uint t=0;t<3;t++){
        float v=simd_sum(s[t]);
        if(!l) out[(t+1)*65536+row]=bfloat(v*bounds[row].x);
    }
}
// Four inputs, one pass over each row. Fuse all ten K/V projections into
// a single row grid. Keep the nonlinear RMS normalization between GEMMs.
kernel void ctx_pack(device const bfloat4 *w,device char4 *q,F scales,
                     constant uint2 &cfg,ID,LANE){
    uint row=i/32,n=cfg.x/4;
    w+=row*n;
    q+=(cfg.y+row)*n;
    float peak=0;
    for(uint j=l;j<n;j+=32){
        float4 a=abs(float4(w[j]));
        peak=max(peak,max(max(a.x,a.y),max(a.z,a.w)));
    }
    float scale=max(simd_max(peak)/127.f,1e-20f);
    for(uint j=l;j<n;j+=32) q[j]=char4(rint(float4(w[j])/scale));
    if(!l) scales[row+cfg.y]=scale;
}
kernel void ctx_dot(device const char4 *w,R scale,device const bfloat4 *x,
                    BW y,constant uint2 &cfg,ID,LANE){
    uint row=i/32,n=cfg.x/4;
    w+=row*n;
    float s[4]={};
    for(uint j=l;j<n;j+=32){
        float4 a=float4(w[j]);
        FOR_UNROLL(uint t=0;t<4;t++) s[t]+=dot(a,float4(x[t*n+j]));
    }
    FOR_UNROLL(uint t=0;t<4;t++){
        float v=simd_sum(s[t]);
        if(!l) y[t*cfg.y+row]=bfloat(v*scale[row]);
    }
}
kernel void ctx_split(BR proj,BW k,BW v,constant uint2 &cfg,ID){
    uint j=(i/1024)*10240+cfg.y*2048+i%1024;
    k[i]=proj[j];v[i]=proj[j+1024];
}
kernel void df_embed(BR emb,BW x,constant uint *p,GRID){
    x[grid.y*3072+grid.x]=emb[(grid.y?999:p[0])*3072+grid.x];
}
kernel void df_norm(BR x,BR w,BW y,GRID){
    threadgroup float tmp[8];
    float sum=0;
    x+=grid.y*3072;y+=grid.y*3072;
    for(uint i=grid.x;i<3072;i+=256) sum+=float(x[i])*float(x[i]);
    float r=rsqrt(reduce_sum(sum,grid.x,8,tmp)/3072.f+1e-6f);
    for(uint i=grid.x;i<3072;i+=256) y[i]=bfloat(float(x[i])*r*float(w[i]));
}
kernel void df_conv(BR x,BR dyn,BR base,BW y,constant uint &side,GRID){
    uint i=grid.x,t=grid.y;
    float val=0;
    for(uint j=0;j<4 && j<=t;j++){
        float w=float(base[(side*4+j)*3072+i])+float(dyn[t*1536+(side*4+j)*192+i/16]);
        val+=w*float(x[(t-j)*3072+i]);
    }
    uint at=t*3072+i;
    y[at]=bfloat(val+(side?float(y[at]):0.f));
}
kernel void df_gate(BW gate,BR up,GRID){
    uint j=grid.y*12288+grid.x;
    float z=float(gate[j]);
    gate[j]=bfloat(z*float(up[j])/(1.f+exp(-z)));
}
// Qwen-style split-half RoPE on layers 0..3. The full attention layer
// uses no positional rotation. Store context and proposals in one cache;
// the next accepted prefix overwrites the speculative suffix.
kernel void df_kv(BR src,BR v,BR norm,BW dst,constant uint *p,constant uint2 &cfg,GRID,LANE){
    uint h=grid.x/32,t=grid.y,pos=p[1]+t;
    uint stride=cfg.x?3072:1024;
    uint j=t*stride+h*128+l;
    float4 a=float4(src[j],src[j+32],src[j+64],src[j+96]);
    a*=rsqrt(simd_sum(dot(a,a))/128.f+1e-6f);
    uint b=h*128+l;
    a*=float4(norm[l],norm[l+32],norm[l+64],norm[l+96]);
    if(cfg.y<4){
        float2 angle=float(pos)*exp2(float2(l,l+32)*(-13.28771238f/64.f));
        float2 c=cos(angle),s=sin(angle);
        a=float4(a.xy*c-a.zw*s,a.zw*c+a.xy*s);
    }
    uint at=cfg.x?t*3072+b:pos*2048+b;
    for(uint u=0;u<4;u++){
        dst[at+u*32]=bfloat(a[u]);
        if(!cfg.x) dst[at+1024+u*32]=v[j+u*32];
    }
}
kernel void df_attn(device const bfloat4 *q,device const bfloat4 *kv,device bfloat4 *y,
                    constant uint *p,constant uint2 &cfg,GRID,LANE){
    uint h=grid.x/256,t=grid.y,g=grid.x%256/32;
    uint b=(t*24+h)*32+l;
    float4 query=float4(q[b]),val=0;
    float peak=-INFINITY,sum=0;
    uint start=cfg.y<4 && p[1]>4096?p[1]-4096:0;
    for(uint j=start+g;j<p[1]+16;j+=8){
        uint at=j*512+(h/3)*32+l;
        float z=simd_sum(dot(query,float4(kv[at])))*0.08838834765f;
        float next=max(peak,z),scale=exp(peak-next),w=exp(z-next);
        val=val*scale+w*float4(kv[at+256]);
        sum=sum*scale+w;
        peak=next;
    }
    threadgroup float4 partial[256];
    threadgroup float2 stats[8];
    partial[g*32+l]=val;
    if(!l) stats[g]=float2(peak,sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!g){
        peak=simd_max(l<8?stats[l].x:-INFINITY);
        val=0;sum=0;
        for(uint j=0;j<8;j++){
            float w=exp(stats[j].x-peak);
            val+=partial[j*32+l]*w;sum+=stats[j].y*w;
        }
        y[b]=bfloat4(val/sum);
    }
}
