// NANO_YIELD: choose the shape of the four-row MTP 957 tree in every cycle.
//   wide   root + three siblings, when the first pick is unlikely. No second pass.
//   fork   root, pick, child and the best sibling at either depth, as CDF3.
//   deep   a third MTP pass, when both picks are likely; its leaf competes
//          with the fork's leaf.
// Only the draft and its topology change. Target rows, their draws and ctl are
// read-only here. Append after nano_fork_select.metal and nano_fork_high.metal.
//
// y (512 words): 0 mask (1 wide, 2 deep), 1 cost of a pass in tokens, 2 value of
// the second pass per root hit, 3 expected third hit; 8 passes opened, 9 outcome,
// 10 P(pick), 11 value of the leaf, 12 P(pick and child); 16+8r four candidates and
// their values in pass r; 64+48r group counts of pass r+1 (CPU), 160+144r their
// indirect arguments (GPU).
// Outcome: 0 second pass opened but absent, 1 wide, 2 fork, 3 fork after a third
// pass, 4 deep, 5 third pass opened but absent.
// The passes 1 and 2 are dispatched indirectly. A pass also checks y[8], so that
// stale arguments could only waste a pass or leave the tree of the pass before.
inline float yield_band(float a,float p,float var){
    float b=a+p;
    return 0.5f*(b*rsqrt(b*b+var)-a*rsqrt(a*a+var));
}
// P(target token = candidate | its draw u). Nonnegative least squares over
// 2556 traced cycles, held out by request. p and cdf are the draft's.
inline float yield_value(float cdf,float p,float u,float temp,bool root){
    if(!(p>0.f)) return 0.f;
    if(temp<=0.f) return min(p,1.f);
    float a=cdf-u,p4=p*p*p*p;
    float4 b=float4(yield_band(a,p,0.0003f),yield_band(a,p,0.04f),yield_band(a,p,0.15f),p);
    return clamp(root?dot(b,float4(0.100f,0.120f,0.270f,0.220f))+0.259f*p4
                     :dot(b,float4(0.092f,0.064f,0.326f,0.218f))+0.257f*p4,0.f,1.f);
}
// Top three of the short head and the recent high IDs, and the token where the
// draft's own distribution crosses u. Ascending ID order, as the target sampler.
inline void yield_scan(device const MtpTileStat *tiles,R z,device const uint *highIds,R highScores,
                       float temp,float logMinP,float u,bool root,ushort l,
                       thread uint4 &id,thread float4 &value){
    MtpTileStat ta=tiles[l],tb=tiles[l+32u];
    uint M=highIds[0];
    float h1,h2,h3;uint i1,i2,i3;
    mtp_high_top3(highIds,highScores,M,l,h1,i1,h2,i2,h3,i3);
    float4 m=-INFINITY;
    id=262144u;
    for(uint k=0;k<3;k++){
        float bm=-INFINITY;uint bi=262144u;
        const float tm[6]={ta.m1,ta.m2,ta.m3,tb.m1,tb.m2,tb.m3};
        const uint ti[6]={ta.id1,ta.id2,ta.id3,tb.id1,tb.id2,tb.id3};
        for(uint j=0;j<6;j++){
            if((k>0 && ti[j]==id.x) || (k>1 && ti[j]==id.y)) continue;
            if(tm[j]>bm || (tm[j]==bm && ti[j]<bi)){bm=tm[j];bi=ti[j];}
        }
        const float hm[3]={h1,h2,h3};
        const uint hi[3]={i1,i2,i3};
        if(!l) for(uint j=0;j<3;j++){
            if(hi[j]>=262144u || (k>0 && hi[j]==id.x) || (k>1 && hi[j]==id.y)) continue;
            if(hm[j]>bm || (hm[j]==bm && hi[j]<bi)){bm=hm[j];bi=hi[j];}
        }
        float best=simd_max(bm);
        m[k]=best;id[k]=simd_min(bm==best?bi:262144u);
    }
    float inv=1.f/mtp_eff_temp(temp),cut=mtp_tail_cut(temp,logMinP),top=m.x;
    float da=(ta.m1-top)*inv,db=(tb.m1-top)*inv;
    float wa=da>=cut?ta.sum*exp(da):0.f,wb=db>=cut?tb.sum*exp(db):0.f;
    float lo=simd_sum(wa),low=lo+simd_sum(wb),acc=0.f;
    for(uint k=l;k<M;k+=32u){
        float d=(highScores[k]-top)*inv;
        if(d>=cut) acc+=exp(d);
    }
    float high=simd_sum(acc),Z=max(low+high,1.f);
    float pa=simd_prefix_exclusive_sum(wa),pb=lo+simd_prefix_exclusive_sum(wb);
    float4 cdf=0.f,p=0.f;
    for(uint k=0;k<3;k++){
        uint t=id[k];
        if(t>=262144u) continue;
        float before;
        if(t<65536u){
            ushort g=t>>10;
            float ga=simd_shuffle(pa,ushort(g&31)),gb=simd_shuffle(pb,ushort(g&31));
            before=(g<32?ga:gb)+mtp_tile_cdf_before(z,t,top,inv,cut,l);
        }else before=low+mtp_high_cdf_before(highIds,highScores,M,t,top,inv,cut,l);
        float d=(m[k]-top)*inv;
        cdf[k]=before/Z;p[k]=d>=cut?exp(d)/Z:0.f;
    }
    if(temp>0.f){
        float mass=clamp(u,0.f,1.f)*Z;
        uint ca=wa>0.f && pa+wa>=mass?uint(l):64u,cb=wb>0.f && pb+wb>=mass?uint(l)+32u:64u;
        uint g=simd_min(min(ca,cb)),t;float zt,ct,pt;
        if(g<64u){
            float ga=simd_shuffle(pa,ushort(g&31)),gb=simd_shuffle(pb,ushort(g&31));
            mtp_find_u_token(z,g,g<32u?ga:gb,mass,top,inv,cut,Z,id.x,top,cdf.x,l,t,zt,ct,pt);
        }else mtp_high_find_u(highIds,highScores,M,low,mass,top,inv,cut,Z,id.x,top,cdf.x,l,t,zt,ct,pt);
        if(all(t!=id.xyz)){id.w=t;cdf.w=ct;p.w=pt;}
    }
    for(uint k=0;k<4;k++) value[k]=yield_value(cdf[k],p[k],u,temp,root);
}
inline void yield_open(device uint *y,uint r,bool on,ushort l){
    for(uint k=l;k<48;k+=32){
        device uint *a=y+160+144*r+3*k;
        a[0]=on?y[64+48*r+k]:0u;a[1]=1;a[2]=1;
    }
}
template<uint Pass>
inline void yield_pass(device const MtpTileStat *tiles,device uint2 *next,device uint2 *p,R z,
                       device const uint *ctl,device uint *y,device const uint *highIds,R highScores,ushort l){
    if(Pass && y[8]!=Pass) return;
    uint4 id;float4 v;
    float temp=as_type<float>(ctl[2]);
    yield_scan(tiles,z,highIds,highScores,temp,as_type<float>(ctl[3]),
               as_type<float>(ctl[4+ctl[0]+Pass]),Pass==0,l,id,v);
    uint mask=y[0];
    float cost=as_type<float>(y[1]);
    bool open=false;
    if(Pass==0){
        // Two best siblings of the pick; the second top survives any tie.
        uint a=v.z>v.y?2:1,b=3-a;
        if(id.w<262144u){if(v.w>v[a]){b=a;a=3;}else if(v.w>v[b]) b=3;}
        bool wide=(mask&1) && v[b]+cost>v.x*as_type<float>(y[2]);
        open=!wide;
        yield_open(y,0,open,l);yield_open(y,1,false,l);
        if(!l){
            // The complete wide tree also when the second pass is opened: the
            // fallback until that pass replaces row 2.
            next[1]=uint2(id.x,next[0].y+1);
            p[1].x=id.x;p[2].x=id[b];p[3].x=id[a];
            p[18]=p[19]=uint2(0,1);p[22]=uint2(2u<<2,0);p[23]=uint2(3u<<2,0);
            y[8]=open;y[9]=wide;y[10]=as_type<uint>(v.x);y[11]=as_type<uint>(v[a]);
        }
    }else if(Pass==1){
        float pick=as_type<float>(y[10]),leaf=as_type<float>(y[11]);
        uint a=v.z>v.y?2:1;
        if(id.w<262144u && v.w>v[a]) a=3;
        bool child=pick*v[a]>leaf;
        leaf=max(leaf,pick*v[a]);
        float both=pick*v.x;
        open=(mask&2) && both*as_type<float>(y[3])>leaf+cost;
        yield_open(y,1,open,l);
        if(!l){
            next[2]=uint2(id.x,next[0].y+2);
            p[2].x=id.x;p[18]=uint2(1,2);p[22]=uint2((1u<<2)|(2u<<4),0);
            if(child){p[3].x=id[a];p[19]=uint2(1,2);p[23]=uint2((1u<<2)|(3u<<4),0);}
            y[8]=open?2:1;y[9]=open?5:2;y[11]=as_type<uint>(leaf);y[12]=as_type<uint>(both);
        }
    }else if(!l){
        uint a=0;
        for(uint k=1;k<4;k++) if(id[k]<262144u && v[k]>v[a]) a=k;
        bool deep=as_type<float>(y[12])*v[a]>as_type<float>(y[11]);
        if(deep){p[3].x=id[a];p[19]=uint2(2,3);p[23]=uint2((1u<<2)|(2u<<4)|(3u<<6),0);}
        y[8]=3;y[9]=deep?4:3;
    }
    if(!l) for(uint k=0;k<4;k++){y[16+8*Pass+k]=id[k];y[20+8*Pass+k]=as_type<uint>(v[k]);}
}
#define YIELD_ARGS device const MtpTileStat *tiles,device uint2 *next,device uint2 *p,R z,device const uint *ctl, \
                   device uint *y,device const uint *highIds,R highScores,LANE
kernel void mtp_yield1(YIELD_ARGS){yield_pass<0>(tiles,next,p,z,ctl,y,highIds,highScores,l);}
kernel void mtp_yield2(YIELD_ARGS){yield_pass<1>(tiles,next,p,z,ctl,y,highIds,highScores,l);}
kernel void mtp_yield3(YIELD_ARGS){yield_pass<2>(tiles,next,p,z,ctl,y,highIds,highScores,l);}
