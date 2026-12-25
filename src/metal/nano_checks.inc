// Weight-free regression checks. Run independently from the model server.
static uint32_t checkSeed=37;
static float checkValue(void){
    checkSeed=checkSeed*1664525+1013904223;
    return (int32_t)checkSeed*0x1p-31f;
}
// The sparse kernel reproduces the compiler's reduction order on M5.
// Test it against the active driver before assigning any model weights.
extern void *nano_fill(void *,int,size_t);
static int sparseCompatible(void){
    enum { count=40, blocks=128*768 };
    Ref w=buf(blocks*17/4),q=buf(blocks*4),ex=buf(blocks/4);
    Ref x=buf(count*4096),p=buf(4*20),ord=buf(count),m=buf(count*128);
    Ref tmp=buf(count*768*32),a=buf(count*768),b=buf(count*768),c=buf(10*768);
    Ref tiled=buf(count*768),other=buf(count*768),routes=buf(4+10*BATCH+4*512);
    uint8_t *raw=w.b.contents;
    uint32_t seed=48397;
    for(size_t i=0;i<blocks*17;i++){
        seed=seed*1664525+1013904223;
        raw[i]=i%17?(seed>>24):116+(seed>>29);
    }
    nano_fill(p.b.contents,0,p.b.length);
    for(unsigned j=0;j<count;j++) ((unsigned *)ord.b.contents)[j]=j;
    for(size_t i=0;i<count*4096;i++){
        float v=checkValue();
        ((float *)x.b.contents)[i]=i<4096?0:i<8192?v:v>.68f?v*v:0;
    }
    Ref ps=buf(2*BATCH+2);
    ((unsigned *)ps.b.contents)[2*BATCH]=4;
    static Graph check;
    check.n=0;
    push(&check,@"sp_tile_pack",blocks/4,256,(Ref[]){w,q,ex},3);
    push(&check,@"expert_down",10*768*8,128,(Ref[]){w,x,c,p},4);
    push(&check,@"grouped_down",count*768*8,128,(Ref[]){w,x,a,p,ord},5);
    push(&check,@"sp_masks",count*4096,256,(Ref[]){x,m},2);
    push(&check,dualSpan?@"sp_dual_span":@"sp_scalar",count*768*(dualSpan?4:8),128,(Ref[]){q,ex,x,m,p,ord,tmp},7);
    push(&check,@"sp_join",count*768*32,128,(Ref[]){tmp,b},2);
    push(&check,@"route_map",512,512,(Ref[]){p,routes,ps},3);
    push(&check,@"tiled_down",768,32,(Ref[]){w,x,tiled,routes},4);
    check.steps[check.n-1].grid=EXPERT_TILES;
    push(&check,@"sp_tiled_down",384,32,(Ref[]){q,x,other,routes,ex},5);
    check.steps[check.n-1].grid=EXPERT_TILES;
    id<MTLCommandBuffer> cmd=encodeGraph(&check,check.n,4,4,0);
    [cmd commit];[cmd waitUntilCompleted];
    int ok=cmd.status==MTLCommandBufferStatusCompleted &&
        nano_prefix(a.b.contents,b.b.contents,count*768)==count*768 &&
        nano_prefix(c.b.contents,b.b.contents,10*768)==10*768 &&
        nano_prefix(tiled.b.contents,other.b.contents,count*768)==count*768;
    Ref refs[]={w,q,ex,x,p,ord,m,tmp,a,b,c,tiled,other,routes,ps};
    for(unsigned i=0;i<sizeof refs/sizeof refs[0];i++) [refs[i].b release];
    return ok;
}
// The original fast-math compiler's dot folding order is driver-dependent.
// Require bit equality with both existing dispatches before enabling MX up.
static int byteUpCompatible(void){
    enum { nr=40, n=4096, blocks=4*n*24 };
    Ref w=buf(blocks*17/4),x=buf(4*768),p=buf(80),ord=buf(nr),a=buf(nr*n),b=buf(nr*n);
    uint8_t *raw=w.b.contents;
    uint32_t seed=739;
    for(size_t i=0;i<w.b.length;i++){
        seed=seed*1664525+1013904223;
        raw[i]=i%17?(seed>>24):116+(seed>>29);
    }
    for(unsigned i=0;i<4*768;i++){
        seed=seed*1664525+1013904223;
        ((float *)x.b.contents)[i]=(int32_t)seed*0x1p-31f;
    }
    for(unsigned i=0;i<nr;i++){
        ((unsigned *)p.b.contents)[i/10*20+i%10]=(i+i/10)%4;
        ((unsigned *)ord.b.contents)[i]=nr-1-i;
    }
    Ref saved=params;
    params=buf(2*BATCH+2);
    static Graph g;
    int ok=1;
    for(unsigned rows=1;rows<=4;rows*=4){
        g.n=0;
        unsigned t=rows*10*n*8;
        push(&g,rows==1?@"expert_up":@"grouped_up",t,128,(Ref[]){w,x,a,p,ord},rows==1?4:5);
        push(&g,rows==1?@"byte_up_single":@"byte_up_group",t,128,(Ref[]){w,x,b,p,ord},rows==1?4:5);
        execute(&g,g.n,0);
        ok&=nano_prefix(a.b.contents,b.b.contents,rows*10*n)==rows*10*n;
    }
    Ref refs[]={w,x,p,ord,a,b,params};
    for(unsigned i=0;i<sizeof refs/sizeof refs[0];i++) [refs[i].b release];
    params=saved;
    return ok;
}
static void checkRouter(void){
    enum { N=512*3072, rows=8 };
    Ref src=buf(N),packed=buf(N/2),x=buf(rows*3072),a=buf(rows*512),b=buf(rows*512);
    uint32_t *bits=src.b.contents;
    uint16_t *out=packed.b.contents;
    for(unsigned i=0;i<N;i++) bits[i]=(i&65535u)<<16;
    require(nano_router_pack(bits,out),"router packing");
    for(unsigned i=0;i<N;i++) require(out[i]==(bits[i]>>16),"router high bits");
    for(unsigned j=0;j<16;j++){
        unsigned i=j&1?N-16+j:j;
        bits[i]|=1u<<j;
        require(!nano_router_pack(bits,out),"lossy router accepted");
        bits[i]&=0xffff0000u;
    }
    for(unsigned i=0;i<N;i++){
        float v=checkValue()*.02f;
        memcpy(bits+i,&v,4);
        bits[i]&=0xffff0000u;
    }
    for(unsigned i=0;i<rows*3072;i++) ((float *)x.b.contents)[i]=checkValue();
    require(nano_router_pack(bits,out),"router repack");
    static Graph g;
    push(&g,@"router",512*32,128,(Ref[]){src,x,a},3);
    push(&g,@"router16",512*32,128,(Ref[]){packed,x,b},3);
    g.steps[0].grid=g.steps[1].grid=ROWS;
    ((unsigned *)params.b.contents)[2*BATCH]=rows;
    execute(&g,g.n,rows);
    require(!memcmp(a.b.contents,b.b.contents,rows*512*4),"router probabilities differ");
    for(unsigned width=2;width<=4;width*=2){
        memset(b.b.contents,0xff,rows*512*4);
        g.n=0;
        for(unsigned t=0;t<rows;t+=4){
            push(&g,@"router16",512*32,128,(Ref[]){packed,{x.b,t*3072*4,0},{b.b,t*512*4,0}},3);
            routeWidth(&g.steps[g.n-1],width);
        }
        execute(&g,g.n,4);
        require(!memcmp(a.b.contents,b.b.contents,rows*512*4),"batched router probabilities differ");
    }
    puts("Router: paired and four-row results match FP32");
    puts("Router: all high halves exact, low-bit fallback and 4096 probabilities exact");
}
static void checkPackedGates(void){
    enum { K=3072,N=1536*K };
    Ref w=buf(N/2),q=buf((N+N/2+N/128)/4),x=buf(K*4),cfg=buf(9);
    memcpy(cfg.b.contents,(unsigned[]){K,1536,1536,K,24,24,K,72,72},36);
    for(unsigned j=0;j<4*K;j++) ((float *)x.b.contents)[j]=checkValue();
    for(unsigned j=0;j<N;j++){
        checkValue();
        ((uint16_t *)w.b.contents)[j]=j%512?(checkSeed&0x807f)|((108+((checkSeed>>17)&15))<<7):0;
    }
    static Graph g;
    push(&g,@"pack_bf",N/4,128,(Ref[]){w,q,{q.b,N,0},{q.b,N+N/2,0}},4);
    for(unsigned r=1;r<=4;r*=4){
        Ref a=buf(r*1632),b=buf(r*1632);
        for(unsigned t=0;t<2;t++){
            Ref y=t?b:a;
            NSString *kernel=t?(r==1?@"packed_gates":@"packed_gates4"):(r==1?@"ssm_gates":@"ssm_verify");
            push(&g,kernel,1632*32,128,(Ref[]){t?q:cfg,w,x,y,w,{y.b,r*1536*4,0},w,{y.b,r*1560*4,0}},8);
        }
        execute(&g,g.n,r);
        require(!memcmp(a.b.contents,b.b.contents,r*1632*4),"packed gate mismatch");
        g.n=0;
        [a.b release];[b.b release];
    }
    [w.b release];[q.b release];[x.b release];[cfg.b release];
    puts("Packed gates: single and four-row gate, alpha, beta exact");
}
static void checkPack(void){
    uint16_t *tiles=calloc(1024*128,sizeof(*tiles));
    require(tiles!=NULL,"pack test allocation");
    for(unsigned i=0;i<1024;i++){
        unsigned e=i%4==0?16:15;
        tiles[128*i+(i%128)]=(e<<7)|0x807f;
    }
    require(nano_pack_misses(tiles,1024)==256,"pack fallback threshold");
    free(tiles);
    params=buf(2*BATCH+2);
    checkRouter();
    ((unsigned *)params.b.contents)[2*BATCH]=1;
    checkPackedGates();
    const unsigned dims[]={768,1536,3072,4096,12288},n=256;
    for(unsigned t=0;t<sizeof dims/sizeof dims[0];t++){
        unsigned k=dims[t];
        Ref low=buf(k*n/4),high=buf(k*n/8),base=buf(k*n/512);
        Ref w=buf(k*n/2),x=buf(4*k),cfg=buf(3),ref=buf(4*n),y=buf(4*n);
        memcpy(cfg.b.contents,(unsigned[]){k,n,n},12);
        for(unsigned j=0;j<4*k;j++) ((float *)x.b.contents)[j]=checkValue();
        uint16_t *bits=w.b.contents;
        for(unsigned j=0;j<k*n;j++){
            checkValue();
            // Exercise both signs, every nibble, zeros and outlier fallback.
            bits[j]=(uint16_t)((checkSeed&0x807f)|((108+((checkSeed>>17)&15))<<7));
            if(j%512==0) bits[j]=0;
        }
        single.n=0;
        push(&single,@"pack_bf",k*n/4,128,(Ref[]){w,low,high,base},4);
        push(&single,@"bf_mv",n*32,128,(Ref[]){cfg,w,x,ref},4);
        push(&single,@"packed_mv",n*32,128,(Ref[]){cfg,w,x,y,low,high,base},7);
        execute(&single,single.n,1);
        require(!memcmp(ref.b.contents,y.b.contents,4*n),"packed output differs");
        single.n=0;
        push(&single,@"packed_pair_mv",n*32,128,(Ref[]){cfg,w,x,y,low,high,base},7);
        execute(&single,single.n,1);
        require(!memcmp(ref.b.contents,y.b.contents,4*n),"paired packed output differs");
        single.n=0;
        push(&single,@"bf_verify",n*32,128,(Ref[]){cfg,w,x,ref},4);
        push(&single,@"packed_pair_verify",n*32,128,(Ref[]){cfg,w,x,y,low,high,base},7);
        execute(&single,single.n,4);
        require(!memcmp(ref.b.contents,y.b.contents,16*n),"paired packed verification differs");
        for(unsigned j=0;j<k*n;j++){
            unsigned exp=((uint8_t *)base.b.contents)[j/128];
            if(exp==255){ require((j/128)%4==0,"unexpected unpacked tile");continue; }
            uint16_t nibble=(((uint16_t *)high.b.contents)[j/4]>>(4*(j%4)))&15;
            uint16_t val=((uint8_t *)low.b.contents)[j];
            require(((val&127)|((val&128)<<8)|((exp+nibble)<<7))==bits[j],"BF16 roundtrip");
        }
    }
    puts("BF16 packing: all five input widths exact");
}
// Compare each fused step with the original graph, before generation.
// Use the loaded INT8 weights and synthetic BF16 inputs. No KV writes.
static void checkFusedDraft(void){
    require(draftFuse==7,"draft projection check requires NANO_DF_FUSE=7");
    Graph *fused=&fusedDraft[6];
    static Graph before,after;
    Ref outputs[3]={buf(16*6144),buf(16*1536),buf(16*1536)};
    unsigned i=0,checked=0,values=0;
    ((unsigned *)params.b.contents)[2*BATCH]=16;
    for(unsigned j=0;j<fused->n;j++){
        Step step=fused->steps[j],*s=bodyDraft.steps+i;
        if(s->pipeline!=pipelines[@"df_mm8"]){ i++;continue; }
        unsigned qkv=step.pipeline==pipelines[@"df_qkv8"];
        unsigned mlp=step.pipeline==pipelines[@"df_swiglu8"];
        before.n=qkv || mlp?3:1;
        memcpy(before.steps,s,before.n*sizeof(Step));
        after.n=1;
        unsigned k=*(unsigned *)s->args[0].b.contents;
        uint16_t *x=s->args[2].b.contents;
        for(unsigned t=0;t<16*k;t++){
            float v=checkValue();
            uint32_t bits;memcpy(&bits,&v,4);x[t]=bits>>16;
        }
        unsigned count=qkv?3:1;
        for(unsigned t=0;t<count;t++) step.args[mlp?5:3+t]=outputs[t];
        after.steps[0]=step;
        execute(&before,before.n,16);
        execute(&after,1,16);
        for(unsigned t=0;t<count;t++){
            unsigned n=s[t].threads*(mlp && s[2].grid==FOUR?4:16);
            require(!memcmp(s[t].args[3].b.contents,outputs[t].b.contents,n*2),"draft fusion mismatch");
            values+=n;
        }
        i+=before.n;checked+=mlp?2:count;
    }
    require(i==bodyDraft.n && checked==45,"draft fusion coverage");
    fprintf(stderr,"draft fusion: %u projections, %u BF16 values exact\n",checked,values);
    for(unsigned t=0;t<3;t++) [outputs[t].b release];
}
static void checkTaps(void){
    enum { rows=8, k=3072 };
    Ref s=buf(rows*3*k),r=buf(3),norm=buf(k),x=buf(rows*k),dest=buf(rows*5*k/2);
    static Graph g;
    for(unsigned i=0;i<rows*3*k;i++) ((float *)s.b.contents)[i]=checkValue();
    for(unsigned t=0;t<5;t++){
        for(unsigned i=0;i<3;i++) ((float *)r.b.contents)[i]=checkValue();
        for(unsigned i=0;i<k;i++) ((float *)norm.b.contents)[i]=checkValue();
        g.n=0;
        push(&g,@"read_hc",256,256,(Ref[]){s,r,norm,x},4);
        push(&g,@"df_tap_norm",256,256,(Ref[]){s,r,dest,dfConfig(t,0),norm},5);
        g.steps[0].grid=g.steps[1].grid=ROWS;
        execute(&g,g.n,rows);
        for(unsigned i=0;i<rows*k;i++){
            uint32_t bits;
            memcpy(&bits,(float *)x.b.contents+i,4);
            uint16_t expected=(bits+0x7fff+((bits>>16)&1))>>16;
            require(((uint16_t *)dest.b.contents)[(i/k*5+t)*k+i%k]==expected,"normalized tap mismatch");
        }
    }
    puts("DFlash2: 122880 normalized tap values match BF16(read_hc)");
}
static void checkDraft8(void){
    // Detect a transposed tensor tile or a per-row scale indexed by tile
    // rather than output channel. Use the real widths, including down_proj.
    enum { n=64 };
    params=buf(2*BATCH+2);
    checkTaps();
    ((unsigned *)params.b.contents)[2*BATCH]=16;
    for(unsigned k=3072;k<=12288;k*=4){
        Ref w=buf(n*k/2),q=buf(n*k/4),scale=buf(n),x=buf(16*k/2),y=buf(16*n/2);
        uint16_t *weights=w.b.contents,*in=x.b.contents,*out=y.b.contents;
        for(unsigned i=0;i<n*k+16*k;i++){
            float value=checkValue();
            if(i<n*k) value*=i<k?0.f:(float)(1u<<((i/k)%6))*0x1p-6f;
            uint32_t bits;memcpy(&bits,&value,4);
            if(i<n*k) weights[i]=bits>>16;
            else in[i-n*k]=bits>>16;
        }
        single.n=0;
        push(&single,@"ctx_pack",n*32,128,(Ref[]){w,q,scale,dfConfig(k,0)},4);
        push(&single,@"df_mm8",n,32,(Ref[]){dfConfig(k,n),q,x,y,scale},5);
        execute(&single,single.n,16);
        double err=0,norm=0;
        for(unsigned t=0;t<16;t++) for(unsigned j=0;j<n;j++){
            double expected=0;
            for(unsigned i=0;i<k;i++)
                expected+=dfFloat(weights[j*k+i])*dfFloat(in[t*k+i]);
            double d=dfFloat(out[t*n+j])-expected;
            err+=d*d;norm+=expected*expected;
        }
        printf("Draft BF16 x INT8 k=%u relative L2 %.6f\n",k,sqrt(err/norm));
        require(err<1e-4*norm,"draft INT8 tensor projection");
    }
}
static void checkDraw(void){
    const unsigned widths[]={1,4,8};
    uint64_t seed=0;
    for(unsigned i=0;i<4096;i++){
        uint64_t states[10]={seed};
        unsigned width=widths[i%3],ctl[49]={0};
        nano_draw(states,ctl,width,.25f);
        require(states[0]==seed && !states[width+1] && !ctl[4+width] && !ctl[40+width],"ASM draw bounds");
        unsigned full[49];memset(full,0xff,sizeof full);
        uint64_t prefix[10]={seed};
        nano_init_draw(prefix,full,width,42,width,.25f,1.f,-5.f);
        ctl[1]=42;ctl[30]=width;ctl[48]=~0u;
        memcpy(ctl+2,(float[]){1.f,-5.f},8);
        require(!memcmp(full,ctl,sizeof full) && !memcmp(prefix,states,sizeof prefix),"ASM draw init");
        for(unsigned j=0;j<width;j++){
            seed=seed*6364136223846793005ULL+1442695040888963407ULL;
            float u=(seed>>32)*0x1p-32f,band;
            memcpy(&band,ctl+40+j,4);
            require(states[j+1]==seed && !memcmp(&u,ctl+4+j,4),"ASM draw mismatch");
            if(width>1) require(fabsf(band-.0625f*(.25f+3*u*(1-u)))<1e-7f,"ASM proposal width");
        }
    }
    puts("ARM64 draw: all RNG prefixes and sampling uniforms exact");
    static float z[262144];
    static unsigned out[262145];
    for(unsigned j=0;j<262144;j++) z[j]=j%17==0?(float)(j%31)-30:-INFINITY;
    z[15]=z[16]=z[262143]=1;
    require(nano_peak(z)==1,"NEON logit peak");
    float cutoffs[]={-INFINITY,-5,0,1,2};
    for(unsigned j=0;j<5;j++){
        unsigned n=nano_candidates(z,out,cutoffs[j]),k=0;
        for(unsigned i=0;i<262144;i++) if(z[i]>=cutoffs[j])
            require(k<n && out[k++]==i,"NEON candidate order");
        require(n==k && !out[262144],"NEON candidate count");
    }
    require(nano_credit(112,4,1,25)==128 && nano_credit(18,2,2,25)==0 &&
            nano_credit(8,1,1,25)==-1,"draft credit");
    for(unsigned hits=0;hits<=48;hits++) for(unsigned cycles=1;cycles<=2;cycles++){
        unsigned window[2]={14,hits};
        require(nano_window(window,1,0,6) && window[0]==15 && window[1]==hits,"early draft cutoff");
        require(nano_window(window,cycles,0,6)==(8*hits>=6*(15+cycles)) &&
                !window[0] && !window[1],"draft cutoff boundary");
    }
    float mass[16]={};
    for(unsigned i=0;i<8;i++) mass[i]=1;
    require(nano_probe(mass,.5f,32,0) && !nano_probe(mass,.51f,32,0) &&
            !nano_probe(mass,.5f,48,1) && !nano_probe(mass,.5f,65,1) &&
            nano_probe(mass,.5f,256,9),"draft resume threshold");
    puts("ARM64 candidate IDs, ties, cutoff and credit boundaries exact");
}
// Put the smaller ID exactly between the fused and twice-rounded cutoffs.
// u=.001 selects it iff the min-p filter retains it. Alternate both
// directions of the rounding error and exercise all four verifier rows.
static void checkTreeCutoff(void){
    enum { V=262144 };
    Ref z=buf(4*V),peaks=buf(4*512),ctl=buf(48),idsOut=buf(4*V);
    static Graph g;
    push(&g,@"tree_peaks",V,256,(Ref[]){z,peaks},2);
    push(&g,@"tree_sample",1024,256,(Ref[]){z,peaks,params,ctl,idsOut},5);
    float *v=z.b.contents;
    for(unsigned i=0;i<4*V;i++) v[i]=-INFINITY;
    float logMin=nano_logf(.005f);
    unsigned cases=0,wrong=0;
    for(unsigned j=800;j<=2600 && cases<32;j++){
        float temp=j*.00037f;
        volatile float margin=temp*logMin;
        float fused=fmaf(temp,logMin,4.f),split=4.f+margin;
        if(fused==split || (fused<split)!=(cases%2==0)) continue;
        unsigned *c=ctl.b.contents;
        uint64_t seeds[5]={0};
        nano_init_draw(seeds,c,4,2,0,0,temp,logMin);
        for(unsigned r=0;r<4;r++){
            ((unsigned *)params.b.contents)[33+2*r]=r;
            memcpy(c+4+r,&(float){.001f},4);
            v[r*V+r*1024]=fminf(fused,split);
            v[r*V+V-1]=4.f;
        }
        execute(&g,g.n,0);
        for(unsigned r=0;r<4;r++)
            wrong+=c[32+r]!=(fused<split?r*1024:V-1);
        cases++;
    }
    printf("Metal vs ARM64 min-p: %u mismatches in %u boundary draws\n",wrong,4*cases);
    require(cases==32 && !wrong,"tree min-p rounding");
    Ref live=buf(4*2048);
    unsigned *c=ctl.b.contents;
    uint32_t expected[4];
    for(unsigned t=0;t<36;t++){
        for(unsigned i=0;i<4*V;i++) v[i]=-INFINITY;
        for(unsigned r=0;r<4;r++){
            for(unsigned j=0;j<(1u<<(t%18));j++)
                v[r*V+((j*7919+r*127+t)%V)]=(int)(j%13)-6.f;
            v[r*V+V-1]=6.f;
            memcpy(c+4+r,&(float){(t*4+r)/144.f},4);
        }
        memcpy(c+2,&(float){t%7?1.f:0.f},4);
        compactDraw(&g,live,0);
        execute(&g,g.n,0);
        memcpy(expected,c+32,16);
        memset(c+32,0xff,16);
        compactDraw(&g,live,1);
        execute(&g,g.n,0);
        require(!memcmp(expected,c+32,16),"live tree draw differs");
    }
    puts("Tree live masks: 144 dense vs compact draws exact");
    memset(params.b.contents,0,params.b.length);
}
static void checkStateAt(int tree,unsigned blockPos,unsigned singlePos){
    if(tree) checkDraw();
    params=buf(2*BATCH+2);
    if(tree) checkTreeCutoff();
    unsigned *p=params.b.contents;
    const unsigned width=tree?4:8;
    Ref x=buf(width*16896),copy=buf(width*16896),coeff=buf(16896*4);
    Ref alpha=buf(width*24),beta=buf(width*72),dt=buf(24),a=buf(24);
    Ref conv=buf(8*50688),gdp=buf(8*196608),cRef=buf(8*50688),gRef=buf(8*196608);
    Ref y=buf(width*1536),ref=buf(width*1536);
    Ref random[]={x,coeff,alpha,beta,dt,a,conv,gdp};
    for(unsigned r=0;r<sizeof random/sizeof random[0];r++)
        for(size_t j=0;j<random[r].b.length/4;j++) ((float *)random[r].b.contents)[j]=checkValue();
    memcpy(copy.b.contents,x.b.contents,x.b.length);
    memcpy(cRef.b.contents,conv.b.contents,conv.b.length);
    memcpy(gRef.b.contents,gdp.b.contents,gdp.b.length);
    // Compare a dirty cold start against a live, explicitly zeroed slot at
    // absolute position 8, in both directions (block vs single).
    if(blockPos==8){
        memset(conv.b.contents,0,50688*4);
        memset(gdp.b.contents,0,196608*4);
    }
    if(singlePos==8){
        memset(cRef.b.contents,0,50688*4);
        memset(gRef.b.contents,0,196608*4);
    }
    p[1]=blockPos;p[2*BATCH]=width;p[2*BATCH+1]=tree?2:1;
    verify.n=0;
    push(&verify,@"conv_block",16896,256,(Ref[]){x,coeff,conv,params},4);
    push(&verify,@"gdp_block",1536*32,128,(Ref[]){x,alpha,beta,dt,a,gdp,y,params},8);
    Ref ctl=buf(40),cache=buf(12*256);
    if(tree){
        // Two siblings, then a child of the second. Force acceptance of
        // 0 -> 2 -> 3, skipping the poisoned sibling across ring wrap.
        p[2]=71;p[4]=73;p[6]=79;
        p[34]=0;p[36]=0;p[38]=2;
        unsigned *c=ctl.b.contents;
        c[1]=2;c[32]=73;c[33]=13;c[34]=79;c[35]=83;
        for(unsigned i=0;i<12*256;i++) ((unsigned *)cache.b.contents)[i]=i/256;
        push(&verify,@"tree_accept",1,1,(Ref[]){params,ctl},2);
        push(&verify,@"tree_cache",256,256,(Ref[]){cache,params,ctl,dfConfig(256,1)},4);
        push(&verify,@"tree_state",12672,96,(Ref[]){conv,params,ctl,dfConfig(12672,0)},4);
        push(&verify,@"tree_state",49152,96,(Ref[]){gdp,params,ctl,dfConfig(49152,0)},4);
    }
    execute(&verify,verify.n,blockPos+width);
    if(tree){
        unsigned *c=ctl.b.contents;
        require(c[0]==3 && c[12]==73 && c[13]==79 && c[14]==83,"wrong branch");
        for(unsigned i=0;i<512;i++)
            require(((unsigned *)cache.b.contents)[7*256+i]==8+i/256,"branch cache compaction");
    }
    for(unsigned j=0;j<(tree?3:width);j++){
        p[1]=singlePos+j;p[2*BATCH]=1;p[2*BATCH+1]=0;
        single.n=0;
        unsigned t=tree && j?j+1:j;
        Ref row={copy.b,t*16896*4,0};
        push(&single,@"conv",16896,256,(Ref[]){row,coeff,cRef,params},4);
        push(&single,@"gdp",1536*32,128,(Ref[]){row,{alpha.b,t*24*4,0},{beta.b,t*72*4,0},dt,a,gRef,{ref.b,j*1536*4,0},params},8);
        execute(&single,single.n,singlePos+1+j);
        require(!memcmp((float *)y.b.contents+t*1536,(float *)ref.b.contents+j*1536,1536*4),"GDP outputs");
        if(tree && j!=2) continue;
        unsigned slot=(singlePos+1+j)%8;
        require(!memcmp((float *)conv.b.contents+slot*50688,(float *)cRef.b.contents+slot*50688,50688*4),"conv rollback");
        require(!memcmp((float *)gdp.b.contents+slot*196608,(float *)gRef.b.contents+slot*196608,196608*4),"GDP rollback");
    }
}
static void checkState(int tree){
    checkStateAt(tree,6,6);
    if(!tree){
        checkStateAt(0,0,8);
        checkStateAt(0,8,0);
        puts("Cold conv/GDP: dirty slot vs explicit zero exact in both directions");
    }
    puts(tree?"Tree: sibling rejection, KV compaction, convolution and GDP exact":
              "Speculative state: all eight accepted prefix lengths exact across ring wrap");
}
