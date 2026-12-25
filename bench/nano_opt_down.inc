// NANO_OPT_DOWN selects fused sparse down kernels for the single-token and
// four-row graphs: 1 inline masks, 2 one dispatch with 1024 threads per group,
// 3 with 512, 4 with 256. NANO_OPT_DOWN_LAYOUT=1 is independent and stores
// spans in pairs (set in compile()). Prompt and copy graphs keep their steps.
#if defined(NANO_OPT_DOWN_COMPARE) && defined(NANO_OPT_UP_COMPARE)
#error Both read `experiment`. Build NANO_OPT_UP_COMPARE with a fixed NANO_OPT_DOWN.
#endif
enum { OPT_DOWN_MODES=4, OPT_DOWN_LAYERS=28 };
static unsigned optDownThreads(unsigned mode){ return mode==1?128:4096>>mode; }
// steps: sp_masks, sp_dual_span, sp_join of one projection. Returns the count.
static unsigned optDownSteps(const Step *s,unsigned mode,Step *out){
    if(!mode){ nano_copy(out,s,3*sizeof(Step));return 3; }
    const Ref *a=s[1].args; // weights, scales, inputs, masks, routes, order, partial sums
    unsigned group=optDownThreads(mode);
    out[0]=s[1];
    out[0].pipeline=pipelineFor(mode==1?@"sp_opt_span":@"sp_opt_tile");
    out[0].group=group;out[0].n=6;
    out[0].threads=mode==1?s[1].threads:s[1].threads/1024*group;
    Ref args[8]={a[0],a[1],a[2],a[4],a[5],mode==1?a[6]:s[2].args[1]};
    nano_copy(out[0].args,args,sizeof args);
    if(mode>1) return 1;
    out[1]=s[2];
    return 2;
}
// The kernels rely on the driver's float order like the original: compare bits
// with the untouched dense projection before use. Inputs: empty, dense, 16%
// and block-sparse rows; extreme scales in two weight bytes.
static int optDownCompatible(unsigned mode){
    enum { count=40, blocks=4*128*768 };
    Ref w=buf(blocks*17/4),q=buf(blocks*4),ex=buf(blocks/4),x=buf(count*4096),p=buf(80),ord=buf(count);
    Ref m=buf(count*128),tmp=buf(count*768*32),a=buf(count*768),b=buf(count*768);
    uint8_t *raw=w.b.contents;
    uint32_t seed=90211;
    for(size_t i=0;i<blocks*17;i++){
        seed=seed*1664525+1013904223;
        raw[i]=i%17?(seed>>24):116+(seed>>29);
    }
    for(unsigned j=0;j<count;j++){
        ((unsigned *)ord.b.contents)[j]=count-1-j;
        ((unsigned *)p.b.contents)[j/10*20+j%10]=(j+j/10)%4;
    }
    for(size_t i=0;i<count*4096;i++){
        float v=checkValue();
        unsigned row=i/4096;
        ((float *)x.b.contents)[i]=!row?0:row==1?v:row%5==2?(i/32%3?0:v):v>.68f?v*v:0;
    }
    static Graph check;
    check.n=0;
    push(&check,@"sp_tile_pack",blocks/4,256,(Ref[]){w,q,ex},3);
    push(&check,@"grouped_down",count*768*8,128,(Ref[]){w,x,a,p,ord},5);
    push(&check,@"sp_masks",count*4096,256,(Ref[]){x,m},2);
    push(&check,@"sp_dual_span",count*768*4,128,(Ref[]){q,ex,x,m,p,ord,tmp},7);
    push(&check,@"sp_join",count*768*32,128,(Ref[]){tmp,b},2);
    Step fused[3];
    check.n=2+optDownSteps(check.steps+2,mode,fused);
    nano_copy(check.steps+2,fused,(check.n-2)*sizeof(Step));
    int ok=fused[0].pipeline.maxTotalThreadsPerThreadgroup>=fused[0].group;
    if(ok){
        id<MTLCommandBuffer> cmd=encodeGraph(&check,check.n,4,4,0);
        [cmd commit];[cmd waitUntilCompleted];
        ok=cmd.status==MTLCommandBufferStatusCompleted && !memcmp(a.b.contents,b.b.contents,count*768*4);
    }
    Ref refs[]={w,q,ex,x,p,ord,m,tmp,a,b};
    for(unsigned i=0;i<sizeof refs/sizeof refs[0];i++) [refs[i].b release];
    return ok;
}
// Rewrite one graph in place and move its layer spans.
static void optDownGraph(Graph *g,LayerSpan *h,unsigned mode){
    static unsigned moved[2049];
    id<MTLComputePipelineState> masks=pipelineFor(@"sp_masks"),span=pipelineFor(@"sp_dual_span"),join=pipelineFor(@"sp_join");
    unsigned n=0,found=0;
    for(unsigned i=0;i<g->n;){
        Step *s=g->steps+i,out[3];
        unsigned from=1,to=1;
        if(i+3<=g->n && s[0].pipeline==masks && s[1].pipeline==span && s[2].pipeline==join){
            from=3;to=optDownSteps(s,mode,out);found++;
        }else out[0]=*s;
        for(unsigned j=0;j<from;j++) moved[i+j]=n;
        nano_copy(g->steps+n,out,to*sizeof(Step));
        n+=to;i+=from;
    }
    moved[g->n]=n;
    require(found==OPT_DOWN_LAYERS,"NANO_OPT_DOWN needs NANO_SPARSE and NANO_DOWN2");
    for(unsigned l=0;l<40;l++){
        h[l].qkv=moved[h[l].qkv];
        if(h[l].moe) h[l].route=moved[h[l].route];
        h[l].shared=moved[h[l].shared];h[l].finish=moved[h[l].finish];
    }
    g->n=n;
}
// Rebuild both decode graphs and their schedules. Cheap enough per request;
// never call with a prepared command buffer pending.
static void selectOptDown(unsigned mode){
    static Graph saved[2];
    static LayerSpan savedSpans[2][40];
    require(mode<=OPT_DOWN_MODES,"NANO_OPT_DOWN: 0 to 4");
#ifdef NANO_OPT_DOWN_COMPARE
    // Restoring the graphs per request would silently undo applyOptUp.
    require(!getenv("NANO_OPT_UP") || !atoi(getenv("NANO_OPT_UP")),"compare NANO_OPT_DOWN without NANO_OPT_UP");
#endif
    if(!saved[0].n){
        nano_copy(&saved[0],&single,sizeof single);nano_copy(&saved[1],&verify,sizeof verify);
        nano_copy(savedSpans,spans,sizeof spans);
    }
    nano_copy(&single,&saved[0],sizeof single);nano_copy(&verify,&saved[1],sizeof verify);
    nano_copy(spans,savedSpans,sizeof spans);
    if(mode){
        optDownGraph(&single,spans[0],mode);
        if(draftPath) optDownGraph(&verify,spans[1],mode);
    }
    if(schedule){
        planDecode(&single,0);
        if(draftPath) planDecode(&verify,1);
    }
}
