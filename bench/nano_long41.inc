// NANO_LONG=1: select the sparse attention index of full prompt blocks with
// long_prep, long_dot and long_top. See nano_long41.metal. The 8-row prompt
// graph, the verifier and decoding keep index_score and index_top.
// NANO_LONG_AB=1: NAS1 requests alternate ABBA BAAB after one warm request,
// A = off. One line per request: "long mode M", then the counters of the last.
enum { LONG_LAYERS=8 };
typedef struct { unsigned at;Step old[3],now[3]; } LongLayer;
static LongLayer longLayers[LONG_LAYERS];
static unsigned longCount,longMode,longAB;
static Ref longStats;
// |key| <= |norm weight|max * sqrt(128) + |bias|: index_key normalizes 128
// values to a mean square below one. The margin covers rounding to half.
static float longKeyBound(const Step *key){
    const float *w=(const float *)((const char *)key->args[1].b.contents+key->args[1].off);
    const float *b=(const float *)((const char *)key->args[2].b.contents+key->args[2].off);
    double top=0,sum=0;
    for(unsigned i=0;i<128;i++){ top=fmax(top,fabs((double)w[i]));sum+=(double)b[i]*b[i]; }
    return (float)((top*sqrt(128)+sqrt(sum))*1.002);
}
static void longBind(unsigned on){
    for(unsigned i=0;i<longCount;i++) memcpy(block.steps+longLayers[i].at,on?longLayers[i].now:longLayers[i].old,3*sizeof(Step));
}
// Collect the three steps of every sparse attention layer in a block graph.
static void longCollect(Graph *g){
    static Graph made;
    Ref split=scratch(512),rows=scratch(8);
    id<MTLComputePipelineState> score=pipelineFor(@"index_score");
    longStats=buf(4);memset(longStats.b.contents,0,16);
    longCount=0;
    for(unsigned i=4;i+1<g->n;i++){
        Step *s=g->steps+i-1;
        if(s[1].pipeline!=score) continue;
        require(longCount<LONG_LAYERS && s[0].pipeline==pipelineFor(@"index_weights") && s[0].n==3 && s[0].threads==128 && s[0].group==128 &&
                s[1].n==5 && s[2].pipeline==pipelineFor(@"index_top") && s[2].n==3 && s[2].threads==256 && s[2].group==256 &&
                s[-3].pipeline==pipelineFor(@"index_key") && s[-3].args[3].b==s[1].args[1].b &&
                s[1].args[2].b==s[0].args[2].b && s[2].args[0].b==s[1].args[3].b && !s[1].args[1].off,"NANO_LONG block graph");
        LongLayer *l=longLayers+longCount++;
        l->at=i-1;memcpy(l->old,s,sizeof l->old);
        Ref c=buf(1);
        *(float *)c.b.contents=longKeyBound(s-3);
        require(*(float *)c.b.contents<60000,"NANO_LONG key bound");
        Ref iq=s[1].args[0],keys=s[1].args[1],iw=s[1].args[2],scores=s[1].args[3];
        made.n=0;
        push(&made,@"long_prep",128,128,(Ref[]){s[0].args[0],s[0].args[1],iw,iq,split,rows,c},7);
        push(&made,@"long_dot",CTX/64*128,128,(Ref[]){split,keys,rows,scores,params},5);
        push(&made,@"long_top",256,256,(Ref[]){scores,s[2].args[1],params,iq,keys,iw,rows,longStats},8);
        for(unsigned j=0;j<3;j++){
            made.steps[j].grid=j==1?DRAFT_TILES:ROWS; // DRAFT_TILES: one group per 16 rows
            made.steps[j].skipShort=s[j].skipShort;made.steps[j].category=s[j].category;
        }
        memcpy(l->now,made.steps,sizeof l->now);
    }
}
// First difference of the selected positions of the rows at positions >= 2048.
static unsigned longDiffer(const char *what,const unsigned *want,const unsigned *got,unsigned width){
    const unsigned *p=params.b.contents;
    unsigned bad=0;
    for(unsigned t=0;t<width;t++) if(p[2*t+1]>=2048) for(unsigned j=0;j<2048;j++) if(want[t*2048+j]!=got[t*2048+j]){
        if(!bad++) fprintf(stderr,"long: %s: first difference: row %u (position %u), place %u: %u, not %u\n",what,t,p[2*t+1],j,got[t*2048+j],want[t*2048+j]);
        break;
    }
    if(bad) fprintf(stderr,"long: %s: %u of %u rows differ\n",what,bad,width);
    return bad;
}
// Runs steps of one arm on the current params. False on a GPU error.
static int longRun(const Step *steps,unsigned n,unsigned end,unsigned width){
    static Graph g;
    memcpy(g.steps,steps,n*sizeof(Step));g.n=n;
    id<MTLCommandBuffer> cmd=encodeGraph(&g,n,end,width,0);
    [cmd commit];[cmd waitUntilCompleted];
    if(cmd.status==MTLCommandBufferStatusCompleted) return 1;
    fprintf(stderr,"long: startup: %s\n",cmd.error.description.UTF8String?:"GPU error");
    return 0;
}
static void longParams(unsigned end,unsigned width){
    unsigned *p=params.b.contents;
    for(unsigned t=0;t<BATCH;t++){ p[2*t]=0;p[2*t+1]=t<width?end-width+t:0; }
    p[2*BATCH]=width;p[2*BATCH+1]=0;
}
// Same positions as the old steps, and the expected use of the fallback: none
// allowed beyond a quarter of the rows (0), any (1), all (2).
static int longCase(const char *what,const LongLayer *l,unsigned end,unsigned width,unsigned back,unsigned *want){
    unsigned *idx=(unsigned *)((char *)l->old[2].args[1].b.contents+l->old[2].args[1].off),*n=longStats.b.contents;
    const size_t bytes=width*2048*4;
    longParams(end,width);
    memset(idx,0x55,bytes);
    if(!longRun(l->old,3,end,width)) return 0;
    memcpy(want,idx,bytes);
    memset(idx,0xaa,bytes);memset(n,0,16);
    if(!longRun(l->now,3,end,width)) return 0;
#ifdef NANO_VHEAD_FAKE
    (void)what;(void)back;(void)longDiffer;
    return 1; // the fake device runs nothing
#else
    unsigned rows=0;
    for(unsigned t=0;t<width;t++) rows+=end-width+t>=2048;
    int ok=!longDiffer(what,want,idx,width) && n[0]==rows && (back==2?n[2]==rows:back==1 || n[2]*4<=rows);
    if(!ok) fprintf(stderr,"long: startup: %s: %u of %u rows, %u open, %u fallbacks\n",what,n[0],rows,n[1],n[2]);
    return ok;
#endif
}
// Largest error of the approximate scores as a part of its bound. The bound
// assumes FP32 accumulation of exact half products; the M5 stays below 0.002.
// A driver that computes the matmul with less precision shows here long before
// it could change a selection.
static double longError(const LongLayer *l,unsigned end,unsigned width){
    const char *base=(char *)l->old[1].args[3].b.contents+l->old[1].args[3].off;
    const float *rows=l->now[0].args[5].b.contents;
    double worst=0;
    float *approx=malloc((size_t)width*end*4),*limit=malloc(width*4);
    require(approx && limit,"NANO_LONG check");
    longParams(end,width);
    if(!longRun(l->now,2,end,width)) worst=INFINITY;
    for(unsigned t=0;t<width;t++){ limit[t]=rows[t*8+4];memcpy(approx+(size_t)t*end,base+(size_t)t*CTX*4,end*4); }
    if(!longRun(l->old,2,end,width)) worst=INFINITY;
    for(unsigned t=0;t<width;t++) for(unsigned j=0;j<=end-width+t;j++){
        unsigned v;float s;
        memcpy(&v,base+((size_t)t*CTX+j)*4,4);
        v^=(v>>31)?0x80000000u:0xffffffffu;memcpy(&s,&v,4);
        double r=fabs((double)approx[(size_t)t*end+j]-s)/limit[t];
        if(!(r<=worst)) worst=r==r?r:INFINITY;
    }
    free(approx);free(limit);
    return worst;
}
// Every layer on synthetic activations, before any request has written keys.
static int longCompatible(void){
    enum { END=6144, SHORT=2300, FAR=20 };
    const LongLayer *l=longLayers;
    unsigned saved[2*BATCH+2],*want=malloc(BATCH*2048*4);
    require(want!=NULL,"NANO_LONG check");
    memcpy(saved,params.b.contents,sizeof saved);
    #define LONG_AT(r) ((void *)((char *)(r).b.contents+(r).off))
    __fp16 *k=LONG_AT(l->old[1].args[1]);
    float *x=LONG_AT(l->old[0].args[0]),*q=LONG_AT(l->old[1].args[0]),*c=LONG_AT(l->now[0].args[6]),bound=*c;
    for(size_t i=0;i<(size_t)CTX*128;i++) k[i]=checkValue();
    memcpy(k+4000*128,k,1000*128*2); // equal keys: ties go to the lower position
    memset(k+1500*128,0,100*128*2);
    for(unsigned i=0;i<BATCH*3072;i++) x[i]=checkValue();
    for(unsigned i=0;i<BATCH*512;i++) q[i]=checkValue();
    *c=11.32f; // of these keys; the bound of the layer's own may be lower
    int ok=longCase("random",l,END,BATCH,0,want) &&
           longCase("dense and sparse rows",l,SHORT,BATCH,1,want) &&
           longCase("last positions",l,CTX,FAR,0,want);
    if(ok){
        double worst=longError(l,END,64);
#ifndef NANO_VHEAD_FAKE
        ok=worst<.125;
        fprintf(stderr,"long: matmul error %.4f of the bound%s\n",worst,ok?"":", too large");
#else
        (void)worst;
#endif
    }
    if(ok){
        *c=INFINITY;
        ok=longCase("forced fallback",l,END,33,2,want);
        *c=11.32f;
    }
    if(ok){
        // An infinite key component must reach the exact path in every row.
        __fp16 old=k[77*128+5];
        k[77*128+5]=INFINITY;
        ok=longCase("infinite key",l,END,16,2,want);
        k[77*128+5]=old;
    }
    if(ok){
        for(unsigned j=16;j<4096;j++) memcpy(k+j*128,k+(j%16)*128,256);
        ok=longCase("repeated keys",l,4096,33,1,want);
    }
    *c=bound;
    // The bindings of the other layers.
    for(unsigned i=1;ok && i<longCount;i++){
        __fp16 *other=LONG_AT(longLayers[i].old[1].args[1]);
        float *cc=LONG_AT(longLayers[i].now[0].args[6]),own=*cc;
        for(unsigned j=0;j<SHORT*128;j++) other[j]=checkValue();
        *cc=11.32f;
        ok=longCase("layer",longLayers+i,SHORT,FAR,1,want);
        *cc=own;
        memset(other,0,SHORT*128*2);
    }
    #undef LONG_AT
    free(want);
    memset(longStats.b.contents,0,16);
    memset(k,0,(size_t)CTX*128*2);memset(x,0,BATCH*3072*4);memset(q,0,BATCH*512*4);
    memcpy(params.b.contents,saved,sizeof saved);
    return ok;
}
// Builds the pipelines without the abort of pipelineFor.
static int longPipelines(void){
    NSString *names[]={@"long_prep",@"long_dot",@"long_top"};
    for(unsigned i=0;i<3;i++) if(!pipelines[names[i]]){
        NSError *err=nil;
        MTLComputePipelineDescriptor *d=[MTLComputePipelineDescriptor new];
        id<MTLFunction> f=[lib newFunctionWithName:names[i]];
        d.computeFunction=f;
        id<MTLComputePipelineState> p=f?[gpu newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&err]:nil;
        if(!p || p.threadExecutionWidth!=32 || p.maxTotalThreadsPerThreadgroup<(i==2?256u:128u)){
            fprintf(stderr,"long: %s: %s\n",names[i].UTF8String,err.description.UTF8String?:"missing or too few threads");
            return 0;
        }
        pipelines[names[i]]=p;
    }
    return 1;
}
// After the block graph exists.
static void initLong(void){
    const char *mode=getenv("NANO_LONG");
    if(!mode || !strcmp(mode,"0")) return;
    require(!strcmp(mode,"1"),"invalid NANO_LONG (0|1)");
    if(profile || profileDecode){ fputs("long: off while profiling\n",stderr);return; }
    if(!longPipelines()){ fputs("long: no pipelines on this driver, off\n",stderr);return; }
    longCollect(&block);
    require(longCount,"NANO_LONG found no sparse attention");
    if(!longCompatible()){ fputs("long: differs on this driver, off\n",stderr);longCount=0;return; }
    longMode=1;longAB=getenv("NANO_LONG_AB")!=NULL;
    longBind(1);
    fprintf(stderr,"long: %u layers%s\n",longCount,longAB?", ABBA BAAB":"");
}
// Before every request, with no prompt in flight.
static void longSelect(void){
    static unsigned trial;
    if(!longMode) return;
    unsigned *n=longStats.b.contents;
    if(n[0]) fprintf(stderr,"long rows %u open %.1f fallbacks %u\n",n[0],(double)n[1]/n[0],n[2]);
    memset(n,0,16);
    if(!longAB) return;
    unsigned i=trial++,on=!i || (0x96u>>((i-1)&7)&1);
    longBind(on);
    fprintf(stderr,"long mode %u\n",on);
}
