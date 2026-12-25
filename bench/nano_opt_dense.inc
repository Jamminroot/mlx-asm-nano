// NANO_OPT_DENSE replaces the packed dense decode kernels of the single-token
// and four-row graphs (needs NANO_PACK; excludes NANO_PACK2 and NANO_ROW12):
//   1  two rows per SIMD group, 64 threads per group (ROW12 used 128)
//   2  four rows per SIMD group, 32 threads per group
//   3  as 2, with the four rows interleaved per tile at packing time
// All keep four output rows per threadgroup like packed_mv. No extra buffers.
// Fused gates, head, draft and prompt projections are unchanged.
enum { OPT_DENSE_MODES=3 };
static NSString *const optDenseNames[2][OPT_DENSE_MODES+1][2]={
    {{@"packed_mv",@"packed_verify"},{@"od_tile2_mv",@"od_tile2_verify"},
     {@"od_tile4_mv",@"od_tile4_verify"},{@"od_tileq_mv",@"od_tileq_verify"}},
    {{@"esc12_mv",@"esc12_verify"},{@"od_esc2_mv",@"od_esc2_verify"},
     {@"od_esc4_mv",@"od_esc4_verify"},{@"od_escq_mv",@"od_escq_verify"}}};
static void optDenseSet(Step *s,unsigned kind,unsigned mode,unsigned verifier){
    const unsigned *cfg=s->args[0].b.contents;
    unsigned rows=!mode?kind+1:mode==1?2:4;
    require(cfg[0]%128==0 && cfg[1]%8==0 && s->n==7,"dense shape");
    s->pipeline=pipelineFor(optDenseNames[kind][mode][verifier]);
    s->threads=cfg[1]/rows*32;
    s->group=mode?128/rows:128;
}
// Kind of a packed dense step (0 tile, 1 escape) in any mode, else -1.
static int optDenseKind(const Step *s,unsigned verifier){
    if(!s->threads) return -1;
    for(unsigned kind=0;kind<(getenv("NANO_ESC12")?2u:1u);kind++) for(unsigned m=0;m<=OPT_DENSE_MODES;m++)
        if(s->pipeline==pipelineFor(optDenseNames[kind][m][verifier])) return kind;
    return -1;
}
static unsigned optDenseGraph(Graph *g,unsigned verifier,unsigned mode){
    unsigned found=0;
    for(unsigned i=0;i<g->n;i++){
        int kind=optDenseKind(g->steps+i,verifier);
        if(kind<0) continue;
        optDenseSet(g->steps+i,kind,mode,verifier);found++;
    }
    return found;
}
// Before packGraph runs: write mode 3's layout. Gate planes keep pack_bf.
static void optDensePacking(void){
    unsigned packed=0,used=0;
    for(unsigned i=0;i<single.n;i++){
        Step *s=single.steps+i;
        int kind=optDenseKind(s,0);
        if(kind<0) continue;
        used++;
        for(unsigned j=0;j<packGraph.n;j++){
            Step *p=packGraph.steps+j;
            if(p->pipeline!=pipelineFor(kind?@"esc12_pack":@"pack_bf") || p->args[kind?2:1].b!=s->args[4].b) continue;
            Ref args[]={s->args[0],s->args[1],s->args[4],s->args[5],s->args[6]};
            p->pipeline=pipelineFor(kind?@"od_pack_escq":@"od_pack_tileq");
            p->n=5;nano_copy(p->args,args,sizeof args);
            packed++;
        }
    }
    require(packed==used,"dense packing steps");
}
// The kernels rely on the driver's float order: compare bits with the BF16
// kernels on a synthetic matrix with ordinary, outlier and special weights.
static int optDenseCompatible(unsigned mode){
    enum { K=1536, M=64, Y=M+8 };
    int ok=1;
    Ref cfg=buf(3),w=buf(K*M/2),x=buf(4*K),lo=buf(K*M/4),hi=buf(K*M/8),base=buf(K/4);
    memcpy(cfg.b.contents,(unsigned[]){K,M,Y},12);
    uint32_t seed=77003;
    uint16_t *weights=w.b.contents;
    for(unsigned i=0;i<K*M;i++){
        seed=seed*1664525+1013904223;
        unsigned r=seed>>8,e=118-__builtin_ctz(r|1u<<20);
        if((i/128)%5==1 && r%97==0) e=80;       // tile fallback
        if(r%1021==0) e=0;                      // zeros and subnormals
        weights[i]=(r&0x807f)|(e<<7);
    }
    for(unsigned i=0;i<4*K;i++) ((float *)x.b.contents)[i]=checkValue();
    static Graph check;
    for(unsigned kind=0;kind<2 && ok;kind++) for(unsigned v=0;v<2 && ok;v++){
        Ref a=buf(4*Y),b=buf(4*Y);
        memset(a.b.contents,0xa5,16*Y);memset(b.b.contents,0xa5,16*Y);
        if(kind) memset(base.b.contents,106,K);
        check.n=0;
        push(&check,kind?(mode==3?@"od_pack_escq":@"od_pack_esc"):(mode==3?@"od_pack_tileq":@"od_pack_tile"),
             K*M/4,128,(Ref[]){cfg,w,lo,hi,base},5);
        push(&check,v?@"bf_verify":@"bf_mv",M*32,128,(Ref[]){cfg,w,x,a},4);
        push(&check,optDenseNames[kind][mode][v],M*32,128,(Ref[]){cfg,w,x,b,lo,hi,base},7);
        optDenseSet(check.steps+2,kind,mode,v);
        id<MTLCommandBuffer> cmd=encodeGraph(&check,check.n,4,1,0);
        [cmd commit];[cmd waitUntilCompleted];
        ok=cmd.status==MTLCommandBufferStatusCompleted && !memcmp(a.b.contents,b.b.contents,16*Y);
        [a.b release];[b.b release];
    }
    Ref refs[]={cfg,w,x,lo,hi,base};
    for(unsigned i=0;i<sizeof refs/sizeof refs[0];i++) [refs[i].b release];
    return ok;
}
// After build() and before planDecode() and packing.
static void initOptDense(void){
    unsigned mode=atoi(getenv("NANO_OPT_DENSE"));
    require(mode<=OPT_DENSE_MODES,"NANO_OPT_DENSE: 0 to 3");
    require(getenv("NANO_PACK") && !getenv("NANO_PACK2") && !getenv("NANO_ROW12"),"NANO_OPT_DENSE needs plain NANO_PACK");
#ifdef NANO_OPT_DENSE_COMPARE
    require(mode<3,"compare mode 3 in a separate process");
    for(unsigned m=1;m<3;m++) require(optDenseCompatible(m),"dense kernels incompatible with this driver");
#else
    if(mode && !optDenseCompatible(mode)){
        fprintf(stderr,"Dense kernels incompatible with this driver, using the original\n");
        mode=0;
    }
#endif
    if(!mode) return;
    if(mode==3) optDensePacking();
    unsigned a=optDenseGraph(&single,0,mode),b=draftPath?optDenseGraph(&verify,1,mode):a;
    require(a && a==b,"packed dense steps");
}
#ifdef NANO_OPT_DENSE_COMPARE
// Per request, no command buffer may be pending. Modes 0 to 2 share planes.
static void selectOptDense(unsigned mode){
    require(mode<3 && getenv("NANO_OPT_DENSE"),"dense experiment: 0 to 2");
    Graph *g[]={&single,&verify,scheduled,scheduled+1};
    for(unsigned i=0;i<4;i++) if((!(i&1) || draftPath) && (i<2 || schedule))
        require(optDenseGraph(g[i],i&1,mode),"packed dense steps");
}
#endif
