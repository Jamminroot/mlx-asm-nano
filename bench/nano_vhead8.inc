// NANO_VHEAD=1: replace head_screen4 + h6_four (660 MB per verify) by INT8 rows
// of the whole head on the matrix units (807 MB, all in one step). Only screen4
// changes. 807 MB of extra buffers. Call after the graphs are planned.
enum { VHEAD_ROWS=262144, VHEAD_TEST=256 };
typedef struct { Ref codes,bounds,digits,scale; } Vhead;
static Vhead vheadBuffers(unsigned rows){
    return (Vhead){buf((size_t)rows*768),buf(rows*2),buf(8*768),buf(4)};
}
static void vheadSteps(Graph *pack,Graph *g,const Vhead *v,Ref weights,Ref input,Ref out,unsigned rows){
    push(pack,@"vhead8_pack",rows*32,128,(Ref[]){weights,v->codes,v->bounds},3);
    push(g,@"vhead8_quant",128,128,(Ref[]){input,v->digits,v->scale},3);
    push(g,@"vhead8_four",rows,32,(Ref[]){v->codes,v->bounds,v->digits,v->scale,out},5);
}
// The rejection bound must hold on this driver and GPU: compare with FP64 dot
// products, for ordinary rows, outliers, zero rows and the largest sums.
static int vheadCompatible(void){
    static Graph pack,check;
    pack.n=check.n=0;
    Ref w=buf(VHEAD_TEST*1536),x=buf(4*3072);
    Vhead h=vheadBuffers(VHEAD_TEST);
    uint16_t *v=w.b.contents;
    float *in=x.b.contents,*z=logits.b.contents;
    for(unsigned r=0;r<VHEAD_TEST;r++) for(unsigned k=0;k<3072;k++){
        float a=.02f*(checkValue()+checkValue()+checkValue());
        if(r%8==1 && k%509==3) a*=40;
        if(r%8==2) a=0;
        if(r%8==3) a=k&1?-.07f:.07f;
        if(r%8==4) a=-.07f;
        unsigned bits;memcpy(&bits,&a,4);v[r*3072+k]=bits>>16;
    }
    for(unsigned k=0;k<3072;k++){
        in[k]=checkValue();in[3072+k]=k&1?-3.f:3.f;in[6144+k]=k==77?500.f:checkValue();in[9216+k]=-1e-3f;
    }
    for(unsigned t=0;t<4;t++) for(unsigned r=0;r<VHEAD_TEST;r++) z[t*VHEAD_ROWS+r]=NAN;
    vheadSteps(&pack,&check,&h,w,x,logits,VHEAD_TEST);
    execute(&pack,pack.n,0);execute(&check,check.n,0);
    int ok=1;
#ifndef NANO_VHEAD_FAKE
    const float *b=h.bounds.b.contents;
    for(unsigned t=0;t<4;t++){
        double n=0;
        for(unsigned k=0;k<3072;k++) n+=pow(in[t*3072+k],2);
        n=sqrt(n);
        for(unsigned r=0;r<VHEAD_TEST;r++){
            double s=0,m=0;
            for(unsigned k=0;k<3072;k++){
                unsigned bits=(unsigned)v[r*3072+k]<<16;float a;memcpy(&a,&bits,4);
                s+=(double)a*in[t*3072+k];m+=(double)a*a;
            }
            // Outlier rows may be loose, all others must stay useful.
            ok&=fabs(z[t*VHEAD_ROWS+r]-s)<=n*b[2*r+1] && b[2*r+1]<=(r%8==1?.4:.05)*sqrt(m)+1e-12;
        }
    }
#endif
    for(unsigned t=0;t<4;t++) memset(z+t*VHEAD_ROWS,0,VHEAD_TEST*4);
    Ref used[]={w,x,h.codes,h.bounds,h.digits,h.scale};
    for(unsigned i=0;i<6;i++) [used[i].b release];
    return ok;
}
static void initVhead(void){
    const char *mode=getenv("NANO_VHEAD");
    if(!mode || !strcmp(mode,"0")) return;
    require(!strcmp(mode,"1"),"invalid NANO_VHEAD");
    NSString *const names[]={@"head_screen4",@"h6_four",@"h6_cut",@"h6_merge",@"head_exact"};
    require(screen4.n>=5,"NANO_VHEAD needs NANO_SCREEN, NANO_HEAD6 and NANO_EXACT_CUT");
    Step *s=screen4.steps;
    for(unsigned i=0;i<5;i++) require(s[i].pipeline==pipelineFor(names[i]),"NANO_VHEAD screening graph");
    if(!vheadCompatible()){
        fprintf(stderr,"vhead: matrix screen differs on this driver, using INT8/INT6\n");
        return;
    }
    require(s[2].args[1].b==s[4].args[4].b && s[2].args[1].b==s[0].args[1].b,"NANO_VHEAD bounds");
    static Graph fresh;
    Vhead h=vheadBuffers(VHEAD_ROWS);
    Ref weights=s[4].args[1],input=s[0].args[2],out=s[0].args[3];
    vheadSteps(&headPack,&fresh,&h,weights,input,out,VHEAD_ROWS);
    s[0]=fresh.steps[0];s[1]=fresh.steps[1];
    s[2].args[1]=s[4].args[4]=h.bounds;
    fprintf(stderr,"vhead: INT8 matrix screen, %.1f -> %.1f MB per verify before survivors\n",(65536*3080.+196608*2328)/1e6,VHEAD_ROWS*3080./1e6);
}
