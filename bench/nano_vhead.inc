// NANO_VHEAD=1: replace head_screen4 + h6_four (654 MB per verify) by 4-bit
// codes of the whole head on the matrix units (403 MB) and two more bits for
// the rows they cannot reject. Only screen4 changes; single-token decode and
// the MTP draft keep their INT8/INT6 rows. 610 MB of extra buffers.
// Call after the graphs are planned and before packing.
enum { VHEAD_ROWS=262144, VHEAD_TEST=256 };
typedef struct { Ref codes,rest,bounds,fine,columns,scaled,digits,scale; } Vhead;
static Vhead vheadBuffers(unsigned rows){
    return (Vhead){buf((size_t)rows*384),buf((size_t)rows*192),buf(rows*2),buf(rows),buf(3072),buf(4*3072),buf(8*768),buf(4)};
}
static void vheadSteps(Graph *pack,Graph *g,const Vhead *v,Ref weights,Ref input,Ref out,unsigned rows){
    push(pack,@"vhead_pack",rows*32,128,(Ref[]){weights,v->columns,v->codes,v->rest,v->bounds,v->fine},6);
    push(g,@"vhead_quant",128,128,(Ref[]){input,v->columns,v->scaled,v->digits,v->scale},5);
    push(g,@"vhead_four",rows,32,(Ref[]){v->codes,v->bounds,v->digits,v->scale,out},5);
}
// The bound is |d||y|. It is tightest when large inputs meet small weights:
// c^2 = |typical input| / |typical weight| per column. The final norm's gain
// stands for the input. Any positive finite c is correct, only slower.
static void vheadColumns(float *c,const uint16_t *w,const float *gain){
    static double sum[3072];
    memset(sum,0,sizeof sum);
    for(unsigned r=0;r<1024;r++) for(unsigned k=0;k<3072;k++){
        unsigned bits=(unsigned)w[(size_t)r*256*3072+k]<<16;float a;memcpy(&a,&bits,4);
        sum[k]+=(double)a*a;
    }
    double mean=0;
    for(unsigned k=0;k<3072;k++){
        double v=sqrt(fmin(1e3,fmax(1e-3,fabs(gain[k])))/fmax(1e-6,sqrt(sum[k]/1024)));
        c[k]=v;mean+=v;
    }
    // The common factor cancels in the dot and in the residual bound.
    mean/=3072;
    for(unsigned k=0;k<3072;k++){ c[k]/=mean;require(isfinite(c[k]) && c[k]>0,"vhead columns"); }
}
// The rejection bound must hold on this driver and GPU: compare with FP64 dot
// products, for ordinary rows, outliers, zero rows and the largest sums.
static int vheadCompatible(void){
    static Graph pack,check;
    pack.n=check.n=0;
    Ref w=buf(VHEAD_TEST*1536),x=buf(4*3072);
    Vhead h=vheadBuffers(VHEAD_TEST);
    uint16_t *v=w.b.contents;
    float *c=h.columns.b.contents,*in=x.b.contents,*z=logits.b.contents;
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
    for(unsigned k=0;k<3072;k++) c[k]=1+.75f*checkValue();
    for(unsigned t=0;t<4;t++) for(unsigned r=0;r<VHEAD_TEST;r++) z[t*VHEAD_ROWS+r]=NAN;
    vheadSteps(&pack,&check,&h,w,x,logits,VHEAD_TEST);
    execute(&pack,pack.n,0);execute(&check,check.n,0);
    int ok=1;
#ifndef NANO_VHEAD_FAKE
    const float *b=h.bounds.b.contents;
    for(unsigned t=0;t<4;t++){
        double n=0;
        for(unsigned k=0;k<3072;k++){
            double u=in[t*3072+k]/(double)c[k];
            n+=u*u;
        }
        n=sqrt(n);
        for(unsigned r=0;r<VHEAD_TEST;r++){
            double s=0,m=0;
            for(unsigned k=0;k<3072;k++){
                unsigned bits=(unsigned)v[r*3072+k]<<16;float a;memcpy(&a,&bits,4);
                double u=(double)a*c[k];
                s+=(double)a*in[t*3072+k];m+=u*u;
            }
            // Outlier rows may be loose, all others must stay useful.
            ok&=fabs(z[t*VHEAD_ROWS+r]-s)<=n*b[2*r+1] && b[2*r+1]<=(r%8==1?1.05:.25)*sqrt(m)+1e-12;
        }
    }
#endif
    for(unsigned t=0;t<4;t++) memset(z+t*VHEAD_ROWS,0,VHEAD_TEST*4);
    Ref used[]={w,x,h.codes,h.rest,h.bounds,h.fine,h.columns,h.scaled,h.digits,h.scale};
    for(unsigned i=0;i<10;i++) [used[i].b release];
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
        fprintf(stderr,"vhead: 4-bit screen differs on this driver, using INT8/INT6\n");
        return;
    }
    require(s[2].args[1].b==s[4].args[4].b && s[2].args[1].b==s[0].args[1].b,"NANO_VHEAD bounds");
    static Graph fresh;
    Vhead h=vheadBuffers(VHEAD_ROWS);
    Ref weights=s[4].args[1],input=s[0].args[2],out=s[0].args[3];
    int old=layer;layer=-1;
    Ref gain=weight("output_norm",0,3072,1,1);
    layer=old;
    vheadColumns(h.columns.b.contents,(const uint16_t *)((const char *)weights.b.contents+weights.off),
                 (const float *)((const char *)gain.b.contents+gain.off));
    [gain.b release];
    vheadSteps(&headPack,&fresh,&h,weights,input,out,VHEAD_ROWS);
    push(&fresh,@"vhead_exact",VHEAD_ROWS,128,(Ref[]){weights,input,out,h.bounds,s[2].args[4],h.rest,h.scaled,h.fine},8);
    s[0]=fresh.steps[0];s[1]=fresh.steps[1];s[4]=fresh.steps[2];
    s[2].args[1]=h.bounds;
    s[2].args[2]=h.scaled; // only the norm of the input is used here
    fprintf(stderr,"vhead: 4+2 bit screen, %.1f -> %.1f MB per verify before survivors\n",(65536*3080.+196608*2328)/1e6,VHEAD_ROWS*1544./1e6);
}
