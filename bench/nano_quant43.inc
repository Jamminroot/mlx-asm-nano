// NANO_QUANT=8 or 4: decode with smaller dense weights. This changes answers.
// 8: every large projection of the 40 layers. 4: attention, recurrent gates
// and shared experts take 4 bits, the latent and dense-layer projections 8.
// Prompts, the output head, routers and experts are unchanged. The codes and
// scales go into the planes that the lossless packing would have filled.
static int quantBits(void){
    const char *s=getenv("NANO_QUANT");
    int bits=s?atoi(s):0;
    require(!bits || bits==8 || bits==4,"NANO_QUANT must be 8 or 4");
    return bits;
}
static int quantWide(unsigned k,unsigned n){ return k==768 || n==768 || k==12288 || n==12288; }
// After build(), before any schedule copies the steps.
static void quantDense(void){
    int bits=quantBits();
    if(!bits) return;
    require(getenv("NANO_PACK") && getenv("NANO_ESC12") && getenv("NANO_GATE12") && draftPath,"NANO_QUANT needs the packed decoder");
    id old[2][2]={{pipelineFor(@"packed_mv"),pipelineFor(@"esc12_mv")},{pipelineFor(@"packed_verify"),pipelineFor(@"esc12_verify")}};
    id packs[]={pipelineFor(@"pack_bf"),pipelineFor(@"esc12_pack")},columns=pipelineFor(@"esc12_columns");
    Graph *graphs[]={&single,&verify};
    unsigned done[2]={0},packed=0,kept=0;
    double bytes=0;
    for(unsigned v=0;v<2;v++) for(unsigned i=0;i<graphs[v]->n;i++){
        Step *s=graphs[v]->steps+i;
        if(s->pipeline!=old[v][0] && s->pipeline!=old[v][1]) continue;
        const unsigned *c=s->args[0].b.contents;
        int b=quantWide(c[0],c[1])?8:bits;
        require(c[0]%256==0 && c[1]%8==0,"quantized matrix shape");
        s->pipeline=pipelineFor([NSString stringWithFormat:@"quant%d_%@",b,v?@"verify":@"mv"]);
        s->threads=c[1]*16;s->group=128;s->n=6;
        done[v]++;
        if(!v) for(unsigned j=0;j<packGraph.n;j++){
            Step *p=packGraph.steps+j;
            int esc=p->pipeline==packs[1];
            if((!esc && p->pipeline!=packs[0]) || p->args[esc?2:1].b!=s->args[4].b) continue;
            p->pipeline=pipelineFor(b==8?@"quant8_pack":@"quant4_pack");
            p->args[0]=s->args[1];p->args[1]=s->args[4];p->args[2]=s->args[5];
            p->n=3;p->threads=c[0]*c[1];packed++;
            bytes+=(double)c[0]*c[1]*(b+.5)/8;
        }
    }
    // What is left packs the recurrent gates: planes in one buffer.
    for(unsigned j=0;j<packGraph.n;j++){
        Step p=packGraph.steps[j];
        if(p.pipeline==columns) continue;
        if(p.pipeline==packs[0] && p.args[2].b==p.args[1].b){
            p.pipeline=pipelineFor(bits==8?@"quant8_pack":@"quant4_pack");
            p.args[2].off=1536*3072;p.n=3;p.threads=1536*3072;packed++;
            bytes+=1536.*3072*(bits+.5)/8;
        }
        packGraph.steps[kept++]=p;
    }
    packGraph.n=kept;
    require(done[0]==done[1] && packed==done[0]+32 && packed==kept,"quantized projections");
    fprintf(stderr,"quant%d: %u matrices, %.2f GiB for decoding\n",bits,packed,bytes/(1u<<30));
}
// After the schedules, which look for the lossless gate kernels.
static void quantGates(void){
    int bits=quantBits(),n=0;
    if(!bits) return;
    id old[]={pipelineFor(@"packed_gates"),pipelineFor(@"packed_gates4")};
    for(unsigned v=0;v<2;v++) for(unsigned i=0;i<scheduled[v].n;i++){
        Step *s=scheduled[v].steps+i;
        if(!s->threads || s->pipeline!=old[v]) continue;
        s->pipeline=pipelineFor([NSString stringWithFormat:@"quant%d_gates%@",bits,v?@"4":@""]);
        n++;
    }
    require(n==64,"quantized gates");
}
