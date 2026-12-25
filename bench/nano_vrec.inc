static id vrConv[2],vrGDP[3];
static void vrInit(void){
    vrConv[0]=pipelineFor(@"conv_block");vrConv[1]=pipelineFor(@"vr_conv");
    vrGDP[0]=pipelineFor(@"gdp_block");vrGDP[1]=pipelineFor(@"vr_one");vrGDP[2]=pipelineFor(@"vr_two");
}
void vrSelect(void){
    // Linear four-token suffix copies share the scheduled verifier, but
    // have no tree parents. Only change the tree encoder's private slice.
    static Step *tree;
    if(!tree){
        size_t n=treeRanges[2].stop-treeRanges[2].start;
        tree=malloc(n*sizeof(*tree));
        require(tree!=NULL,"tree slice");
        memcpy(tree,treeRanges[2].start,n*sizeof(*tree));
        treeRanges[2].start=tree;
        treeRanges[2].stop=tree+n;
    }
    FILE *f=fopen("vr.mode","r");
    require(f!=NULL,"vr.mode");
    unsigned m=fgetc(f)-'0';
    fclose(f);
    require(m<4,"bad mode");
    unsigned c=0,d=0;
    for(Step *s=treeRanges[2].start;s<treeRanges[2].stop;s++){
        if(s->pipeline==vrConv[0] || s->pipeline==vrConv[1]){
            s->pipeline=vrConv[m!=0];c++;
        }else if(s->pipeline==vrGDP[0] || s->pipeline==vrGDP[1] || s->pipeline==vrGDP[2]){
            s->pipeline=vrGDP[m?m-1:0];
            s->threads=49152/(m==3?2:1);d++;
        }
    }
    require(c==32 && d==32,"missing recurrent verifier");
    fprintf(stderr,"vrec %u %u %u\n",m,c,d);
}
static void vrCheck(void){
    vrInit();
    params=buf(2*BATCH+2);
    Ref x=buf(4*16896),w=buf(4*16896),alpha=buf(96),beta=buf(288),dt=buf(24),a=buf(24);
    Ref hist=buf(8*50688),state0=buf(8*196608);
    Ref inputs[]={x,w,alpha,beta,dt,a,hist,state0};
    Ref out[3][4];
    for(unsigned m=0;m<3;m++){
        out[m][0]=buf(4*16896);out[m][1]=buf(8*50688);
        out[m][2]=buf(8*196608);out[m][3]=buf(4*1536);
    }
    unsigned *p=params.b.contents;
    for(unsigned pos=0;pos<=8;pos++){
        for(unsigned j=0;j<8;j++)
            for(size_t k=0;k<inputs[j].b.length/4;k++) ((float *)inputs[j].b.contents)[k]=checkValue();
        for(unsigned topology=0;topology<6;topology++){
            p[1]=pos;p[36]=topology/3;p[38]=topology%3;
            p[2*BATCH]=4;p[2*BATCH+1]=2;
            verify.n=0;
            for(unsigned m=0;m<3;m++){
                Ref *b=out[m];
                memcpy(b[0].b.contents,x.b.contents,x.b.length);
                memcpy(b[1].b.contents,hist.b.contents,hist.b.length);
                memcpy(b[2].b.contents,state0.b.contents,state0.b.length);
                push(&verify,m?@"vr_conv":@"conv_block",16896,256,(Ref[]){b[0],w,b[1],params},4);
                push(&verify,m==2?@"vr_two":m?@"vr_one":@"gdp_block",49152/(m==2?2:1),128,
                     (Ref[]){b[0],alpha,beta,dt,a,b[2],b[3],params},8);
            }
            execute(&verify,verify.n,pos+4);
            for(unsigned m=1;m<3;m++) for(unsigned j=0;j<4;j++){
                if(memcmp(out[0][j].b.contents,out[m][j].b.contents,out[0][j].b.length)){
                    fprintf(stderr,"mismatch %u %u mode %u buffer %u\n",pos,topology,m,j);
                    exit(1);
                }
            }
        }
    }
    puts("54 GPU cases, full conv and GDP outputs and rings exact");
}
