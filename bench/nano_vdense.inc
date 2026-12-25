static Step *vdList[4];
static void vdInit(void){
    Step *src=treeRanges[2].start;
    size_t n=treeRanges[2].stop-src;
    id old=pipelineFor(@"packed_verify"),act=pipelineFor(@"activate");
    id fixed=pipelineFor(@"vd_fixed"),fused=pipelineFor(@"vd_act"),dynamic=pipelineFor(@"vd_dynamic");
    for(unsigned m=0;m<4;m++){
        Step *steps=vdList[m]=malloc(n*sizeof(Step));
        require(steps!=NULL,"vd list");
        memcpy(steps,src,n*sizeof(Step));
        unsigned count=0,up=0;
        for(unsigned i=0;i<n;i++){
            Step *s=steps+i;
            if(!s->threads || s->pipeline!=old) continue;
            const unsigned *cfg=(const unsigned *)((const char *)s->args[0].b.contents+s->args[0].off);
            if(cfg[0]!=3072) continue;
            if(m==1) s->pipeline=dynamic;
            if(m>=2) s->pipeline=fixed;
            count++;
            if(m!=3) continue;
            for(unsigned j=i+1;j<n;j++){
                Step *a=steps+j;
                if(!a->threads || a->pipeline!=act) continue;
                if(a->args[0].b==s->args[3].b && a->args[0].off==s->args[3].off){
                    require(a->threads==cfg[1] && cfg[1]==cfg[2],"activation dimensions");
                    // Preserve the wave boundary if a parallel dispatch follows.
                    if(!a->parallel && j+1<n) steps[j+1].parallel=0;
                    a->threads=0;
                    s->pipeline=fused;
                    up++;
                }
                break;
            }
        }
        fprintf(stderr,"vd %u fixed candidates %u activated %u\n",m,count,up);
        require(count && (m!=3 || up),"missing dense verifier");
    }
}
void vrSelect(void){
    FILE *f=fopen("vr.mode","r");
    require(f!=NULL,"vr.mode");
    unsigned m=fgetc(f)-'0';
    fclose(f);
    require(m<4,"bad mode");
    size_t n=treeRanges[2].stop-treeRanges[2].start;
    treeRanges[2].start=vdList[m];
    treeRanges[2].stop=vdList[m]+n;
    fprintf(stderr,"vrec %u\n",m);
}
