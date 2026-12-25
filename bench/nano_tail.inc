// Compile with -DNANO_TAIL_CHECK. Test both sides of the sparse attention
// boundary, including a non-aligned recurrent ring and a full wrap.
static void tailStep(Graph *g,unsigned start,unsigned n,int head){
    unsigned *p=params.b.contents;
    for(unsigned j=0;j<n;j++){
        p[2*j]=1000+((start+j)*7127+1759)%261144;
        p[2*j+1]=start+j;
    }
    p[2*BATCH]=n;p[2*BATCH+1]=0;
    execute(g,g->n-(head?0:2),start+n);
    execute(&contextGraph,contextGraph.n,start+n);
}
static void tailCheck(void){
    require(treeEnabled && screen.n && nstates==64,"tail test setup");
    unsigned starts[]={0,13,2045,2051};
    for(unsigned t=0;t<4;t++) @autoreleasepool {
        unsigned start=starts[t];
        for(unsigned j=0;j<nstates;j++) memset(states[j].contents,0,states[j].length/8);
        for(unsigned at=0;at<start;){
            unsigned n=MIN(BATCH,start-at);
            if(n<32) n=1;
            tailStep(n==1?&single:&block,at,n,0);
            at+=n;
        }
        for(unsigned n=1;n<=8;n++) @autoreleasepool {
            screenActive=t%2;
            memcpy(margin.b.contents,(float[]){1.f,nano_logf(.005f)},8);
            NSMutableData *initial=[NSMutableData data],*saved=[NSMutableData data];
            for(unsigned j=0;j<nstates;j++){
                size_t len=states[j].length/8;
                [initial appendBytes:states[j].contents+(start%8)*len length:len];
            }
            double elapsed[2]={};
            for(unsigned mode=0;mode<2;mode++){
                NSMutableData *tapRows=[NSMutableData data];
                NSMutableData *result=[NSMutableData data];
                for(unsigned j=0;j<16;j++){
                    Buffer b=commitTree.steps[j].args[0].b;
                    memset(b.contents+start*(b.length/CTX),mode+1,n*(b.length/CTX));
                }
                for(unsigned j=0;j<5;j++){
                    Buffer b=contextGraph.steps[4+3*j].args[3].b;
                    memset(b.contents+start*4096,mode+1,n*4096);
                }
                for(unsigned j=0;j<n;){
                    unsigned width=mode?n:1;
                    double begin=NSProcessInfo.processInfo.systemUptime;
                    tailStep(mode?&copyBlock:&single,start+j,width,j+width==n);
                    elapsed[mode]+=NSProcessInfo.processInfo.systemUptime-begin;
                    [tapRows appendBytes:taps.b.contents length:width*30720];
                    j+=width;
                }
                [result appendData:tapRows];
                for(unsigned j=0;j<16;j++){
                    Buffer b=commitTree.steps[j].args[0].b;
                    [result appendBytes:b.contents+start*(b.length/CTX) length:n*(b.length/CTX)];
                }
                for(unsigned j=0;j<5;j++){
                    Buffer b=contextGraph.steps[4+3*j].args[3].b;
                    [result appendBytes:b.contents+start*4096 length:n*4096];
                }
                size_t offset=0;
                for(unsigned j=0;j<nstates;j++){
                    size_t len=states[j].length/8;
                    [result appendBytes:states[j].contents+((start+n)%8)*len length:len];
                    memcpy(states[j].contents+(start%8)*len,initial.bytes+offset,len);
                    offset+=len;
                }
                [result appendBytes:hidden.b.contents length:3072*4];
                [result appendBytes:logits.b.contents length:262144*4];
                if(!mode) saved=result;
                else if(![saved isEqualToData:result]){
                    size_t k=0;
                    while(k<result.length && ((uint8_t *)saved.bytes)[k]==((uint8_t *)result.bytes)[k]) k++;
                    fprintf(stderr,"tail mismatch start=%u width=%u offset=%zu/%zu\n",start,n,k,result.length);
                    exit(1);
                }
            }
            printf("tail %u %u exact %.2f -> %.2f ms\n",start,n,elapsed[0]*1000,elapsed[1]*1000);
        }
    }
}
