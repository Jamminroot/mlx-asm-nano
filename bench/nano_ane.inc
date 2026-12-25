// Benchmark only. Five channel-parallel SwiGLUs. Metal handles the suffix;
// Core ML receives the prefix after the preceding dynamic convolution.
#import <CoreML/CoreML.h>
static int aneReady;
static Graph beforeMLP[6],metalMLP[5];
static MLModel *aneModel[5];
static id<MLFeatureProvider> aneFeatures;
static MLMultiArray *aneInput;
static Ref aneResult[5];
static id<MTLSharedEvent> inputReady;
static uint64_t version;
static int aneContext;
static Graph packContext,storeContext,outputHead;
static Ref contextResult;
static MLPredictionOptions *aneOptions;
static NSString *contextKey;
static id<MTLCommandBuffer> contextBody;
static double coreMs,copyMs,headMs,slackMs,bodyMs,tailMs;
static unsigned contextRounds;
static double cycleWall,draftTime,cpuEncode;
static unsigned measured;
static double kvDelta,kvNorm,kvMax;
static unsigned kvRows;
static void initContext(const char *dir,const char *bits){
    require(!treeQueue && !treeOverlap,"context benchmark requires serial tree");
    MLModelConfiguration *cfg=[MLModelConfiguration new];
    cfg.computeUnits=getenv("NANO_ANE_CPU")?MLComputeUnitsCPUOnly:MLComputeUnitsCPUAndNeuralEngine;
    NSError *err=nil;
    NSString *path=[NSString stringWithFormat:@"%s/context-%s.mlpackage",dir,bits];
    NSURL *url=[MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:&err];
    require(url!=nil,err.localizedDescription.UTF8String);
    MLModel *m=[MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
    require(m!=nil,err.localizedDescription.UTF8String);
    aneModel[0]=[m retain];
    contextKey=[m.modelDescription.outputDescriptionsByName.allKeys.firstObject copy];
    Ref input=buf(15360*16);
    contextResult=buf(10240*16);
    aneInput=[[MLMultiArray alloc] initWithDataPointer:input.b.contents shape:@[@1,@15360,@1,@4]
              dataType:MLMultiArrayDataTypeFloat16 strides:@[@491520,@32,@4,@1] deallocator:nil error:&err];
    require(aneInput!=nil,err.localizedDescription.UTF8String);
    aneFeatures=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":aneInput} error:&err];
    require(aneFeatures!=nil,err.localizedDescription.UTF8String);
    MLMultiArray *output=[[MLMultiArray alloc] initWithDataPointer:contextResult.b.contents shape:@[@1,@10240,@1,@4]
              dataType:MLMultiArrayDataTypeFloat16 strides:@[@327680,@32,@4,@1] deallocator:nil error:&err];
    require(output!=nil,err.localizedDescription.UTF8String);
    aneOptions=[MLPredictionOptions new];
    aneOptions.outputBackings=@{contextKey:output};
    id<MLFeatureProvider> pred=[m predictionFromFeatures:aneFeatures options:aneOptions error:&err];
    require(pred!=nil,err.localizedDescription.UTF8String);
    [[NSFileManager defaultManager] removeItemAtURL:url error:NULL];
    require(verify.steps[verify.n-3].pipeline==pipelines[@"df_tap"],"unexpected verifier tail");
    outputHead.n=2;
    memcpy(outputHead.steps,verify.steps+verify.n-2,2*sizeof(Step));
    push(&packContext,@"ane_pack_context",4*15360,256,(Ref[]){taps,input},2);
    for(unsigned i=0;i<5;i++){
        Step kv=contextGraph.steps[4+3*i];
        require(kv.pipeline==pipelines[@"df_kv"],"unexpected context layout");
        push(&storeContext,@"ane_gather_context",4*1024,256,
             (Ref[]){contextResult,treeCtl,kv.args[0],kv.args[1],kv.args[5]},5);
        storeContext.steps[storeContext.n++]=kv;
    }
    inputReady=[gpu newSharedEvent];
    aneReady=aneContext=1;
}
// Submit the complete target and head before waiting for the five taps.
// The ANE projects all four physical nodes. Only gather accepted nodes
// after tree_accept, then apply RoPE at their compacted logical positions.
static id<MTLCommandBuffer> contextCycle(unsigned bound){
    id<MTLCommandBuffer> body=[queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc=[body computeCommandEncoder];
    encodeProposals(enc,bound);
    encodeSteps(enc,&verify,verify.n-2,bound,VERIFY,0);
    encodeSteps(enc,&packContext,packContext.n,bound,1,0);
    [enc endEncoding];
    [body encodeSignalEvent:inputReady value:++version];
    enc=[body computeCommandEncoder];
    // Match the screened verify tail, including the per-row normalization.
    encodeSteps(enc,&outputHead,1,bound,VERIFY,0);
    encodeSteps(enc,&screen4,screen4.n,bound,VERIFY,0);
    encodeSteps(enc,&drawTree,drawTree.n,bound,1,0);
    encodeSteps(enc,&commitTree,commitTree.n,bound,1,0);
    [enc endEncoding];
    contextBody=body;
    [body commit];
    id<MTLCommandBuffer> tail=[queue commandBufferWithUnretainedReferences];
    enc=[tail computeCommandEncoder];
    encodeSteps(enc,&storeContext,storeContext.n,bound,VERIFY,0);
    encodeSteps(enc,&advanceTree,advanceTree.n,bound,1,0);
    [enc endEncoding];
    require([inputReady waitUntilSignaledValue:version timeoutMS:2000],"context input timeout");
    double start=NSProcessInfo.processInfo.systemUptime;
    NSError *err=nil;
    id<MLFeatureProvider> pred=[aneModel[0] predictionFromFeatures:aneFeatures options:aneOptions error:&err];
    require(pred!=nil,err.localizedDescription.UTF8String);
    double end=NSProcessInfo.processInfo.systemUptime;
    MLMultiArray *out=[pred featureValueForName:contextKey].multiArrayValue;
    require(out.dataType==MLMultiArrayDataTypeFloat16 && out.count==40960 && out.strides[3].intValue==1,"context output");
    uint16_t *src=out.dataPointer,*dst=contextResult.b.contents;
    unsigned stride=out.strides[1].unsignedIntValue;
    if(src!=dst) for(unsigned j=0;j<10240;j++) memcpy(dst+j*32,src+j*stride,8);
    else require(stride==32,"context backing stride");
    double done=NSProcessInfo.processInfo.systemUptime;
    coreMs+=1e3*(end-start);copyMs+=1e3*(done-end);
    headMs-=1e3*start;slackMs-=1e3*done;
    return tail;
}
static void compareContext(unsigned pos){
    // Replay the already compacted taps with the original BF16 context graph.
    // Restore the hybrid KV afterwards, so errors propagate as in a normal run.
    uint16_t saved[5][4*2048],*cache[5];
    unsigned *ctl=treeCtl.b.contents,*p=params.b.contents;
    unsigned count=ctl[24],old=p[1];
    require(count && count<=4 && pos+4<=CTX,"invalid accepted path");
    for(unsigned i=0;i<5;i++){
        cache[i]=(uint16_t *)contextGraph.steps[4+3*i].args[3].b.contents+pos*2048;
        memcpy(saved[i],cache[i],sizeof saved[i]);
    }
    p[1]=pos;
    id<MTLCommandBuffer> cmd=encodeGraph(&contextGraph,contextGraph.n,pos+4,4,0);
    [cmd commit];[cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String);
    p[1]=old;
    for(unsigned i=0;i<5;i++){
        for(unsigned j=0;j<count;j++){
            double e=0,n=0;
            for(unsigned k=0;k<2048;k++){
                double a=dfFloat(cache[i][j*2048+k]),b=dfFloat(saved[i][j*2048+k]);
                e+=(a-b)*(a-b);n+=a*a;
            }
            require(isfinite(e) && n>0,"invalid draft KV");
            kvDelta+=e;kvNorm+=n;kvMax=fmax(kvMax,sqrt(e/n));kvRows++;
        }
        memcpy(cache[i],saved[i],sizeof saved[i]);
    }
}
static void checkContext(id<MTLCommandBuffer> tail,unsigned pos){
    [contextBody waitUntilCompleted];
    require(contextBody.status==MTLCommandBufferStatusCompleted,contextBody.error.description.UTF8String);
    double end=contextBody.GPUEndTime;
    headMs+=1e3*end;slackMs+=1e3*end;
    bodyMs+=1e3*(end-contextBody.GPUStartTime);
    tailMs+=1e3*(tail.GPUEndTime-end);
    contextRounds++;
    if(getenv("NANO_ANE_CHECK")) compareContext(pos);
}
static void initSplitDraft(const char *dir){
    if(getenv("NANO_ANE_CONTEXT")){initContext(dir,getenv("NANO_ANE_CONTEXT"));return;}
    enum { h=3072 };
    const unsigned cut=getenv("NANO_ANE_WIDTH")?atoi(getenv("NANO_ANE_WIDTH")):4096;
    require(cut>=1024 && cut<12288 && !(cut%1024),"invalid ANE split");
    const unsigned n=12288-cut;
    require(!treeQueue,"ANE bench requires one cycle");
    NSError *err=nil;
    MLModelConfiguration *cfg=[MLModelConfiguration new];
    cfg.computeUnits=MLComputeUnitsCPUAndNeuralEngine;
    Ref in=buf(h*16/2);
    aneInput=[[MLMultiArray alloc] initWithDataPointer:in.b.contents shape:@[@1,@3072,@1,@16]
              dataType:MLMultiArrayDataTypeFloat16 strides:@[@49152,@16,@16,@1] deallocator:nil error:&err];
    require(aneInput!=nil,err.localizedDescription.UTF8String);
    aneFeatures=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":aneInput} error:&err];
    require(aneFeatures!=nil,err.localizedDescription.UTF8String);
    inputReady=[gpu newSharedEvent];
    unsigned layer=0;
    for(unsigned j=0;j<draftGraph.n;j++){
        Step *s=draftGraph.steps+j;
        Graph *pre=&beforeMLP[layer];
        if(j+3>=draftGraph.n || s[2].pipeline!=pipelines[@"df_gate"]){
            pre->steps[pre->n++]=*s;
            continue;
        }
        require(layer<5,"unexpected MLP");
        NSString *path=[NSString stringWithFormat:@"%s/mlp%u-8-%u.mlpackage",dir,layer,cut];
        NSURL *url=[MLModel compileModelAtURL:[NSURL fileURLWithPath:path] error:&err];
        require(url!=nil,err.localizedDescription.UTF8String);
        MLModel *m=[MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
        require(m!=nil,err.localizedDescription.UTF8String);
        aneModel[layer]=[m retain];
        // Warm up before timing or submitting any dependent GPU work.
        require([m predictionFromFeatures:aneFeatures error:&err]!=nil,err.localizedDescription.UTF8String);
        [[NSFileManager defaultManager] removeItemAtURL:url error:NULL];
        Ref x=s->args[2],gate=s->args[3],up=s[1].args[3],out=s[3].args[3];
        Ref gw=s->args[1],uw=s[1].args[1],dw=buf(n*h/2);
        gw.off=uw.off=cut*h*2;
        for(unsigned i=0;i<h;i++)
            memcpy((uint16_t *)dw.b.contents+i*n,(uint16_t *)s[3].args[1].b.contents+i*12288+cut,n*2);
        push(pre,@"ane_input",h*16,256,(Ref[]){x,in},2);
        Graph *g=&metalMLP[layer];
        dfMat(g,gw,x,gate,h,n);
        dfMat(g,uw,x,up,h,n);
        push(g,@"df_gate",16*n,256,(Ref[]){gate,up},2);
        dfMat(g,dw,gate,out,n,h);
        aneResult[layer]=buf(h*16/2);
        push(&beforeMLP[layer+1],@"ane_sum",16*h,256,(Ref[]){out,aneResult[layer]},2);
        layer++;j+=3;
    }
    require(layer==5,"missing MLP");
    aneReady=1;
}
static id<MTLCommandBuffer> splitCommands[5];
static void runSplitDraft(id<MTLComputeCommandEncoder> tail,unsigned bound){
    for(unsigned i=0;i<5;i++){
        id<MTLCommandBuffer> cmd=[queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        encodeSteps(enc,&beforeMLP[i],beforeMLP[i].n,bound,16,0);
        [enc endEncoding];
        [cmd encodeSignalEvent:inputReady value:version+i+1];
        enc=[cmd computeCommandEncoder];
        encodeSteps(enc,&metalMLP[i],metalMLP[i].n,bound,16,0);
        [enc endEncoding];
        splitCommands[i]=cmd;
    }
    encodeSteps(tail,&beforeMLP[5],beforeMLP[5].n,bound,16,0);
}
static void submitSplitDraft(void){
    for(unsigned i=0;i<5;i++){
        [splitCommands[i] commit];
        require([inputReady waitUntilSignaledValue:++version timeoutMS:2000],"ANE input timeout");
        NSError *err=nil;
        MLModel *m=aneModel[i];
        id<MLFeatureProvider> pred=[m predictionFromFeatures:aneFeatures error:&err];
        require(pred!=nil,err.localizedDescription.UTF8String);
        MLMultiArray *v=[pred featureValueForName:m.modelDescription.outputDescriptionsByName.allKeys.firstObject].multiArrayValue;
        require(v.dataType==MLMultiArrayDataTypeFloat16 && v.count==49152 && v.strides[3].intValue==1,"ANE output");
        unsigned stride=v.strides[1].unsignedIntValue;
        uint16_t *src=v.dataPointer,*dst=aneResult[i].b.contents;
        for(unsigned j=0;j<3072;j++) memcpy(dst+j*16,src+j*stride,32);
    }
}
static void checkSplitDraft(void){
    // The verifier on the same serial queue already completed.
    for(unsigned i=0;i<5;i++){
        [splitCommands[i] waitUntilCompleted];
        require(splitCommands[i].status==MTLCommandBufferStatusCompleted,splitCommands[i].error.description.UTF8String);
    }
}
