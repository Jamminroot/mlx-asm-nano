// Standalone split-MLP experiment. Reuse Nano's actual Metal kernels and
// checkpoint loader, without opening the target GGUF or starting a worker.
#import <CoreML/CoreML.h>
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main

enum { H=3072, N=12288, T=16, RUNS=151 };
static Ref gateW,upW,downW,input,baseline,part;
static Graph fullGraph,partGraph;
static void mlp(Graph *g,unsigned cut,Ref out){
    unsigned n=N-cut;
    Ref gate=buf(T*n/2),up=buf(T*n/2),gw=gateW,uw=upW,dw=downW;
    gw.off=uw.off=cut*H*2;
    if(cut){
        dw=buf(n*H/2);
        for(unsigned i=0;i<H;i++)
            memcpy((uint16_t *)dw.b.contents+i*n,(uint16_t *)downW.b.contents+i*N+cut,2*n);
    }
    dfMat(g,gw,input,gate,H,n);
    dfMat(g,uw,input,up,H,n);
    // Elementwise gate on a flattened tile, so the kernel's row stride is unused.
    push(g,@"df_gate",T*n,256,(Ref[]){gate,up},2);
    dfMat(g,dw,gate,out,n,H);
}
static int cmpTime(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static void bench(Graph *g,MLModel *model,MLMultiArray *x,id<MLFeatureProvider> features){
    double times[RUNS],gpuTimes[RUNS],delta=0,norm=0;
    uint16_t *src=input.b.contents,*ref=baseline.b.contents,*other=part.b.contents;
    __fp16 *dst=x.dataPointer;
    float sum[H*T];
    NSString *key=model.modelDescription.outputDescriptionsByName.allKeys.firstObject;
    for(int r=-20;r<RUNS;r++) @autoreleasepool {
        double start=NSProcessInfo.processInfo.systemUptime;
        id<MTLCommandBuffer> cmd=encodeGraph(g,g->n,T,T,0);
        [cmd commit];
        MLMultiArray *y=nil;
        if(model){
            for(unsigned j=0;j<H;j++) for(unsigned t=0;t<T;t++)
                dst[j*T+t]=dfFloat(src[t*H+j]);
            NSError *err=nil;
            id<MLFeatureProvider> pred=[model predictionFromFeatures:features error:&err];
            require(pred!=nil,err.localizedDescription.UTF8String);
            y=[pred featureValueForName:key].multiArrayValue;
            require(y.count==H*T && y.dataType==MLMultiArrayDataTypeFloat16 &&
                    y.shape[1].intValue==H && y.shape[3].intValue==T,"Core ML output layout");
        }
        [cmd waitUntilCompleted];
        require(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.description.UTF8String);
        if(model){
            __fp16 *vals=y.dataPointer;
            unsigned sj=y.strides[1].intValue,st=y.strides[3].intValue;
            for(unsigned t=0;t<T;t++) for(unsigned j=0;j<H;j++)
                sum[t*H+j]=dfFloat(other[t*H+j])+vals[j*sj+t*st];
            // Make every result observable even in optimized builds.
            __asm__ volatile("" : : "r"(sum) : "memory");
        }
        if(r>=0){
            times[r]=1e3*(NSProcessInfo.processInfo.systemUptime-start);
            gpuTimes[r]=1e3*(cmd.GPUEndTime-cmd.GPUStartTime);
        }
    }
    if(model) for(int j=0;j<H*T;j++){
        float v=dfFloat(ref[j]),d=sum[j]-v;
        delta+=d*d;norm+=v*v;
    }
    qsort(times,RUNS,sizeof(double),cmpTime);
    qsort(gpuTimes,RUNS,sizeof(double),cmpTime);
    printf("wall p50/p95 %.4f/%.4f ms, Metal p50 %.4f ms, rel L2 %.6f\n",
           times[75],times[143],gpuTimes[75],model?sqrt(delta/norm):0.);
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc>=3,"usage: nano-ane checkpoint mlp0-8-WIDTH.mlpackage ...");
        gpu=MTLCreateSystemDefaultDevice();queue=[gpu newCommandQueue];compile(1);
        dfFile=[NSData dataWithContentsOfFile:@(argv[1]) options:NSDataReadingMappedAlways error:NULL];
        require(dfFile.length==1843449008,"TensorFold checkpoint");
        uint64_t len;memcpy(&len,dfFile.bytes,8);
        require(len==8872,"header size");dfBase=8+len;
        dfTable=[NSJSONSerialization JSONObjectWithData:[dfFile subdataWithRange:NSMakeRange(8,len)] options:0 error:NULL];
        gateW=dfWeight(@"layers.0.mlp.gate_proj.weight",@[@(N),@(H)]);
        upW=dfWeight(@"layers.0.mlp.up_proj.weight",@[@(N),@(H)]);
        downW=dfWeight(@"layers.0.mlp.down_proj.weight",@[@(H),@(N)]);
        input=buf(H*T/2);baseline=buf(H*T/2);part=buf(H*T/2);
        for(int j=0;j<H*T;j++){
            float v=checkValue();uint32_t bits;memcpy(&bits,&v,4);
            ((uint16_t *)input.b.contents)[j]=bits>>16;
        }
        mlp(&fullGraph,0,baseline);
        printf("Metal only: ");bench(&fullGraph,nil,nil,nil);
        MLModelConfiguration *config=[MLModelConfiguration new];
        config.computeUnits=getenv("ANE_CPU")?MLComputeUnitsCPUOnly:MLComputeUnitsCPUAndNeuralEngine;
        NSError *err=nil;
        MLMultiArray *x=[[MLMultiArray alloc] initWithShape:@[@1,@(H),@1,@(T)]
                          dataType:MLMultiArrayDataTypeFloat16 error:&err];
        id<MLFeatureProvider> features=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&err];
        require(features!=nil,err.localizedDescription.UTF8String);
        for(int i=2;i<argc;i++) @autoreleasepool {
            NSString *name=[@(argv[i]) lastPathComponent];
            unsigned cut=0;
            require(sscanf(name.UTF8String,"mlp0-8-%u.mlpackage",&cut)==1 && cut && cut<N && !(cut%1024),"bad split");
            NSURL *url=[MLModel compileModelAtURL:[NSURL fileURLWithPath:@(argv[i])] error:&err];
            require(url!=nil,err.localizedDescription.UTF8String);
            MLModel *model=[MLModel modelWithContentsOfURL:url configuration:config error:&err];
            require(model!=nil,err.localizedDescription.UTF8String);
            partGraph.n=0;mlp(&partGraph,cut,part);
            printf("%s %u: ",getenv("ANE_CPU")?"CPU":"CPU+NE",cut);
            bench(&partGraph,model,x,features);
            [[NSFileManager defaultManager] removeItemAtURL:url error:NULL];
        }
        printf("Metal only: ");bench(&fullGraph,nil,nil,nil);
    }
    return 0;
}
