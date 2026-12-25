// Draft attention of the MTP body: the released mqa against mqa_part+mqa_join
// for one row, release kernels, no model. argv: nano.metal nano_fast43.metal
// kv is as large as the real one; the KV pages are swept between repeats so
// neither side reads its keys from a warm cache only.
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static void need(int ok,const char *s){ if(!ok){ fprintf(stderr,"dmqa43: %s\n",s);exit(1); } }
static int up(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }
static NSString *cut(NSString *s,NSString *from){
    NSRange a=[s rangeOfString:from];need(a.length,from.UTF8String);
    NSRange b=[s rangeOfString:@"\n}" options:0 range:NSMakeRange(a.location,s.length-a.location)];
    return [s substringWithRange:NSMakeRange(a.location,b.location+3-a.location)];
}
enum { KEYS=16384,REP=8 };
int main(int argc,char **argv){ @autoreleasepool {
    need(argc==3,"nano.metal nano_fast43.metal");
    NSString *s=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil];
    s=[s stringByReplacingOccurrencesOfString:@"\r" withString:@""];
    NSMutableString *src=[NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "#define F device float *\n#define R device const float *\n"
        "#define GRID uint2 grid [[thread_position_in_grid]]\n#define LANE uint l [[thread_index_in_simdgroup]]\n"
        "#define FOR_UNROLL(...) _Pragma(\"clang loop unroll(full)\") for(__VA_ARGS__)\n"];
    [src appendString:cut(s,@"kernel void mqa(")];
    NSString *fast=[NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:nil];
    [src appendString:cut(fast,@"kernel void mtp_mqa_part(")];
    [src appendString:cut(s,@"kernel void mqa_join(")];
    [src appendString:@"kernel void sweep(device float4 *x,uint i [[thread_position_in_grid]]){ x[i]+=1; }\n"];
    NSError *e=nil;id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib=[gpu newLibraryWithSource:src options:nil error:&e];
    need(lib!=nil,e.description.UTF8String);
    id<MTLComputePipelineState> P[4];const char *names[]={"mqa","mtp_mqa_part","mqa_join","sweep"};
    for(int i=0;i<4;i++){ P[i]=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@(names[i])] error:&e];need(P[i]!=nil,names[i]); }
    id<MTLBuffer> q=[gpu newBufferWithLength:4224*16*2 options:0],kv=[gpu newBufferWithLength:(size_t)KEYS*1024 options:0],
        y0=[gpu newBufferWithLength:16384 options:0],y1=[gpu newBufferWithLength:16384 options:0],
        par=[gpu newBufferWithLength:16*32*65*16 options:0],idx=[gpu newBufferWithLength:8192 options:0],big=[gpu newBufferWithLength:96<<20 options:0];
    srand48(7);
    for(int i=0;i<4096;i++) ((float *)q.contents)[i]=drand48()*4-2;
    for(size_t i=0;i<(size_t)KEYS*512;i++) ((__fp16 *)kv.contents)[i]=drand48()*4-2;
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    unsigned counts[]={40,1000,2047,2048,2049,12000};
    for(int c=0;c<6;c++){
        unsigned n=counts[c],p[2]={0,n-1};
        for(unsigned j=0;j<2048;j++) ((unsigned *)idx.contents)[j]=n>2048?(unsigned)((unsigned long)j*n/2048):j;
        double t[2][64];int groups[2]={0};
        for(int k=0;k<48;k++) for(int o=0;o<2;o++){
            int v=((0x96>>(k&7))&1)^o;
            for(int w=0;w<2;w++){
                id<MTLCommandBuffer> cb=[queue commandBuffer];
                id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
                if(!w){ [enc setComputePipelineState:P[3]];[enc setBuffer:big offset:0 atIndex:0];[enc dispatchThreads:MTLSizeMake((96<<20)/16,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
                else for(int r=0;r<REP;r++){
                    id<MTLBuffer> b[]={q,kv,v?par:y0,par,idx};NSUInteger off[5]={0};
                    [enc setComputePipelineState:P[v]];[enc setBuffers:b offsets:off withRange:NSMakeRange(0,5)];
                    [enc setBytes:p length:8 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(v?16*32*32:4096,1,1) threadsPerThreadgroup:MTLSizeMake(v?128:256,1,1)];
                    if(v){ [enc setComputePipelineState:P[2]];[enc setBuffer:par offset:0 atIndex:0];[enc setBuffer:y1 offset:0 atIndex:1];
                        [enc dispatchThreads:MTLSizeMake(4096,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)]; }
                }
                [enc endEncoding];[cb commit];[cb waitUntilCompleted];need(cb.status==MTLCommandBufferStatusCompleted,"GPU");
                if(w && k>=8) t[v][groups[v]++]=(cb.GPUEndTime-cb.GPUStartTime)*1e6/REP;
            }
        }
        double err=0,norm=0;float *a=y0.contents,*b=y1.contents;
        for(int i=0;i<4096;i++){ need(isfinite(a[i])&&isfinite(b[i]),"finite");err+=(a[i]-b[i])*(a[i]-b[i]);norm+=a[i]*a[i]; }
        for(int v=0;v<2;v++) qsort(t[v],groups[v],8,up);
        printf("%6u keys: mqa %6.1f us (%.1f..%.1f)  part+join %6.1f us (%.1f..%.1f)  relative error %.2g\n",n,
            t[0][20],t[0][4],t[0][36],t[1][20],t[1][4],t[1][36],sqrt(err/norm));
    }
}return 0; }
