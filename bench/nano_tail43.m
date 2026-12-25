// The 81 copies after tree_accept, release kernels and sizes, no model:
//   serial     as released, each waits for the one before
//   together   the same dispatches in a concurrent encoder, no barriers
//   fused      one dispatch per 12 state buffers, concurrent
//   five       nano_fast43.metal in the released serial encoder
// argv: nano_draft.metal nano_mtp.metal nano_fast43.metal. Paths: straight (nothing to copy) and
// a jump to the alternative. Checks that all three leave the same bytes.
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
static void need(int ok,const char *s){ if(!ok){ fprintf(stderr,"tail43: %s\n",s);exit(1); } }
static int up(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }
static NSString *kernel(NSString *file,NSString *name){
    NSString *s=[NSString stringWithContentsOfFile:file encoding:NSUTF8StringEncoding error:nil];
    s=[s stringByReplacingOccurrencesOfString:@"\r" withString:@""];
    NSRange a=[s rangeOfString:[NSString stringWithFormat:@"kernel void %@(",name]];
    need(a.length,name.UTF8String);
    NSRange b=[s rangeOfString:@"\n}" options:0 range:NSMakeRange(a.location,s.length-a.location)];
    return [s substringWithRange:NSMakeRange(a.location,b.location+2-a.location)];
}
enum { PAIRS=32,CONV=202752,GDP=786432,LAYERS=8 };
int main(int argc,char **argv){ @autoreleasepool {
    need(argc==4,"nano_draft.metal nano_mtp.metal nano_fast43.metal");
    NSMutableString *src=[NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n#define ID uint i [[thread_position_in_grid]]\n"];
    for(NSString *n in @[@"tree_state",@"tree_cache"]) [src appendFormat:@"%@\n",kernel(@(argv[1]),n)];
    [src appendFormat:@"%@\n",kernel(@(argv[2]),@"mtp_gather")];
    for(NSString *n in @[@"tree_state5",@"tree_cache5"]) [src appendFormat:@"%@\n",kernel(@(argv[3]),n)];
    [src appendString:@"kernel void state12("];
    for(int i=0;i<12;i++) [src appendFormat:@"device uint4 *d%d [[buffer(%d)]],",i,i];
    [src appendString:@"constant uint2 *p [[buffer(12)]],device const uint *ctl [[buffer(13)]],constant uint &size [[buffer(14)]],uint2 g [[thread_position_in_grid]]){\n"
        " uint n=ctl[24],src=ctl[19+n]+1;if(src==n) return;\n uint to=((p[0].y+n)&7)*size+g.x,from=((p[0].y+src)&7)*size+g.x;\n switch(g.y){\n"];
    for(int i=0;i<12;i++) [src appendFormat:@"  case %d: d%d[to]=d%d[from];break;\n",i,i,i];
    [src appendString:@" }}\n"];
    NSError *e=nil;
    id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib=[gpu newLibraryWithSource:src options:nil error:&e];
    need(lib!=nil,e.description.UTF8String);
    id<MTLComputePipelineState> state=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tree_state"] error:&e],
        cache=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tree_cache"] error:&e],
        gather=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mtp_gather"] error:&e],
        many=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"state12"] error:&e];
    id<MTLComputePipelineState> state5=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tree_state5"] error:&e],
        cache5=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tree_cache5"] error:&e];
    need(state && cache && gather && many && state5 && cache5,"pipelines");
    id<MTLCommandQueue> q=[gpu newCommandQueue];
    static id<MTLBuffer> st[2*PAIRS],kv[2*LAYERS],size[2],cfg[2]; // blocks cannot capture arrays
    id<MTLBuffer> p=[gpu newBufferWithLength:4104 options:0],ctl=[gpu newBufferWithLength:192 options:0],
        cap=[gpu newBufferWithLength:8 options:0],hid=[gpu newBufferWithLength:98304 options:0],ring=[gpu newBufferWithLength:1024*12288 options:0];
    for(int i=0;i<2*PAIRS;i++) st[i]=[gpu newBufferWithLength:8*(i&1?GDP:CONV) options:0];
    for(int i=0;i<2*LAYERS;i++) kv[i]=[gpu newBufferWithLength:i&1?1<<20:4<<20 options:0];
    for(int i=0;i<2;i++){
        size[i]=[gpu newBufferWithLength:8 options:0];*(unsigned *)size[i].contents=(i?GDP:CONV)/16;
        cfg[i]=[gpu newBufferWithLength:8 options:0];((unsigned *)cfg[i].contents)[0]=i?64:256;((unsigned *)cfg[i].contents)[1]=1;
    }
    *(unsigned *)cap.contents=1024;((unsigned *)p.contents)[1]=3001;
    unsigned *c=ctl.contents;
    void (^fill)(void)=^{ for(int i=0;i<2*PAIRS;i++){ unsigned *w=st[i].contents;for(size_t j=0;j<st[i].length/4;j+=64) w[j]=(unsigned)(j*2654435761u+i); }
        for(int i=0;i<2*LAYERS;i++){ unsigned *w=kv[i].contents;for(size_t j=0;j<kv[i].length/4;j++) w[j]=(unsigned)(j*2654435761u+i*77); } };
    unsigned long long (^hash)(void)=^unsigned long long{ unsigned long long h=1;for(int i=0;i<2*PAIRS;i++){ unsigned long long *w=st[i].contents;for(size_t j=0;j<st[i].length/8;j++) h=(h^w[j])*0x9e3779b97f4a7c15ull; }
        for(int i=0;i<2*LAYERS;i++){ unsigned long long *w=kv[i].contents;for(size_t j=0;j<kv[i].length/8;j++) h=(h^w[j])*0x9e3779b97f4a7c15ull; }return h; };
    double (^run)(int)=^double(int kind){
        id<MTLCommandBuffer> cmd=[q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> x=kind%3?[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]:[cmd computeCommandEncoder];
        #define B(b,i) [x setBuffer:b offset:0 atIndex:i]
        if(kind==3){
            for(int c=0;c<2;c++) for(int k=0;k<2;k++) for(int at=0,all=c?PAIRS:LAYERS;at<all;at+=5){
                int n=MIN(5,all-at);unsigned size=c?(k?GDP:CONV)/64:k?64:256,cfg5[2]={size,(unsigned)n},group=c?96:size;
                [x setComputePipelineState:c?state5:cache5];
                for(int j=0;j<5;j++) B((c?st:kv)[2*(at+MIN(j,n-1))+k],j);
                B(p,5);B(ctl,6);[x setBytes:cfg5 length:8 atIndex:7];
                [x dispatchThreadgroups:MTLSizeMake(n*size/group,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
            }
        }else
        for(int i=0;i<2*LAYERS;i++){ [x setComputePipelineState:cache];B(kv[i],0);B(p,1);B(ctl,2);B(cfg[i&1],3);
            [x dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(i&1?64:256,1,1)]; }
        [x setComputePipelineState:gather];B(hid,0);B(ring,1);B(p,2);B(ctl,3);B(cap,4);
        [x dispatchThreadgroups:MTLSizeMake(3,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        if(kind==3); else if(kind<2) for(int i=0;i<2*PAIRS;i++){ [x setComputePipelineState:state];B(st[i],0);B(p,1);B(ctl,2);B(size[i&1],3);
            [x dispatchThreadgroups:MTLSizeMake((i&1?GDP:CONV)/16/96,1,1) threadsPerThreadgroup:MTLSizeMake(96,1,1)]; }
        else for(int k=0;k<2;k++) for(int at=0;at<PAIRS;at+=12){
            [x setComputePipelineState:many];
            for(int j=0;j<12;j++) B(st[2*MIN(at+j,PAIRS-1)+k],j);
            B(p,12);B(ctl,13);B(size[k],14);
            [x dispatchThreadgroups:MTLSizeMake((k?GDP:CONV)/16/96,MIN(12,PAIRS-at),1) threadsPerThreadgroup:MTLSizeMake(96,1,1)];
        }
        [x endEncoding];[cmd commit];[cmd waitUntilCompleted];
        need(cmd.status==MTLCommandBufferStatusCompleted,"GPU");
        return (cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
    };
    static const char *const name[]={"serial","together","fused","five"};
    for(int path=0;path<2;path++){
        // two rows kept: root, then row 1 (straight) or row 3 (the alternative)
        c[24]=2;c[20]=0;c[21]=path?3:1;
        unsigned long long want=0;
        for(int k=0;k<4;k++){ fill();run(k);unsigned long long h=hash();if(!k) want=h;need(h==want,"different bytes"); }
        double t[4][400];
        for(int i=-20;i<400;i++) for(int j=0;j<4;j++) @autoreleasepool { int k=(i+20+j)%4;double v=run(k);if(i>=0) t[k][i]=v; }
        printf("%s path, same bytes:",path?"jump":"straight");
        for(int k=0;k<4;k++){ qsort(t[k],400,8,up);printf("  %s %.1f us (%.1f..%.1f)",name[k],t[k][200],t[k][40],t[k][360]); }
        printf("\n");
    }
}return 0;}
