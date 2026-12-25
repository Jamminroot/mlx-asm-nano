// index_top against the five steps of nano_fast43.metal, no model.
// First exactness: random lengths and score shapes, ties and saturated bins
// included, the lists must be equal. Then time for one row (the MTP body) and
// four rows (the verifier). argv: nano.metal nano_fast43.metal [trials]
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static void need(int ok,const char *s){ if(!ok){ fprintf(stderr,"wide43: %s\n",s);exit(1); } }
static int up(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }
static NSString *text(const char *f){
    NSString *s=[NSString stringWithContentsOfFile:@(f) encoding:NSUTF8StringEncoding error:nil];need(s!=nil,f);
    return [s stringByReplacingOccurrencesOfString:@"\r" withString:@""];
}
static NSString *cut(NSString *s,NSString *from){
    NSRange a=[s rangeOfString:from];need(a.length,from.UTF8String);
    NSRange b=[s rangeOfString:@"\n}" options:0 range:NSMakeRange(a.location,s.length-a.location)];
    return [s substringWithRange:NSMakeRange(a.location,b.location+3-a.location)];
}
enum { REP=8,ROWS=4,STEPS=6 };
static const char *const names[STEPS]={"index_top","wide_count","wide_cut","wide_gather","wide_rank","wide_write"};
static id<MTLComputePipelineState> pipe_[STEPS];
static id<MTLBuffer> scores,list[2],counts,info,open_,params;
static void encode(id<MTLComputeCommandEncoder> x,int wide,int rows){
    #define STEP(k,groups,a,b,c) [x setComputePipelineState:pipe_[k]];[x setBuffer:a offset:0 atIndex:0];[x setBuffer:b offset:0 atIndex:1]; \
        if(c) [x setBuffer:c offset:0 atIndex:2]; \
        [x setBuffer:params offset:0 atIndex:c?3:2];[x dispatchThreadgroups:MTLSizeMake(groups,rows,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]
    id<MTLBuffer> none=nil;
    if(!wide){ STEP(0,1,scores,list[0],none);return; }
    STEP(1,16,scores,counts,none);
    STEP(2,1,counts,info,none);
    STEP(3,16,scores,info,open_);
    STEP(4,1,scores,info,open_);
    STEP(5,16,scores,info,list[1]);
}
int main(int argc,char **argv){ @autoreleasepool {
    need(argc>=3,"nano.metal nano_fast43.metal [trials]");
    int trials=argc>3?atoi(argv[3]):400;
    NSMutableString *src=[NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "#define GRID uint2 grid [[thread_position_in_grid]]\n#define LANE uint l [[thread_index_in_simdgroup]]\n"
        "inline uint causalEnd(constant uint2 *p,uint row){ return p[row].y; }\n"];
    [src appendString:cut(text(argv[1]),@"kernel void index_top(")];
    NSString *all=text(argv[2]);
    [src appendString:[all substringFromIndex:[all rangeOfString:@"// index_top spread"].location]];
    NSError *e=nil;id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib=[gpu newLibraryWithSource:src options:nil error:&e];
    need(lib!=nil,e.description.UTF8String);
    for(int k=0;k<STEPS;k++){
        pipe_[k]=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@(names[k])] error:&e];
        need(pipe_[k] && pipe_[k].maxTotalThreadsPerThreadgroup>=256 && pipe_[k].threadExecutionWidth==32,names[k]);
    }
    scores=[gpu newBufferWithLength:ROWS*65536*4 options:0];open_=[gpu newBufferWithLength:ROWS*65536*4 options:0];
    for(int k=0;k<2;k++) list[k]=[gpu newBufferWithLength:ROWS*2048*4 options:0];
    counts=[gpu newBufferWithLength:ROWS*16*2048*4 options:0];info=[gpu newBufferWithLength:ROWS*64*4 options:0];params=[gpu newBufferWithLength:4096 options:0];
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    unsigned *p=params.contents,*z=scores.contents;
    srand48(11);
    for(int trial=0;trial<trials;trial++) @autoreleasepool {
        int kind=trial%8;
        for(int r=0;r<ROWS;r++){
            unsigned end=trial%5==0?2048+(unsigned)(drand48()*4):trial%5==1?4096*(1+(unsigned)(drand48()*16)):2049+(unsigned)(drand48()*63487);
            p[2*r]=0;p[2*r+1]=end-1;
            float scale=(float)exp(drand48()*6-3);
            unsigned seed=(unsigned)(drand48()*4e9);
            for(unsigned j=0;j<65536;j++){
                seed=seed*1664525u+1013904223u;
                float u=(seed>>8)*0x1p-24f,v;
                switch(kind){
                    case 0: v=scale*u*u*u;break;
                    case 1: v=floorf(u*40)*.25f;break;             // ties
                    case 2: v=1.5f;break;                          // one tie
                    case 3: v=u*1e-5f;break;                       // below the window
                    case 4: v=u*1e5f+2e3f;break;                   // above it
                    case 5: v=(u-.97f)*scale;break;                // mostly negative
                    case 6: v=u<.5f?0.f:-0.f;break;
                    default: v=j%7?scale*(1+u*.001f):-u;break;     // one crowded bin
                }
                unsigned b;memcpy(&b,&v,4);z[r*65536+j]=b^((b>>31)?0xffffffffu:0x80000000u);
            }
        }
        for(int k=0;k<2;k++) memset(list[k].contents,0xff,ROWS*2048*4);
        memset(counts.contents,0xff,counts.length);memset(info.contents,0xff,info.length);
        id<MTLCommandBuffer> cb=[queue commandBuffer];id<MTLComputeCommandEncoder> x=[cb computeCommandEncoder];
        encode(x,0,ROWS);encode(x,1,ROWS);
        [x endEncoding];[cb commit];[cb waitUntilCompleted];need(cb.status==MTLCommandBufferStatusCompleted,"GPU");
        for(int r=0;r<ROWS;r++) if(memcmp((unsigned *)list[0].contents+r*2048,(unsigned *)list[1].contents+r*2048,8192)){
            fprintf(stderr,"trial %d kind %d row %d end %u differs\n",trial,kind,r,p[2*r+1]+1);return 1;
        }
    }
    printf("%d x %d lists identical\n",trials,ROWS);
    for(int i=0;i<ROWS*65536;i++){
        float v=2.f*(float)(sqrt(-2*log(1-drand48()))*cos(6.283185307*drand48()));
        unsigned b;memcpy(&b,&v,4);z[i]=b^((b>>31)?0xffffffffu:0x80000000u);
    }
    unsigned ends[]={2100,4096,8192,16384,32768,65536};
    for(int c=0;c<6;c++) for(int rows=1;rows<=ROWS;rows+=3){
        for(int r=0;r<ROWS;r++) p[2*r+1]=ends[c]-1;
        double t[2][40];
        for(int k=-8;k<40;k++) for(int o=0;o<2;o++) @autoreleasepool {
            int v=((0x96>>(k&7))&1)^o;
            id<MTLCommandBuffer> cb=[queue commandBuffer];
            id<MTLComputeCommandEncoder> x=[cb computeCommandEncoder];
            for(int r=0;r<REP;r++) encode(x,v,rows);
            [x endEncoding];[cb commit];[cb waitUntilCompleted];need(cb.status==MTLCommandBufferStatusCompleted,"GPU");
            if(k>=0) t[v][k]=(cb.GPUEndTime-cb.GPUStartTime)*1e6/REP;
        }
        for(int v=0;v<2;v++) qsort(t[v],40,8,up);
        printf("%6u positions %d rows: index_top %7.1f us (%.1f..%.1f)  wide %6.1f us (%.1f..%.1f)\n",ends[c],rows,
               t[0][20],t[0][4],t[0][36],t[1][20],t[1][4],t[1][36]);
    }
}return 0; }
