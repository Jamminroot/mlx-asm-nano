// Benchmark-only. Record timestamps after completion, never write to the
// pipe or log between dispatches. Metal timestamps share the uptime clock.
#include <mach/mach_time.h>
typedef struct {
    const char *kind;
    double begin,submit,start,end,ready;
    unsigned ahead;
} GapRow;
static GapRow gapRows[4096];
static unsigned gapCount,gapRequest,gapPrompt;
static double gapScale,gapEarly[2][2];
static double gapNow(void){return mach_absolute_time()*gapScale;}
#ifdef NANO_YIELD_COMPARE
// Each entry covers one decode decision, including waits, context and
// streaming. The following entry's start closes the previous interval.
typedef struct { double start; unsigned pos; const char *kind; } YieldRow;
static YieldRow yieldRows[4096];
static unsigned yieldCount;
static void yieldRecord(unsigned pos,const char *kind){
    require(yieldCount<4096,"decode trace overflow");
    yieldRows[yieldCount++]=(YieldRow){gapNow(),pos,kind};
}
static void yieldFlush(unsigned pos,unsigned mode){
    yieldRecord(pos,"end");
    for(unsigned i=1;i<yieldCount;i++){
        YieldRow a=yieldRows[i-1],b=yieldRows[i];
        fprintf(stderr,"yield %u %u %s %u %u %.6f\n",gapRequest,mode,a.kind,
                a.pos-gapPrompt,b.pos-a.pos,1000*(b.start-a.start));
    }
    yieldCount=0;
}
#endif
static void gapReset(unsigned prompt){
    mach_timebase_info_data_t scale;
    mach_timebase_info(&scale);
    gapScale=1e-9*scale.numer/scale.denom;
    gapCount=0;gapPrompt=prompt;gapRequest++;
}
static void gapAdd(const char *kind,id<MTLCommandBuffer> cmd,double begin,double submit,double ready,unsigned ahead){
    if(!gapPrompt || gapCount>=sizeof gapRows/sizeof gapRows[0]) return;
    gapRows[gapCount++]=(GapRow){kind,begin,submit,cmd.GPUStartTime,cmd.GPUEndTime,ready,ahead};
}
static void gapFlush(void){
    for(unsigned i=0;i<gapCount;i++){
        GapRow r=gapRows[i];
        fprintf(stderr,"gap %u %s %u %.9f %.9f %.9f %.9f %.9f\n",
                gapRequest,r.kind,r.ahead,r.begin,r.submit,r.start,r.end,r.ready);
    }
    gapPrompt=0;
}
#define GAP_TIME(name) double name=gapNow()
