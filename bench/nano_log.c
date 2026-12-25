// nano_logf against the system logf, bit for bit, on all 2^32 float32.
// clang -O3 -Wall -Wextra bench/nano_log.c src/aarch64/nano_log.S -o /tmp/nano-log
// /tmp/nano-log [unit]     unit: only min_p values, 0..1
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
extern float nano_logf(float x);
enum { jobs=6, step=1<<16 };
static uint32_t bits(float v){ uint32_t u;memcpy(&u,&v,4);return u; }
static float real(uint32_t u){ float v;memcpy(&v,&u,4);return v; }
static double now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static uint64_t sweep(const char *name,uint32_t first,uint32_t last){
    static _Atomic uint64_t wrong,seen;
    static _Atomic uint32_t example;
    wrong=seen=0;
    uint64_t total=(uint64_t)last-first+1,chunks=(total+step-1)/step;
    double t=now();
    dispatch_apply(jobs,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^(size_t job){
        uint64_t w=0,n=0;
        for(uint64_t c=job;c<chunks;c+=jobs){
            uint64_t end=(c+1)*step<total?(c+1)*step:total;
            for(uint64_t i=c*step;i<end;i++,n++){
                float x=real(first+(uint32_t)i);
                if(bits(nano_logf(x))!=bits(logf(x))){ w++;example=bits(x); }
            }
        }
        wrong+=w;seen+=n;
    });
    printf("%-22s %llu/%llu equal, %.1f s\n",name,seen-wrong,total,(now()-t)*1e-6);
    if(wrong){
        float x=real(example);
        printf("  e.g. %08x %a: %a, logf %a\n",bits(x),x,nano_logf(x),logf(x));
    }
    return wrong+(seen!=total);
}
// Each argument depends on the previous result: latency of one call. The
// pointer and mask are volatile so that neither call can be folded away.
static double latency(float (*volatile call)(float)){
    static float x[1024];
    static volatile uint32_t none;
    enum { calls=1<<18 };
    float (*f)(float)=call;
    uint32_t mask=none,last=0;
    for(unsigned i=0;i<1024;i++) x[i]=(i+1)/1025.f;
    double t=now();
    for(unsigned i=0;i<calls;i++) last=bits(f(real(bits(x[i&1023])|(last&mask))));
    t=now()-t;
    none=last&mask;
    return t*1e3/calls;
}
int main(int argc,char **argv){
    int unit=argc>1 && !strcmp(argv[1],"unit");
    uint64_t bad=sweep("0 <= x <= 1",0,0x3f800000);
    if(!unit){
        bad+=sweep("1 < x, +inf, +NaN",0x3f800001,0x7fffffff);
        bad+=sweep("-0, x < 0, -inf, -NaN",0x80000000,0xffffffff);
        double t[2][21];
        for(unsigned j=0;j<21;j++){ t[0][j]=latency(logf);t[1][j]=latency(nano_logf); }
        for(unsigned j=0;j<2;j++) qsort(t[j],21,sizeof(double),cmp);
        printf("per call: logf %.2f ns, nano_logf %.2f ns\n",t[0][10],t[1][10]);
    }
    return bad!=0;
}
