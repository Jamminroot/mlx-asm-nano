// nano_exp against the system expf, bit for bit, on every float32 in the
// supported range, and against the sampler expression on scaled logits.
// clang -O3 -Wall -Wextra bench/nano_exp.c src/aarch64/nano_exp.S -o /tmp/nano-exp
// /tmp/nano-exp [LOGITS_F32 VOCAB]
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
extern void nano_exp(const float *z,const unsigned *list,float *out,unsigned n,float peak,float temp);
enum { V=262144, N=1<<16, jobs=6 };
static uint32_t bits(float v){ uint32_t u;memcpy(&u,&v,4);return u; }
static float real(uint32_t u){ float v;memcpy(&v,&u,4);return v; }
static uint64_t state=20261224;
static uint32_t rnd(void){ state=state*6364136223846793005ULL+1442695040888963407ULL;return state>>32; }
static double now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static unsigned identity[N];
// Every pattern from first to last inclusive, zero and unit scaling. The
// quotient (x-0)/1 keeps all bits, including -0 and subnormals.
static uint64_t sweep(const char *name,uint32_t first,uint32_t last){
    static _Atomic uint64_t wrong,zero,tiny;
    static _Atomic uint32_t example;
    wrong=zero=tiny=0;
    uint64_t total=(uint64_t)last-first+1,chunks=(total+N-1)/N;
    double t=now();
    dispatch_apply(jobs,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^(size_t job){
        float *x=malloc(N*4),*y=malloc(N*4);
        uint64_t w=0,z=0,s=0;
        for(uint64_t c=job;c<chunks;c+=jobs){
            uint32_t from=first+(uint32_t)(c*N);
            unsigned n=total-c*N<N?total-c*N:N;
            for(unsigned i=0;i<n;i++) x[i]=real(from+i);
            nano_exp(x,identity,y,n,0,1);
            for(unsigned i=0;i<n;i++){
                uint32_t a=bits(y[i]),b=bits(expf(x[i]));
                if(a!=b){ w++;example=from+i; }
                z+=!b;s+=b && b<0x00800000;
            }
        }
        wrong+=w;zero+=z;tiny+=s;
        free(x);free(y);
    });
    printf("%s: %llu/%llu equal, %llu zero and %llu subnormal results, %.1f s\n",name,
           total-wrong,total,zero,tiny,(now()-t)*1e-6);
    if(wrong){ uint32_t e=example;printf("  e.g. %08x %a: expf %a\n",e,real(e),expf(real(e))); }
    return wrong;
}
// Calls expf exactly as the sampler does.
__attribute__((noinline)) static void old(const float *z,const unsigned *list,float *out,unsigned n,float peak,float temp){
    for(unsigned j=0;j<n;j++) out[j]=expf((z[list[j]]-peak)/temp);
}
static unsigned list[V];
static float want[V+2],got[V+2];
static unsigned pick(const float *z,unsigned v,float cutoff){
    unsigned n=0;
    for(unsigned i=0;i<v;i++) if(z[i]>=cutoff) list[n++]=i;
    return n;
}
static uint64_t compare(const float *z,unsigned n,float peak,float temp){
    uint64_t wrong=0;
    got[0]=got[n+1]=-7;
    old(z,list,want+1,n,peak,temp);
    nano_exp(z,list,got+1,n,peak,temp);
    for(unsigned i=1;i<=n;i++) wrong+=bits(got[i])!=bits(want[i]);
    return wrong+(got[0]!=-7)+(got[n+1]!=-7);
}
static void speed(const char *name,const float *z,unsigned n,float peak,float temp){
    unsigned loops=1+200000/(n+1);
    double t[2][21];
    for(unsigned j=0;j<21;j++){
        double a=now();
        for(unsigned i=0;i<loops;i++) old(z,list,want+1,n,peak,temp);
        double b=now();
        for(unsigned i=0;i<loops;i++) nano_exp(z,list,got+1,n,peak,temp);
        t[1][j]=(now()-b)/loops;t[0][j]=(b-a)/loops;
    }
    for(unsigned j=0;j<2;j++) qsort(t[j],21,sizeof(double),cmp);
    printf("%-26s n %6u  expf %8.3f us  nano_exp %8.3f us  %.1fx\n",name,n,t[0][10],t[1][10],t[0][10]/t[1][10]);
}
int main(int argc,char **argv){
    for(unsigned i=0;i<N;i++) identity[i]=i;
    uint64_t bad=sweep("x <= 0, -0 to -inf",0x80000000u,0xff800000u);
    bad+=sweep("0 <= x < 128",0,0x42ffffffu);
    static float z[V];
    float *rows=NULL;
    unsigned v=V,count=1;
    if(argc==3){
        FILE *f=fopen(argv[1],"rb");
        v=atoi(argv[2]);
        if(!f || !v || v>V) return 2;
        rows=malloc(64ul*v*4);
        count=fread(rows,4ul*v,64,f);
        fclose(f);
        if(!count) return 2;
    }
    const float temps[]={.3f,.6f,.7f,.8f,1,1.3f,2},cuts[]={0,1e-4f,.01f,.05f,.1f};
    uint64_t checks=0,wrong=0,sizes[5]={};
    for(unsigned r=0;r<(rows?count:16);r++){
        const float *row=rows?rows+(size_t)r*v:z;
        if(!rows) for(unsigned i=0;i<V;i++) z[i]=((int)(rnd()>>8)-(1<<23))*0x1p-20f+(rnd()%5000?0:12);
        float peak=-INFINITY;
        for(unsigned i=0;i<v;i++) if(row[i]>peak) peak=row[i];
        for(unsigned t=0;t<7;t++) for(unsigned c=0;c<5;c++){
            unsigned n=pick(row,v,peak+temps[t]*logf(cuts[c]));
            wrong+=compare(row,n,peak,temps[t]);checks+=n;
            if(temps[t]==1) sizes[c]+=n;
        }
        // Every tail length, with nothing written past the end.
        unsigned n=pick(row,v,-INFINITY);
        for(unsigned k=0;k<40 && k<=n;k++){ wrong+=compare(row,k,peak,.7f);checks+=k; }
    }
    printf("sampler expression on %s rows: %llu/%llu equal\n",rows?"captured":"synthetic",checks-wrong,checks);
    bad+=wrong;
    const float *row=rows?rows:z;
    float peak=-INFINITY;
    for(unsigned i=0;i<v;i++) if(row[i]>peak) peak=row[i];
    for(unsigned c=0;c<5;c++) printf("min_p %g: mean %.1f candidates at T=1\n",cuts[c],(double)sizes[c]/(rows?count:16));
    speed("whole row",row,pick(row,v,-INFINITY),peak,1);
    speed("first row, tail 17",row,pick(row,v,peak-17),peak,1);
    pick(row,v,-INFINITY);
    for(unsigned k=1;k<=4096;k*=4) speed("fixed count",row,k,peak,1);
    return bad!=0;
}
