// NEON nano_ties against the system qsort and scalar nano_ties.
// clang -O3 -Wall -Wextra bench/nano_ties_fast.c bench/nano_ties_scalar.S \
//     src/aarch64/nano_ties.S -o /tmp/nano-ties-fast
// /tmp/nano-ties-fast [seed]            seed 1 also measures time
// /tmp/nano-ties-fast time FILE VOCAB   time on rows of real f32 logits
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
typedef struct { unsigned id; float p; } Candidate;
extern unsigned nano_ties(Candidate *c,unsigned n,unsigned rank);
extern unsigned nano_ties_scalar(Candidate *c,unsigned n,unsigned rank);
enum { max=262144, shapes=9 };
static const char *names[shapes]={"levels","one value","descending","ascending","organ pipe",
    "few swaps","softmax","zero tail","adversary"};
static Candidate in[max],want[max],mem[max+2];
static unsigned long long checks[shapes];
static uint64_t state;
static uint32_t rnd(void){
    state^=state<<13;state^=state>>7;state^=state<<17;
    return (state*0x2545F4914F6CDD1Dull)>>32;
}
static int descending(const void *a,const void *b){
    float x=((const Candidate *)a)->p,y=((const Candidate *)b)->p;
    return (y>x)-(y<x);
}
// McIlroy, "A Killer Adversary for Quicksort": fixes values while qsort runs.
static unsigned value[max],solid,gas,hot;
static int adversary(const void *a,const void *b){
    unsigned x=*(const unsigned *)a,y=*(const unsigned *)b;
    if(value[x]==gas && value[y]==gas) value[x==hot?x:y]=solid++;
    if(value[x]==gas) hot=x;
    else if(value[y]==gas) hot=y;
    return (value[x]>value[y])-(value[x]<value[y]);
}
static void fill(unsigned shape,unsigned n){
    static unsigned order[max];
    unsigned levels=1+rnd()%(rnd()%4?1+rnd()%16:n+1),step=1+(rnd()%3?rnd()%8:0);
    if(shape==8){
        gas=n;solid=0;hot=0;
        for(unsigned i=0;i<n;i++){ order[i]=i;value[i]=gas; }
        qsort(order,n,sizeof *order,adversary);
    }
    for(unsigned i=0;i<n;i++){
        float p;
        switch(shape){
            case 0: p=rnd()%levels;break;
            case 1: p=1;break;
            case 2: p=(n-i)/step;break;
            case 3: p=i/step;break;
            case 4: p=(i<n/2?i:n-i)/step;break;
            case 5: p=(n-i)/step;break;
            case 6: p=expf(-(float)(rnd()%(levels*8))*.0625f);break;
            case 7: p=rnd()%8?0:expf(-(float)(rnd()%64)*.25f);break;
            default: p=(n-value[i])/step;
        }
        in[i]=(Candidate){i,p};
    }
    // Around the 1+n/4 limit of the trial insertion sort.
    if(shape==5 && n>1) for(unsigned j=rnd()%(n/3+2);j--;){
        unsigned i=rnd()%(n-1);
        float t=in[i].p;in[i].p=in[i+1].p;in[i+1].p=t;
    }
    // IDs are arbitrary labels, not positions.
    unsigned mix=rnd();
    for(unsigned i=0;i<n;i++) in[i].id=i^mix;
}
static void verify(unsigned shape,unsigned n,unsigned rank){
    const Candidate guard={0xdeadbeef,-7};
    mem[0]=mem[n+1]=guard;
    memcpy(mem+1,in,n*sizeof *in);
    unsigned got=nano_ties(mem+1,n,rank);
    if(got!=want[rank].id || memcmp(mem,&guard,8) || memcmp(mem+n+1,&guard,8)){
        printf("FAIL %s n %u rank %u: %u, qsort %u\n",names[shape],n,rank,got,want[rank].id);
        exit(1);
    }
    checks[shape]++;
    if(n>1000) return;
    // Again flush against an unreadable page, at the end or at the start.
    static char *m;
    size_t page=getpagesize();
    if(!m){
        m=mmap(NULL,3*page,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0);
        if(m==MAP_FAILED || mprotect(m+page,page,PROT_READ|PROT_WRITE)) exit(2);
    }
    Candidate *c=(Candidate *)(rank&1?m+page:m+2*page-n*sizeof *c);
    memcpy(c,in,n*sizeof *in);
    if(nano_ties(c,n,rank)!=got){ puts("FAIL at a page edge");exit(1); }
}
static void round_(unsigned shape,unsigned n,unsigned ranks){
    fill(shape,n);
    memcpy(want,in,n*sizeof *in);
    qsort(want,n,sizeof *want,descending);
    if(ranks>=n) for(unsigned r=0;r<n;r++) verify(shape,n,r);
    else{
        verify(shape,n,0);verify(shape,n,n-1);
        for(unsigned j=2;j<ranks;j++) verify(shape,n,rnd()%n);
    }
}
static double now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static int plain(const void *a,const void *b){
    float x=((const Candidate *)a)->p,y=((const Candidate *)b)->p;
    return (y>x)-(y<x);
}
// Times one pool, given in in[], at ranks below limit.
static void speed(const char *name,unsigned n,unsigned limit){
    enum { reps=21 };
    double t[3][reps];
    memcpy(want,in,n*sizeof *in);
    for(unsigned j=0;j<reps;j++){
        memcpy(mem,in,n*sizeof *in);
        double a=now();
        qsort(mem,n,sizeof *mem,plain);
        t[0][j]=now()-a;
    }
    memcpy(want,mem,n*sizeof *in);
    for(unsigned j=0;j<reps;j++){
        unsigned rank=rnd()%(n<limit?n:limit),id[2];
        for(unsigned k=0;k<2;k++){
            memcpy(mem,in,n*sizeof *in);
            double a=now();
            id[k]=k?nano_ties(mem,n,rank):nano_ties_scalar(mem,n,rank);
            t[k+1][j]=now()-a;
        }
        if(id[0]!=want[rank].id || id[1]!=want[rank].id){ puts("FAIL speed");exit(1); }
    }
    for(unsigned j=0;j<3;j++) qsort(t[j],reps,sizeof(double),cmp);
    printf("%-22s n %6u  qsort %9.2f  scalar %8.2f  NEON %8.2f us  %.2fx\n",name,n,
           t[0][reps/2],t[1][reps/2],t[2][reps/2],t[1][reps/2]/t[2][reps/2]);
}
static void levels(const char *name,unsigned n,unsigned count,float step,unsigned limit){
    for(unsigned i=0;i<n;i++) in[i]=(Candidate){i,expf(-(float)(rnd()%count)*step)};
    speed(name,n,limit);
}
int main(int argc,char **argv){
    if(argc==4){
        // Rows of real logits: T=1, whole row, and the same rounded to 1/8.
        static float z[max];
        unsigned v=atoi(argv[3]);
        FILE *f=fopen(argv[2],"rb");
        if(!f || !v || v>max) return 2;
        state=1;
        while(fread(z,4,v,f)==v) for(unsigned k=0;k<2;k++){
            float peak=-INFINITY;
            for(unsigned i=0;i<v;i++){ if(k) z[i]=rintf(z[i]*8)/8;if(z[i]>peak) peak=z[i]; }
            for(unsigned i=0;i<v;i++) in[i]=(Candidate){i,expf(z[i]-peak)};
            speed(k?"real, 1/8 steps":"real row",v,100);
        }
        return 0;
    }
    unsigned seed=argc>1?atoi(argv[1]):1;
    state=0x9E3779B97F4A7C15ull*(seed+1);
    for(unsigned s=0;s<shapes;s++){
        for(unsigned n=1;n<=300;n++) for(unsigned j=0;j<(n<64?24:4);j++) round_(s,n,n);
        // Every size around the block path threshold and its 64-wide masks.
        for(unsigned n=301;n<=900;n++) round_(s,n,24);
        for(unsigned j=0;j<60;j++) round_(s,901+rnd()%8000,64);
        // The adversary costs quadratic value lookups only inside qsort itself.
        for(unsigned j=0;j<3;j++) round_(s,j?max-rnd()%200000:max,48);
    }
    unsigned long long all=0;
    for(unsigned s=0;s<shapes;s++){ printf("%-10s %llu positions equal\n",names[s],checks[s]);all+=checks[s]; }
    printf("seed %u: %llu/%llu equal to qsort\n",seed,all,all);
    if(seed==1){
        for(unsigned n=128;n<max;n*=2) if(n<=1024 || n==16384) levels("4096 levels",n,4096,.004f,100);
        levels("4096 levels",max,4096,.004f,100);
        levels("4096 levels, any rank",max,4096,.004f,max);
        levels("256 levels",max,256,.06f,100);
        levels("16 levels",max,16,.5f,100);
        levels("2 levels",max,2,.5f,100);
        levels("one level",max,1,.5f,100);
    }
    return 0;
}
