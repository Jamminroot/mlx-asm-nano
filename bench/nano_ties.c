// nano_ties against the system qsort: same ID at the same position.
// clang -O3 -Wall -Wextra bench/nano_ties.c src/aarch64/nano_ties.S -o /tmp/nano-ties
// /tmp/nano-ties [seed]
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct { unsigned id; float p; } Candidate;
extern unsigned nano_ties(Candidate *c,unsigned n,unsigned rank);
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
static void speed(unsigned n){
    double t[2][21];
    unsigned sum=0;
    for(unsigned j=0;j<21;j++){
        for(unsigned i=0;i<n;i++) in[i]=(Candidate){i,expf(-(float)(rnd()%4096)*.004f)};
        unsigned rank=rnd()%(n<100?n:100);
        memcpy(want,in,n*sizeof *in);memcpy(mem,in,n*sizeof *in);
        double a=now();
        qsort(want,n,sizeof *want,plain);
        double b=now();
        unsigned id=nano_ties(mem,n,rank);
        t[1][j]=now()-b;t[0][j]=b-a;
        if(id!=want[rank].id){ puts("FAIL speed");exit(1); }
        sum+=id;
    }
    for(unsigned j=0;j<2;j++) qsort(t[j],21,sizeof(double),cmp);
    printf("n %6u  qsort %9.2f us  nano_ties %8.2f us  %.1fx  (%u)\n",n,t[0][10],t[1][10],t[0][10]/t[1][10],sum&1);
}
int main(int argc,char **argv){
    unsigned seed=argc>1?atoi(argv[1]):1;
    state=0x9E3779B97F4A7C15ull*(seed+1);
    for(unsigned s=0;s<shapes;s++){
        for(unsigned n=1;n<=300;n++) for(unsigned j=0;j<(n<64?24:4);j++) round_(s,n,n);
        for(unsigned j=0;j<60;j++) round_(s,301+rnd()%8000,64);
        // The adversary costs quadratic value lookups only inside qsort itself.
        for(unsigned j=0;j<3;j++) round_(s,j?max-rnd()%200000:max,48);
    }
    unsigned long long all=0;
    for(unsigned s=0;s<shapes;s++){ printf("%-10s %llu positions equal\n",names[s],checks[s]);all+=checks[s]; }
    printf("seed %u: %llu/%llu equal to qsort\n",seed,all,all);
    if(seed==1) for(unsigned n=32;n<=max;n*=8) speed(n);
    if(seed==1) speed(max);
    return 0;
}
