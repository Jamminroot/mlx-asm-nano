// nano_zip against the sampler's C loop: contents, tails, alignment, page
// edges, and the share of the equal-probability path on an unfiltered row.
// clang -O3 -Wall -Wextra bench/nano_zip.c src/aarch64/nano_zip.S \
//     src/aarch64/nano_{draw,exp,ties}.S -o /tmp/nano-zip && /tmp/nano-zip
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
typedef struct { unsigned id; float p; } Candidate;
extern void nano_zip(const unsigned *ids,const float *p,Candidate *out,unsigned n);
extern unsigned nano_candidates(const float *z,unsigned *out,float cutoff);
extern void nano_exp(const float *z,const unsigned *list,float *out,unsigned n,float peak,float temp);
extern unsigned nano_ties(Candidate *c,unsigned n,unsigned rank);
enum { V=262144, reps=41 };
static uint64_t state=20261224,checks;
static uint32_t rnd(void){ state=state*6364136223846793005ULL+1442695040888963407ULL;return state>>32; }
static double now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }
static int cmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
static double median(double *t){ qsort(t,reps,sizeof *t,cmp);return t[reps/2]; }
__attribute__((noinline)) static void old(const unsigned *list,const float *p,Candidate *c,unsigned n){
    for(unsigned j=0;j<n;j++) c[j]=(Candidate){list[j],p[j]};
}
static void require(int ok,const char *what,unsigned n){
    if(!ok){ printf("FAIL %s, n %u\n",what,n);exit(1); }
    checks++;
}
// Words compared as integers so that every bit pattern counts, NaN included.
static void same(const uint32_t *ids,const uint32_t *p,const uint32_t *got,unsigned n){
    unsigned bad=0;
    for(unsigned j=0;j<n;j++) bad|=(got[2*j]^ids[j])|(got[2*j+1]^p[j]);
    require(!bad,"contents",n);
}
// n pages of memory with an unreadable page on both sides.
static char *fenced(size_t size){
    size_t page=getpagesize();
    char *m=mmap(NULL,size+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0);
    if(m==MAP_FAILED || mprotect(m+page,size,PROT_READ|PROT_WRITE)) exit(2);
    return m+page;
}
static unsigned list[V];
static float z[V],p[V];
static Candidate a[V],b[V];
int main(void){
    size_t page=getpagesize();
    char *fi=fenced(page),*fp=fenced(page),*fo=fenced(page);
    for(unsigned n=0;n<=300;n++){
        // Flush against the fence at the end, then at the start.
        for(int end=0;end<2;end++){
            uint32_t *x=(uint32_t *)(end?fi+page-4*n:fi),*y=(uint32_t *)(end?fp+page-4*n:fp);
            uint32_t *o=(uint32_t *)(end?fo+page-8*n:fo);
            for(unsigned j=0;j<n;j++){ x[j]=rnd();y[j]=rnd(); }
            nano_zip(x,(float *)y,(Candidate *)o,n);
            same(x,y,o,n);
        }
        // Every word alignment of the three pointers, guards around out.
        for(unsigned k=0;k<64;k++){
            uint32_t *x=(uint32_t *)fi+k%4,*y=(uint32_t *)fp+k/4%4,*o=(uint32_t *)fo+4+k/16;
            for(unsigned j=0;j<n;j++){ x[j]=rnd();y[j]=rnd(); }
            memset(fo,0xa5,16+8*n+64);
            nano_zip(x,(float *)y,(Candidate *)o,n);
            same(x,y,o,n);
            unsigned bad=0;
            for(uint32_t *g=(uint32_t *)fo;g<o;g++) bad|=*g^0xa5a5a5a5;
            for(uint32_t *g=o+2*n;g<o+2*n+8;g++) bad|=*g^0xa5a5a5a5;
            require(!bad,"write outside out",n);
        }
    }
    for(unsigned k=0;k<64;k++){
        unsigned n=k?V-rnd()%V:V;
        for(unsigned j=0;j<n;j++){ list[j]=rnd();((uint32_t *)p)[j]=rnd(); }
        old(list,p,a,n);nano_zip(list,p,b,n);
        require(!memcmp(a,b,n*sizeof *a),"C loop",n);
    }
    printf("%llu checks passed\n",checks);

    // The branch taken after nano_match finds equal probabilities, with no
    // min_p: the whole row is a candidate. Quantized logits give the ties.
    for(unsigned i=0;i<V;i++){ list[i]=i;z[i]=-(float)(rnd()%4096)*.004f; }
    z[rnd()%V]=0;
    for(unsigned n=16;n<=V;n*=(n==16384?16:32)){
        double t[2][reps];
        unsigned loops=1+V/n/4;
        for(unsigned j=0;j<reps;j++){
            double s=now();
            for(unsigned i=0;i<loops;i++) old(list,p,a,n);
            double u=now();
            for(unsigned i=0;i<loops;i++) nano_zip(list,p,b,n);
            t[1][j]=(now()-u)/loops;t[0][j]=(u-s)/loops;
        }
        double c=median(t[0]),d=median(t[1]);
        printf("n %6u  C loop %8.3f us  nano_zip %8.3f us  ratio %.3f\n",n,c,d,d/c);
    }
    double t[5][reps];
    unsigned id[2]={};
    for(unsigned j=0;j<reps;j++){
        unsigned rank=rnd()%100;
        double s[6];
        s[0]=now();unsigned n=nano_candidates(z,list,-INFINITY);
        s[1]=now();nano_exp(z,list,p,n,0,1);
        s[2]=now();old(list,p,a,n);
        s[3]=now();nano_zip(list,p,b,n);
        s[4]=now();id[0]=nano_ties(a,n,rank);
        s[5]=now();id[1]=nano_ties(b,n,rank);
        require(n==V && id[0]==id[1],"token",n);
        for(int k=0;k<5;k++) t[k][j]=s[k+1]-s[k];
    }
    const char *names[]={"nano_candidates","nano_exp","C loop","nano_zip","nano_ties"};
    for(int k=0;k<5;k++) printf("unfiltered row  %-15s %8.1f us\n",names[k],median(t[k]));
    return 0;
}
