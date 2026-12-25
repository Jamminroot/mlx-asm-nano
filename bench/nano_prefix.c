// nano_prefix against a scalar loop, with inputs flush against PROT_NONE
// pages on either side, then timing. Run through bench/nano_prefix.sh.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
extern unsigned nano_prefix(const int32_t *a,const int32_t *b,unsigned n);
enum { MAX=65536, ROUNDS=31 };
static void require(int ok,const char *msg){ if(!ok){fprintf(stderr,"nano_prefix: %s\n",msg);exit(1);} }
static uint64_t seed=20261224;
static uint32_t rnd(void){ // splitmix64
    uint64_t z=seed+=0x9e3779b97f4a7c15ULL;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;
    return (z^(z>>31))>>32;
}
__attribute__((noinline)) static unsigned scalar(const int32_t *a,const int32_t *b,unsigned n){
    unsigned i=0;
    while(i<n && a[i]==b[i]) i++;
    return i;
}
// What the engine does today: all or nothing.
__attribute__((noinline)) static unsigned whole(const int32_t *a,const int32_t *b,unsigned n){
    return memcmp(a,b,n*sizeof *a)?0:n;
}
typedef struct { int32_t *first,*end; } Guarded; // [first,end) is MAX+page tokens
static Guarded guarded(void){
    size_t page=getpagesize(),size=(MAX*4+page-1)/page*page+page;
    char *p=mmap(NULL,size+2*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    require(p!=MAP_FAILED,"mmap");
    require(!mprotect(p,page,PROT_NONE) && !mprotect(p+page+size,page,PROT_NONE),"mprotect");
    return (Guarded){(int32_t *)(p+page),(int32_t *)(p+page+size)};
}
static Guarded A,B;
static uint64_t cases;
static void check(const int32_t *a,const int32_t *b,unsigned n,unsigned expected){
    unsigned got=nano_prefix(a,b,n);
    cases++;
    if(got!=expected || scalar(a,b,n)!=expected){
        fprintf(stderr,"n %u expected %u got %u\n",n,expected,got);exit(1);
    }
}
// Placement bit 0/1: a/b ends at its guard page instead of starting there.
static void place(unsigned n,unsigned mode,int32_t **a,int32_t **b){
    *a=mode&1?A.end-n:A.first;*b=mode&2?B.end-n:B.first;
    for(unsigned i=0;i<n;i++) (*a)[i]=(*b)[i]=rnd();
}
static double now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static int order(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
int main(void){
    A=guarded();B=guarded();
    int32_t *a,*b;
    // Every length to 260, every first mismatch, every bit over the sweep.
    for(unsigned n=0;n<=260;n++) for(unsigned mode=0;mode<4;mode++){
        place(n,mode,&a,&b);
        check(a,b,n,n);
        for(unsigned at=0;at<n;at++){
            int32_t old=b[at];
            b[at]^=1u<<((at+n+mode)%32);
            check(a,b,n,at);
            // Later differences must not win, and shorter n must ignore them.
            unsigned later=at+rnd()%(n-at);
            int32_t keep=a[later];
            if(later!=at) a[later]^=1u<<(rnd()%32);
            check(a,b,n,at);check(a,b,at,at);
            a[later]=keep;b[at]=old;
        }
    }
    // Interior starts: all relative alignments, live differing data after n.
    for(unsigned da=0;da<8;da++) for(unsigned db=0;db<8;db++) for(unsigned n=0;n<=100;n++){
        a=A.first+da;b=B.first+db;
        for(unsigned i=0;i<n;i++) a[i]=b[i]=rnd();
        a[n]=1;b[n]=2;
        check(a,b,n,n);
        if(n){ unsigned at=rnd()%n;b[at]=~b[at];check(a,b,n,at); }
    }
    static const unsigned large[]={511,512,1023,4096,4097,8191,16383,16384,32767,65503,65535,65536};
    for(unsigned c=0;c<sizeof large/sizeof *large;c++) for(unsigned mode=0;mode<4;mode++){
        unsigned n=large[c];
        place(n,mode,&a,&b);
        check(a,b,n,n);
        for(unsigned r=0;r<200;r++){
            unsigned at=r<40?r:r<80?n-1-(r-40):rnd()%n;
            b[at]^=1u<<(rnd()%32);check(a,b,n,at);b[at]=a[at];
        }
    }
    printf("differential: %llu cases match, no access outside the inputs\n",(unsigned long long)cases);

    typedef unsigned (*Fn)(const int32_t *,const int32_t *,unsigned);
    static const Fn fn[]={scalar,nano_prefix,whole};
    static const unsigned sizes[]={0,1,3,8,31,64,512,4096,16384,65536};
    puts("ns per call on equal inputs, median of 31, shuffled:\n     n     scalar  nano_prefix   memcmp (equality only)   scalar/neon");
    volatile unsigned sink=0;
    for(unsigned c=0;c<sizeof sizes/sizeof *sizes;c++){
        unsigned n=sizes[c],reps=n<64?200000:20000000/n+1;
        if(reps>200000) reps=200000;
        if(n>=512) reps=2000000/n+4;
        double ns[3][ROUNDS];
        place(n,3,&a,&b);
        for(int r=-3;r<ROUNDS;r++){
            unsigned at=rnd()%3,step=1+rnd()%2;
            for(unsigned j=0;j<3;j++){
                unsigned m=(at+j*step)%3;
                double t=now();
                for(unsigned i=0;i<reps;i++) sink+=fn[m](a,b,n);
                t=(now()-t)/reps;
                if(r>=0) ns[m][r]=t;
            }
        }
        for(unsigned m=0;m<3;m++) qsort(ns[m],ROUNDS,sizeof(double),order);
        printf("%6u %10.1f %12.1f %8.1f %27.1fx\n",n,ns[0][ROUNDS/2],ns[1][ROUNDS/2],ns[2][ROUNDS/2],ns[0][ROUNDS/2]/ns[1][ROUNDS/2]);
    }
    return 0;
}
