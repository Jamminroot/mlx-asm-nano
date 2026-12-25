// nano_dfselect vs the C dfSelect() from src/metal/nano_draft.inc at -O3, CPU
// only, with the real codebooks. See nano_dfselect.sh.
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
extern void nano_df_top32(const uint16_t *,unsigned,unsigned *,float *);
extern void nano_df_rescore(const float *,const uint16_t *,const unsigned *,float *);
extern void nano_dfselect(const uint16_t *,const uint16_t *,const uint16_t *,const uint16_t *,unsigned *,unsigned,unsigned);
enum { IDS=262144, ROWS=4 };
static struct { struct { const void *contents; } b; } proposals,selector,predBook,succBook;
#define VERIFY ROWS
#define DRAFT_VOCAB vocab
static unsigned vocab=FULL;
// The engine's code, unchanged; the script compares it with the source.
static inline float dfFloat(uint16_t v){
    uint32_t bits=(uint32_t)v<<16;
    float x; memcpy(&x,&bits,4); return x;
}
// Greedy chain over top-32 unary candidates. Restrict only the *draft*
// vocabulary; the verifier always samples the full target distribution.
static void dfSelect(unsigned *path){
    const uint16_t *z=proposals.b.contents,*h=selector.b.contents;
    const uint16_t *pred=predBook.b.contents,*succ=succBook.b.contents;
    for(unsigned t=1;t<VERIFY;t++){
        unsigned best[32]={0}; float score[32];
        for(unsigned j=0;j<32;j++) score[j]=-INFINITY;
        for(unsigned j=0;j<DRAFT_VOCAB;j++){
            float s=dfFloat(z[t*DRAFT_VOCAB+j]);
            if(s<=score[31]) continue;
            unsigned i=31;
            while(i && s>score[i-1]){ score[i]=score[i-1]; best[i]=best[i-1]; i--; }
            score[i]=s;best[i]=j;
        }
        float peak=-INFINITY;
        path[t]=best[0];
        for(unsigned j=0;j<32;j++){
            float s=score[j];
            for(unsigned u=0;u<256;u++)
                s+=dfFloat(h[t*256+u])*dfFloat(pred[path[t-1]*256+u])*dfFloat(succ[best[j]*256+u]);
            if(s>peak){ peak=s;path[t]=best[j]; }
        }
    }
}
// End of the engine's code. The same two halves, to compare every score.
static void refTop(const uint16_t *z,unsigned n,unsigned *best,float *score){
    for(unsigned j=0;j<32;j++){score[j]=-INFINITY;best[j]=0;}
    for(unsigned j=0;j<n;j++){
        float s=dfFloat(z[j]);
        if(s<=score[31]) continue;
        unsigned i=31;
        while(i && s>score[i-1]){ score[i]=score[i-1]; best[i]=best[i-1]; i--; }
        score[i]=s;best[i]=j;
    }
}
__attribute__((noinline)) static void refRescore(const uint16_t *h,const uint16_t *pred,const uint16_t *succ,const unsigned *best,float *score){
    for(unsigned j=0;j<32;j++){
        float s=score[j];
        for(unsigned u=0;u<256;u++) s+=dfFloat(h[u])*dfFloat(pred[u])*dfFloat(succ[best[j]*256+u]);
        score[j]=s;
    }
}

static const char *what="";
static void require(int ok,const char *msg){ if(!ok){fprintf(stderr,"nano_dfselect: %s: %s\n",what,msg);exit(1);} }
// nano_dfselect with known callee-saved registers; returns how many changed.
uint64_t selectABI(const uint16_t *,const uint16_t *,const uint16_t *,const uint16_t *,unsigned *,unsigned,unsigned);
__asm__(".text\n.p2align 2\n_selectABI:\n"
    "stp x29,x30,[sp,#-160]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "orr x5,x5,#0xffffffff00000000\norr x6,x6,#0xffffffff00000000\n" // upper halves are undefined
    "bl _nano_dfselect\nmov x0,#0\nmov x2,sp\ncmp x2,x29\ncinc x0,x0,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x0,x0,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x0,x0,ne\n.endr\n"
    "mov sp,x29\nldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#160\nret\n");
static uint64_t rng;
static uint32_t rnd(uint32_t n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (uint32_t)(((rng>>32)*n)>>32); }
static uint16_t half(float v){ uint32_t b;memcpy(&b,&v,4);return (uint16_t)(b>>16); }
static float normal(void){ float s=-6;for(int i=0;i<12;i++) s+=(float)rnd(1<<20)/(1<<20);return s; }
// The last byte is followed by an unreadable page.
static uint16_t *guarded(size_t n){
    size_t page=(size_t)getpagesize(),bytes=(n*2+page-1)/page*page;
    uint8_t *p=mmap(NULL,bytes+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    require(p!=MAP_FAILED && !mprotect(p+bytes,page,PROT_NONE),"mmap");
    return (uint16_t *)(p+bytes)-n;
}
static const uint16_t *pred,*succ;
static uint16_t *zEnd,*hEnd;
enum { KINDS=12 };
static void fill(uint16_t *z,unsigned n,unsigned kind){
    static const uint16_t odd[]={0,0x8000,1,0x8001,0x7f80,0xff80,0x7fc0,0xffc0,0xff81,0x7f81,0x3f80,0xbf80,0x7f7f,0xff7f};
    for(unsigned j=0;j<n;j++) switch(kind){
        case 0: case 1: z[j]=half(normal()*5);break;
        case 2: z[j]=half((float)rnd(4)-2);break;           // many equal
        case 3: z[j]=half((float)j-1000);break;             // every value enters
        case 4: z[j]=half(-(float)j);break;
        case 5: z[j]=0x4000;break;
        case 6: z[j]=rnd(50)?0xff80:half(normal());break;   // few finite
        case 7: z[j]=rnd(2)<<15;break;                      // +0 and -0
        case 8: z[j]=odd[rnd(6)];break;
        case 9: z[j]=odd[rnd(14)];break;                    // with NaN
        case 10: z[j]=rnd(n/3+1)?half(normal()*5):odd[6+rnd(4)];break; // rare NaN
        default: z[j]=(uint16_t)rnd(65536);
    }
}
static int same(const float *a,const float *b){
    for(unsigned j=0;j<32;j++) if(memcmp(a+j,b+j,4) && !(a[j]!=a[j] && b[j]!=b[j])) return 0;
    return 1;
}
static unsigned long tops,rescores,selects;
static void checkTop(const uint16_t *z,unsigned n){
    unsigned a[34],b[32];float s[34],r[32];
    memset(a,0xa5,sizeof a);memset(s,0xa5,sizeof s);
    nano_df_top32(z,n,a+1,s+1);refTop(z,n,b,r);
    require(!memcmp(a+1,b,sizeof b),"top 32 indices");
    require(!memcmp(s+1,r,sizeof r),"top 32 values");
    require(a[0]==0xa5a5a5a5 && a[33]==0xa5a5a5a5 && !memcmp(s,a,4) && !memcmp(s+33,a,4),"write outside top 32");
    tops++;
}
static void checkRescore(const uint16_t *h,const uint16_t *p,const uint16_t *c,const unsigned *best,const float *score){
    float hp[256],a[32],b[32];
    for(unsigned u=0;u<256;u++) hp[u]=dfFloat(h[u])*dfFloat(p[u]);
    memcpy(a,score,sizeof a);memcpy(b,score,sizeof b);
    nano_df_rescore(hp,c,best,a);refRescore(h,p,c,best,b);
    require(same(a,b),"scores");
    rescores++;
}
static void checkSelect(const uint16_t *z,const uint16_t *h,const uint16_t *p,const uint16_t *c,unsigned first,unsigned n){
    unsigned a[ROWS+1],b[ROWS+1];
    for(unsigned i=0;i<=ROWS;i++) a[i]=b[i]=0xa5a5a5a5;
    a[0]=b[0]=first;
    proposals.b.contents=z;selector.b.contents=h;predBook.b.contents=p;succBook.b.contents=c;vocab=n;
    require(!selectABI(z,h,p,c,a,ROWS,n),"callee-saved register changed");
    dfSelect(b);
    require(!memcmp(a,b,sizeof a),"path");
    selects++;
}
static double now(void){ return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }
static int order(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }
static void hidden(uint16_t *h,unsigned kind){
    for(unsigned u=0;u<ROWS*256;u++) h[u]=kind==11?(uint16_t)rnd(65536):kind==9 && !rnd(300)?0x7fc0:half(normal());
}
int main(int argc,char **argv){
    require(argc==6,"usage: test model pred-offset succ-offset part parts");
    int fd=open(argv[1],O_RDONLY);
    off_t at[2]={atoll(argv[2]),atoll(argv[3])};
    size_t bytes=IDS*512ul;
    uint16_t *book[2];
    for(unsigned i=0;i<2;i++){ // copies, so that the last row ends at a guard page
        book[i]=guarded(bytes/2);
        for(size_t n=0;n<bytes;){
            ssize_t r=pread(fd,(char *)book[i]+n,bytes-n,at[i]+(off_t)n);
            require(r>0,"cannot read codebook");n+=(size_t)r;
        }
    }
    close(fd);
    pred=book[0];succ=book[1];
    unsigned part=(unsigned)atoi(argv[4]),parts=(unsigned)atoi(argv[5]);
    rng=0x9e3779b97f4a7c15ULL*(part+1);
    zEnd=guarded(ROWS*FULL)+ROWS*FULL;hEnd=guarded(ROWS*256)+ROWS*256;
    uint16_t *h=hEnd-ROWS*256;

    if(!part){ // before anything else runs beside it
        double us[2][201];
        uint16_t *z=zEnd-ROWS*FULL;
        unsigned path[ROWS]={777};
        for(int r=0;r<201;r++){
            fill(z,ROWS*FULL,0);hidden(h,0);
            proposals.b.contents=z;selector.b.contents=h;predBook.b.contents=pred;succBook.b.contents=succ;vocab=FULL;
            for(int k=0;k<2;k++){
                int c=(r^k)&1;
                double t=now();
                if(c) dfSelect(path);
                else nano_dfselect(z,h,pred,succ,path,ROWS,FULL);
                us[c][r]=now()-t;
            }
        }
        for(int c=0;c<2;c++) qsort(us[c],201,sizeof(double),order);
        printf("median of 201, 3 rows of %d: asm %.1f us, C %.1f us\n",FULL,us[0][100],us[1][100]);
        fflush(stdout);
    }
    what="lengths";
    for(unsigned n=0;n<=200;n++) for(unsigned kind=0;kind<KINDS;kind++){
        if((n*KINDS+kind)%parts!=part) continue;
        for(unsigned r=0;r<8;r++){
            uint16_t *z=zEnd-ROWS*n;
            fill(z,ROWS*n,kind);hidden(h,kind);
            for(unsigned t=0;t<ROWS;t++) checkTop(z+t*n,n);
            checkSelect(z,h,pred,succ,rnd(IDS),n);
        }
    }
    what="full rows";
    for(unsigned r=0;r<240/parts;r++){
        uint16_t *z=zEnd-ROWS*FULL;
        fill(z,ROWS*FULL,r%KINDS);hidden(h,r%KINDS);
        for(unsigned t=0;t<ROWS;t++) checkTop(z+t*FULL,FULL);
        checkSelect(z,h,pred,succ,rnd(IDS),FULL);
    }
    what="every predecessor";
    uint16_t *z=zEnd-ROWS*64;
    for(unsigned id=part;id<IDS;id+=parts){
        if(id/parts%256==0){fill(z,ROWS*64,rnd(3));hidden(h,0);}
        checkSelect(z,h,pred,succ,id,64);
    }
    what="every successor";
    unsigned seenIds=0;
    for(unsigned id=part*32;id<IDS;id+=parts*32){
        unsigned best[32];float score[32];
        for(unsigned j=0;j<32;j++){best[j]=id+(j*13+5)%32;score[j]=(float)rnd(64)-32;seenIds++;}
        hidden(h,0);
        checkRescore(h,pred+(size_t)rnd(IDS)*256,succ,best,score);
    }
    what="random books"; // wide exponents, equal rows, and all bit patterns
    static uint16_t p[256*256],c[256*256];
    for(unsigned r=0;r<2000/parts;r++){
        unsigned kind=r%4;
        for(unsigned i=0;i<256*256;i++){
            p[i]=kind==3?(uint16_t)rnd(65536):half(normal()*exp2f((float)rnd(kind==1?40:4)-(kind==1?20:2)));
            c[i]=kind==3?(uint16_t)rnd(65536):kind==2 && i>=256*4?c[i-256*4]:half(normal()*exp2f((float)rnd(kind==1?40:4)-(kind==1?20:2)));
        }
        z=zEnd-ROWS*256;
        fill(z,ROWS*256,kind==2?(r&4?5:2):r%KINDS);hidden(h,kind==3?11:0);
        for(unsigned i=0;i<8;i++){
            unsigned best[32];float score[32];
            refTop(z+rnd(ROWS)*256,256,best,score);
            checkRescore(h+rnd(ROWS)*256,p+rnd(256)*256,c,best,score);
            checkSelect(z,h,p,c,rnd(256),256);
        }
    }
    what="underflow"; // the only place where fused multiply-add would differ
    for(unsigned r=0;r<2000/parts;r++){
        for(unsigned i=0;i<256;i++) p[i]=half(normal()*0x1p-40f);
        for(unsigned i=0;i<256*32;i++) c[i]=half(normal()*0x1p-60f);
        for(unsigned i=0;i<256;i++) h[i]=half(normal()*exp2f(-(float)(20+r%28)));
        unsigned best[32];float score[32]={0};
        for(unsigned j=0;j<32;j++) best[j]=31-j;
        checkRescore(h,p,c,best,score);
    }
    printf("part %u: %lu top-32, %lu rescore, %lu path comparisons, %u successors: identical\n",part,tops,rescores,selects,seenIds);
    return 0;
}
