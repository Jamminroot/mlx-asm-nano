// CPU execution of the Metal sources: packers and dense decode kernels of
// nano_opt_dense.metal against bf_mv/bf_verify, packed_* and esc12_* on
// synthetic matrices, or on rows of real tensors listed in a file. Uses the
// fiber emulator of nano_opt_down_cpu.cpp (emulator.h, cut by the script).
#include "emulator.h"
#include <fcntl.h>
static ushort min(ushort a,ushort b){ return a<b?a:b; }
static ushort max(ushort a,ushort b){ return a>b?a:b; }
static ushort4 min(ushort4 a,ushort4 b){ return vmin_u16(a,b); }
static ushort simd_min(ushort x){ Slot *s=meet('m',float4(0),x);ushort r=65535;for(int i=0;i<32;i++) r=min(r,(ushort)s[i].u);return r; }
static ushort simd_max(ushort x){ Slot *s=meet('M',float4(0),x);ushort r=0;for(int i=0;i<32;i++) r=max(r,(ushort)s[i].u);return r; }
typedef signed char schar;typedef schar char4 __attribute__((ext_vector_type(4)));typedef short short4 __attribute__((ext_vector_type(4)));
#define kernel static
#define device
#define constant const
#define thread
#define uint2(...) Make<uint2,uint,2>::make(__VA_ARGS__)
#define uint4(...) Make<uint4,uint,4>::make(__VA_ARGS__)
#define ushort4(...) Make<ushort4,ushort,4>::make(__VA_ARGS__)
#define short4(...) Make<short4,short,4>::make(__VA_ARGS__)
#define uchar4(...) Make<uchar4,uchar,4>::make(__VA_ARGS__)
#define FOR_UNROLL(x) for(x)
#define ID uint i
#define LANE ushort l
#define F float *
#include "kernels.h"
template<class T> static T *guarded(size_t n){ // ends at an inaccessible page
    size_t page=getpagesize(),size=(n*sizeof(T)+page-1)/page*page;
    char *p=(char *)mmap(NULL,size+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    CHECK(p!=MAP_FAILED && !mprotect(p+size,page,PROT_NONE),"mmap");
    return (T *)(p+size-n*sizeof(T));
}
template<class T> static void release(T *p,size_t n){
    size_t page=getpagesize(),size=(n*sizeof(T)+page-1)/page*page;munmap((char *)p+n*sizeof(T)-size,size+page);
}
static unsigned long long outputs,weightsSeen,fallback;
static void matrix(const ushort *src,uint k,uint n,const char *name){
    const size_t size=(size_t)k*n;
    const uint Y=n+3,cfg[3]={k,n,Y};
    ushort4 *w=guarded<ushort4>(size/4);memcpy(w,src,size*2);
    float4 *x=guarded<float4>(k);
    for(uint i=0;i<4*k;i++) ((float *)x)[i]=((int)rnd(65536)-32768)*0x1p-15f*(rnd(8)?1.f:30.f);
    auto none=[]{};
    uchar *col=guarded<uchar>(k); // base of a 15-exponent window, as esc12_columns
    for(uint j=0;j<k;j++){
        uint hist[256]={},best=0,peak=0;
        for(uint r=0;r<n;r++) hist[(src[(size_t)r*k+j]>>7)&255]++;
        for(uint s=0;s<242;s++){ uint t=0;for(uint e=s;e<s+15;e++) t+=hist[e];if(t>peak){peak=t;best=s;} }
        col[j]=best;
    }
    uint *lo[4],*lo0=guarded<uint>(size/4);ushort *hi[4],*hi0=guarded<ushort>(size/4);
    uchar *base[4],*base0=guarded<uchar>(size/128);
    dispatch(size/4,128,none,[&](const Ctx &c){ pack_bf(w,lo0,hi0,base0,c.pos,c.l); });
    for(int f=0;f<4;f++){ // tile flat, tile quad, escape flat, escape quad
        lo[f]=guarded<uint>(size/4);hi[f]=guarded<ushort>(size/4);
        base[f]=f<2?guarded<uchar>(size/128):col;
        memset(lo[f],0x5a,size);memset(hi[f],0x5a,size/2);
        dispatch(size/4,128,none,[&](const Ctx &c){
            f==0?od_pack<OD_TILE,false>(cfg,w,lo[f],hi[f],base[f],c.pos,c.l):f==1?od_pack<OD_TILE,true>(cfg,w,lo[f],hi[f],base[f],c.pos,c.l):
            f==2?od_pack<OD_ESC,false>(cfg,w,lo[f],hi[f],base[f],c.pos,c.l):od_pack<OD_ESC,true>(cfg,w,lo[f],hi[f],base[f],c.pos,c.l); });
    }
    CHECK(!memcmp(lo[0],lo0,size) && !memcmp(base[0],base0,size/128),"%s: flat tile planes",name);
    for(size_t t=0;t<size/128;t++) if(base0[t]!=255) CHECK(!memcmp(hi[0]+t*32,hi0+t*32,64),"%s: flat tile exponents",name);else fallback++;
    dispatch(size/4,128,none,[&](const Ctx &c){ esc12_pack(cfg,w,lo0,hi0,(uchar4 *)col,c.pos); });
    CHECK(!memcmp(lo[2],lo0,size) && !memcmp(hi[2],hi0,size/2),"%s: flat escape planes",name);
    weightsSeen+=size;
    for(uint N=1;N<=4;N+=3){
        float *want=guarded<float>(N*Y),*got=guarded<float>(N*Y);
        for(order=0;order<4;order+=3){
            memset(want,0xa5,N*Y*4);
            dispatch(n*32,128,none,[&](const Ctx &c){ N==1?dense<1>(cfg,w,x,want,c.pos/32,c.l):dense<4>(cfg,w,x,want,c.pos/32,c.l); });
#define RUN(label,threads,group,one,four) memset(got,0xa5,N*Y*4); \
            dispatch(threads,group,none,[&](const Ctx &c){ if(N==1) one;else four; }); \
            CHECK(!memcmp(want,got,N*Y*4),"%s: " label " differs, N=%u",name,N);outputs+=N*n;
            RUN("packed",n*32,128,packed_dense<1>(cfg,w,x,got,lo[0],hi[0],base[0],c.pos,c.l),packed_dense<4>(cfg,w,x,got,lo[0],hi[0],base[0],c.pos,c.l))
            RUN("esc12",n*16,128,esc12<1>(cfg,w,x,got,lo[2],hi[2],(uchar4 *)col,c.pos,c.l),esc12<4>(cfg,w,x,got,lo[2],hi[2],(uchar4 *)col,c.pos,c.l))
#define OD(label,f,P,Q,Rows) RUN(label,n/Rows*32,128/Rows,(od_dense<P,Q,Rows,1>(cfg,w,x,got,lo[f],hi[f],base[f],c.pos,c.l)),(od_dense<P,Q,Rows,4>(cfg,w,x,got,lo[f],hi[f],base[f],c.pos,c.l)))
            OD("tile mode 1",0,OD_TILE,false,2) OD("tile mode 2",0,OD_TILE,false,4) OD("tile mode 3",1,OD_TILE,true,4)
            OD("escape mode 1",2,OD_ESC,false,2) OD("escape mode 2",2,OD_ESC,false,4) OD("escape mode 3",3,OD_ESC,true,4)
        }
        release(want,N*Y);release(got,N*Y);
    }
    for(int f=0;f<4;f++){ release(lo[f],size/4);release(hi[f],size/4);if(f<2) release(base[f],size/128); }
    release(lo0,size/4);release(hi0,size/4);release(base0,size/128);release(col,k);release(w,size/4);release(x,k);
}
int main(int argc,char **argv){
    stacks=(char *)mmap(NULL,1024*STACK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if(argc==4){ // list part parts: path offset k n
        FILE *f=fopen(argv[1],"r");CHECK(f,"list");
        char path[1024];unsigned long long off;uint k,n,count=0,used=0;
        while(fscanf(f,"%1023s %llu %u %u",path,&off,&k,&n)==4){
            if(count++%atoi(argv[3])!=(uint)atoi(argv[2])) continue;
            const uint rows=8;
            std::vector<ushort> w(rows*k);
            int fd=open(path,O_RDONLY);
            size_t at=off+(size_t)(rnd(n/rows))*rows*k*2;
            CHECK(fd>=0 && pread(fd,w.data(),w.size()*2,at)==(ssize_t)w.size()*2,"read");close(fd);
            matrix(w.data(),k,rows,"real");used++;
        }
        CHECK(used,"empty list");
        printf("real tensors, part %s: %u matrices, %llu outputs bit-identical, %llu fallback tiles\n",argv[2],used,outputs,fallback);
        return 0;
    }
    rng^=(argc>1?atoi(argv[1]):1)*0x9e3779b97f4a7c15ULL;
    const uint ks[]={128,768,1536,3072},ns[]={8,24,40};
    for(uint k:ks) for(uint n:ns) for(int kind=0;kind<3;kind++){
        std::vector<ushort> w(k*n);
        for(uint i=0;i<k*n;i++){
            uint r=rnd(1u<<20),e=120-__builtin_ctz(r|1<<18);
            if(kind==1 && i/128%3==1 && !rnd(60)) e=60+rnd(40);  // outlier tiles
            if(kind==1 && i%k%7==3) e-=30;                       // near-dead columns
            if(kind==2 && !rnd(300)) e=(uint[]){0,1,254,200}[rnd(4)];
            w[i]=(rnd(65536)&0x807f)|(e<<7);
        }
        matrix(w.data(),k,n,"synthetic");
    }
    printf("seed %s: %llu weights, %llu fallback tiles, %llu outputs bit-identical\n",argc>1?argv[1]:"1",weightsSeen,fallback,outputs);
}
