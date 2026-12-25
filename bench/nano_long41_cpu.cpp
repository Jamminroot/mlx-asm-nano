// CPU execution of long_prep and long_top on the fiber emulator against
// index_weights, index_score and index_top. The matmul of long_dot has no CPU
// form: its scores are replaced by the exact ones, moved by up to the bound
// that long_prep gives, also in the worst direction (selected ones down, the
// rest up). Built by nano_long41.sh. argv: seed
#include "emulator.h"
#undef CHECK
#define CHECK(ok,...) do{ if(!(ok)){ fprintf(stderr,"nano_long41: " __VA_ARGS__);fputc('\n',stderr);exit(1); } }while(0)
#include <algorithm>
#include <float.h>
static uint min(uint a,uint b){ return a<b?a:b; }
static float min(float a,float b){ return a<b?a:b; }
static float max(float a,float b){ return a>b?a:b; }
static float clamp(float v,float a,float b){ return min(max(v,a),b); }
static float rsqrt(float v){ return 1/sqrtf(v); }
static float4 abs(float4 v){ return vabsq_f32(v); }
static uint popcount(uint v){ return __builtin_popcount(v); }
static float simd_max(float x){ Slot *s=meet('M',float4(x),0);float r=s[0].f.x;for(int i=1;i<32;i++) r=max(r,s[i].f.x);return r; }
static float simd_min(float x){ Slot *s=meet('m',float4(x),0);float r=s[0].f.x;for(int i=1;i<32;i++) r=min(r,s[i].f.x);return r; }
static uint simd_prefix_exclusive_sum(uint x){ Slot *s=meet('p',float4(0),x);uint r=0;for(int i=0;i<self->c.l;i++) r+=s[i].u;return r; }
static uint simd_max(uint x){ Slot *s=meet('U',float4(0),x);uint r=0;for(int i=0;i<32;i++) r=s[i].u>r?s[i].u:r;return r; }
static uint2 simd_prefix_exclusive_sum(uint2 x){
    CHECK(x.x<65536 && x.y<65536,"prefix operand");
    uint v=simd_prefix_exclusive_sum(x.x|x.y<<16);
    return {v&65535,v>>16};
}
struct atomic_uint { uint v; };
enum { memory_order_relaxed };
static void atomic_store_explicit(atomic_uint *a,uint v,int){ a->v=v; }
static uint atomic_load_explicit(atomic_uint *a,int){ return a->v; }
static uint atomic_fetch_add_explicit(atomic_uint *a,uint v,int){ uint o=a->v;a->v+=v;return o; }
static uint atomic_fetch_or_explicit(atomic_uint *a,uint v,int){ uint o=a->v;a->v|=v;return o; }
namespace mem_flags { constexpr int mem_device=0; }
#define MAX_BATCH 2
#define kernel static
#define device
#define constant const
#define threadgroup static
#define LANE ushort l
#define GRID uint2 grid
#define F float *
#define R const float *
#define float2(...) Make<float2,float,2>::make(__VA_ARGS__)
#define float4(...) Make<float4,float,4>::make(__VA_ARGS__)
#define half4(...) Make<half4,half,4>::make(__VA_ARGS__)
#define uint2(...) Make<uint2,uint,2>::make(__VA_ARGS__)
#include "kernels.h"
#undef uint2
#undef float4
template<class T> static T *guarded(size_t n){ // ends at an inaccessible page
    size_t page=getpagesize(),size=(n*sizeof(T)+page-1)/page*page;
    char *p=(char *)mmap(NULL,size+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    CHECK(p!=MAP_FAILED && !mprotect(p+size,page,PROT_NONE),"mmap");
    return (T *)(p+size-n*sizeof(T));
}
static float uniform(){ return (int)(rnd(1<<24)-(1<<23))*0x1p-23f; }
enum { PLAIN,REPEAT,ZEROS,NOQUERY,NEGATIVE,OUTLIER,BADWEIGHT,HUGE_,TINY,EQUAL,ONEHEAD,FAINT,VAST,KINDS };
static const char *names[]={"plain","repeat","zeros","no query","negative","outlier","bad weight","huge","tiny","equal","one head","faint","vast"};
int main(int argc,char **argv){
    int seed=argc>1?atoi(argv[1]):1;rng^=seed*0x9e3779b97f4a7c15ULL;for(int i=0;i<20;i++) rnd(2);
    stacks=(char *)mmap(NULL,1024*STACK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    order=seed%4;
    // Two rows; the second is the one looked at, so row offsets matter.
    float4 *x=guarded<float4>(2*768),*mix=guarded<float4>(4*768),*q=guarded<float4>(2*128);
    half4 *split=guarded<half4>(2*LONG_LOW),*keys=guarded<half4>(65536*32);
    LongRow *rows=guarded<LongRow>(2);
    float *y=guarded<float>(8),*y2=guarded<float>(8);
    uint *exact=guarded<uint>(2*65536),*want=guarded<uint>(2*2048),*got=guarded<uint>(2*2048);
    float *approx=guarded<float>(2*65536);
    uint2 p[MAX_BATCH+1]={};
    atomic_uint *stats=guarded<atomic_uint>(4);
    uint total=0,back=0;uint64_t open=0;double worst=0;
    for(int kind=0;kind<KINDS;kind++){
        const uint n=kind==PLAIN && seed%2?65536-seed%3:(uint[]){2049,2050,2081,4099,6000,2048,3000+rnd(9000)}[(seed+kind)%7];
        memset(stats,0,16);
        for(int i=0;i<4*768;i++) for(int k=0;k<4;k++) mix[i][k]=uniform();
        for(int i=0;i<2*768;i++) for(int k=0;k<4;k++) x[i][k]=uniform();
        const float scale=kind==HUGE_?1e6f:kind==TINY?1e-9f:1;
        for(int i=0;i<2*128;i++) for(int k=0;k<4;k++) q[i][k]=kind==NOQUERY?0:uniform()*scale;
        if(kind==ONEHEAD) for(int i=0;i<32;i++) q[128+64+i]*=1e33f; // out of range for the split
        // Weights at the ends of the FP32 range, over ordinary queries.
        if(kind==FAINT || kind==VAST) for(int i=0;i<768;i++) x[768+i]*=kind==FAINT?0x1p-105f:0x1p96f;
        float bound=0;
        const uint period=1+rnd(40);
        for(uint j=0;j<n;j++){
            float s=0;
            for(int i=0;i<32;i++) for(int k=0;k<4;k++){
                half v=kind==REPEAT && j>=period?keys[(j-period)*32+i][k]:kind==ZEROS && rnd(1)==0 && j%3?0:(half)uniform();
                if(kind==OUTLIER && j==77) v=(half)(60*q[128+i][k]);
                if(kind==EQUAL) v=(half).5;
                keys[j*32+i][k]=v;s+=(float)v*v;
            }
            bound=max(bound,sqrtf(s));
        }
        bound*=1.0001f;
        p[0]={0,5};p[1]={0,n-1};p[MAX_BATCH]={2,0};
        if(kind==NEGATIVE) for(int i=0;i<768;i++) x[768+i]=-mix[i]-mix[768+i]*.5f; // head weights below zero
        if(kind==BADWEIGHT) x[768+5][1]=seed%2?NAN:1e38f*4;
        for(uint row=0;row<2;row++){
            dispatch(128,128,[]{},[&](const Ctx &c){ index_weights(x,mix,y,uint2{c.pos,row},c.l); });
            dispatch(128,128,[]{},[&](const Ctx &c){ long_prep(x,mix,y2,q,split,rows,bound,uint2{0,row},c.sg,c.l); });
        }
        CHECK(!memcmp(y,y2,32),"%s: weights",names[kind]);
        if(!rows[1].bad) for(int h=0;h<4;h++) for(int i=0;i<32;i++) for(int k=0;k<4;k++){ // hi+lo is the query to 2^-12
            float s=y[4+h]?exp2f(roundf(log2f(rows[1].weight[h]/y[4+h]))):0; // a power of two
            double v=(double)split[128+h*32+i][k]+split[LONG_LOW+128+h*32+i][k],q0=q[128+h*32+i][k];
            CHECK(!s || fabs(v*s-q0)<=s*0x1p-12,"%s: split %g of %g",names[kind],v*s,q0);
        }
        CHECK(rows[1].bad==(kind==BADWEIGHT || kind==ONEHEAD || kind==FAINT || kind==VAST),"%s: bad %u",names[kind],rows[1].bad);
        const uint2 at{0,1};(void)at;
        dispatch((n+3)/4*128,128,[]{},[&](const Ctx &c){ index_score(q,keys,y,exact,p,uint2{c.pos,1},c.l); });
        memset(want,0xff,2*2048*4);
        dispatch(256,256,[]{},[&](const Ctx &c){ index_top(exact,want,p,uint2{c.pos,1}); });
        std::vector<uint> rank(n);
        for(uint j=0;j<n;j++) rank[j]=j;
        const uint *e=exact+65536;
        if(n>2048) std::nth_element(rank.begin(),rank.begin()+2047,rank.end(),[&](uint a,uint b){ return e[a]!=e[b]?e[a]>e[b]:a<b; });
        std::vector<char> in(n);
        for(uint i=0;i<2048 && i<n;i++) in[rank[i]]=1;
        // Heads that all miss score exactly zero. A cut among those has to fall back.
        const bool tied=n>2048 && std::count(e,e+n,e[rank[2047]])>256;
        for(int mode=0;mode<6;mode++){ // then one NaN, one infinity // exact, random, worst, worst with the largest shift for all
            const float E=rows[1].error;
            for(uint j=0;j<65536;j++) approx[65536+j]=NAN; // unread past n
            for(uint j=0;j<n;j++){
                uint v=e[j];v^=(v>>31)?0x80000000u:0xffffffffu;
                float s=as_type<float>(v),d=mode==0?0:mode==1?uniform()*E:mode==2?(in[j]?-1:1)*E*(rnd(3)?1:.5f):(rnd(2)?1:-1)*E;
                if(rows[1].bad) s=uniform(),d=0; // such scores mean nothing
                approx[65536+j]=s+d*.999f;
            }
            if(mode>3) approx[65536+rnd(n)]=mode==4?NAN:INFINITY;
            memset(got,0xff,2*2048*4);
            const uint before=stats[2].v,opened=stats[1].v;
            dispatch(512,256,[]{},[&](const Ctx &c){ long_top(approx,got,p,q,keys,y,rows,stats,uint2{0,c.group},c.pos%256,c.l); });
            for(uint i=0;i<2*2048;i++) CHECK(got[i]==want[i],"%s, n %u, mode %d: place %u: %u, not %u (fallback %u)",names[kind],n,mode,i,got[i],want[i],stats[2].v-before);
            const bool fell=stats[2].v>before;
            if(n>2048){
                CHECK(mode<4 || fell,"odd score, mode %d: no fallback",mode);
                CHECK(!fell || kind!=PLAIN || tied || mode>3,"plain, n %u, mode %d: fell back with %u open",n,mode,stats[1].v-opened);
                CHECK(fell || (kind!=NOQUERY && kind!=BADWEIGHT && kind!=EQUAL && kind!=ONEHEAD && kind!=FAINT && kind!=VAST),"%s must fall back",names[kind]);
                total++;back+=fell;if(!fell){ open+=stats[1].v-opened;worst=std::max(worst,(double)(stats[1].v-opened)); }
            }else CHECK(!stats[0].v,"dense row counted");
        }
    }
    { // The margin has to be 2E: the best open position is E too low, the cut E too high.
        // Bins are one unit of 2^-10 wide. Position 9 wins by half a unit over 10.
        enum { N=3000 };const float unit=0x1p-10f,E=3*unit;
        memset(q,0,2*128*sizeof *q);memset(keys,0,N*32*sizeof *keys);memset(y,0,32);
        q[128][0]=1;y[4]=1;p[1]={0,N-1};
        for(uint j=0;j<N;j++) keys[j*32][0]=(half)((j==9?500.75f:j==10?500.25f:j==11?1023:j>=100 && j<2146?900:1)*unit);
        keys[12*32][0]=0;
        dispatch((N+3)/4*128,128,[]{},[&](const Ctx &c){ index_score(q,keys,y,exact,p,uint2{c.pos,1},c.l); });
        memset(want,0xff,2*2048*4);
        dispatch(256,256,[]{},[&](const Ctx &c){ index_top(exact,want,p,uint2{c.pos,1}); });
        CHECK(want[2048]==9 && want[2049]==11,"margin case");
        for(uint j=0;j<N;j++) approx[65536+j]=(float)keys[j*32][0]+(j==9?-E:j==10?E:0);
        rows[1]=LongRow{float4{1,0,0,0},E,0,{}};
        memset(got,0xff,2*2048*4);memset(stats,0,16);
        dispatch(512,256,[]{},[&](const Ctx &c){ long_top(approx,got,p,q,keys,y,rows,stats,uint2{0,c.group},c.pos%256,c.l); });
        CHECK(!stats[2].v && !memcmp(want,got,2*2048*4),"margin case: %u, not 9 (fallback %u)",got[2048],stats[2].v);
        // Bounds and scores no arithmetic can hold: straight to the old way.
        const float odd[][3]={{2e38f,1,0},{INFINITY,1,0},{.25e38f,1.5e38f,0},{1e-39f,1,0x1p-110f}};
        for(auto &o:odd){
            for(uint j=0;j<N;j++) approx[65536+j]=o[2]?(float)j/(float)N*o[2]:j%2?o[1]:-o[1];
            rows[1].error=o[0];memset(got,0xff,2*2048*4);memset(stats,0,16);
            dispatch(512,256,[]{},[&](const Ctx &c){ long_top(approx,got,p,q,keys,y,rows,stats,uint2{0,c.group},c.pos%256,c.l); });
            CHECK(stats[2].v==1 && !stats[1].v && !memcmp(want,got,2*2048*4),"bound %g over %g: %u open, %u fallbacks",o[0],o[1],stats[1].v,stats[2].v);
        }
    }
    printf("seed %d: %u selections equal, %u the old way, open positions %.1f on average, %.0f at most\n",seed,total,back,total>back?(double)open/(total-back):0,worst);
}
