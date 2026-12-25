// Independent CPU audit & negative test suite for bench/nano_long41.metal
// against index_weights, index_score, index_top in src/metal/nano.metal.
//
// Unlike nano_long41_cpu.cpp, this harness:
//  1) Simulates long_dot directly (exact 4x32 K-tile FP16xFP16->FP32 matmul +
//     dot(max(v,0), rows[row].weight), including width not a multiple of 8);
//  2) Uses IEEE fminf/fmaxf matching Metal's min/max/simd_min/simd_max NaN semantics;
//  3) Tests both strict IEEE 754 and hardware ARM64 FTZ (FE_DFL_DISABLE_DENORMS_ENV);
//  4) Covers cutoff boundaries (+/-1.0*E, bin edges, bin==0/1023, maybe==1024/1025,
//     fast-math FMA reassociation), equal keys & adversarial perturbed ties,
//     nearly-equal weights/scores & cancellation, and real negative repros D1..D6.
//
// Built and invoked by bench/nano_longcheck41.sh in a private copy (CPU-only).
#include "emulator.h"
#undef CHECK
#define CHECK(ok,...) do{ if(!(ok)){ fprintf(stderr,"nano_longcheck41 FAIL: " __VA_ARGS__);fputc('\n',stderr);return false; } }while(0)
#include <algorithm>
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static uint min(uint a,uint b){ return a<b?a:b; }
static float min(float a,float b){ return fminf(a,b); }
static float max(float a,float b){ return fmaxf(a,b); }
static float clamp(float v,float a,float b){ return min(max(v,a),b); }
static float rsqrt(float v){ return 1.f/sqrtf(v); }
static float4 abs(float4 v){ return vabsq_f32(v); }
static uint popcount(uint v){ return __builtin_popcount(v); }
static float simd_max(float x){ Slot *s=meet('M',float4(x),0);float r=s[0].f.x;for(int i=1;i<32;i++) r=fmaxf(r,s[i].f.x);return r; }
static uint simd_max(uint x){ Slot *s=meet('X',float4(0),x);uint r=s[0].u;for(int i=1;i<32;i++) if(s[i].u>r) r=s[i].u;return r; }
static float simd_min(float x){ Slot *s=meet('m',float4(x),0);float r=s[0].f.x;for(int i=1;i<32;i++) r=fminf(r,s[i].f.x);return r; }
static uint simd_prefix_exclusive_sum(uint x){ Slot *s=meet('p',float4(0),x);uint r=0;for(int i=0;i<self->c.l;i++) r+=s[i].u;return r; }
static uint2 simd_prefix_exclusive_sum(uint2 x){
    if(!(x.x<65536 && x.y<65536)){ fprintf(stderr,"prefix operand overflow\n"); exit(2); }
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

#define MAX_BATCH 18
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

// Track whether long_bin ever received non-finite inputs during a long_top run
// (relevant because Metal default fast-math treats Inf/NaN in clamp as UB).
static uint g_long_bin_nonfinite = 0;

template<class T> static T *guarded(size_t n){
    size_t page=getpagesize(),size=(n*sizeof(T)+page-1)/page*page;
    char *p=(char *)mmap(NULL,size+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if(p==MAP_FAILED || mprotect(p+size,page,PROT_NONE)!=0){ perror("mmap"); exit(2); }
    return (T *)(p+size-n*sizeof(T));
}

struct ScopedFtz {
    fenv_t saved;
    bool active;
    explicit ScopedFtz(bool enable) : active(enable) {
        if(active){ fegetenv(&saved); fesetenv(FE_DFL_DISABLE_DENORMS_ENV); }
    }
    ~ScopedFtz(){ if(active) fesetenv(&saved); }
};

static float uniform_f(){ return (int)(rnd(1u<<24)-(1u<<23))*0x1p-23f; }
static float sortableToFloat(uint v){
    v ^= (v>>31)?0x80000000u:0xffffffffu;
    float f; memcpy(&f,&v,4); return f;
}
static uint floatToSortable(float s){
    uint bits=as_type<uint>(s);
    return bits^((bits>>31)?0xffffffffu:0x80000000u);
}

// Faithful CPU simulation of long_dot (bench/nano_long41.metal:60-87):
// 4 K-tiles of 32 (hi then lo), 8 rows x 32 keys per SIMD group,
// scores[(row+t)*65536 + first + l] = dot(max(v, 0), rows[row+t].weight).
static void sim_long_dot(const half *split,const half *keys,const LongRow *rows,
                         float *scores,const uint2 *p,bool flushHalfSubnormals=false){
    const uint width=p[MAX_BATCH].x;
    if(!width) return;
    const uint lastKey=p[width-1].y;
    const uint gxCount=65536/64; // CTX/64 = 1024
    const uint gyCount=(width+15)/16;
    auto h2f=[&](half h)->float{
        float f=(float)h;
        if(flushHalfSubnormals && fabsf(f)<0x1p-14f) return 0.f;
        return f;
    };
    for(uint gy=0;gy<gyCount;gy++){
        for(uint sg=0;sg<4;sg++){
            const uint row=(gy*2+sg/2)*8;
            if(row>=width) continue;
            for(uint gx=0;gx<gxCount;gx++){
                const uint first=(gx*2+(sg&1))*32;
                if(first>lastKey) continue;
                const half *hi=split+row*512;
                const half *lo=hi+LONG_LOW*4;
                for(uint t=0;t<8;t++){
                    if(row+t>=MAX_BATCH) break;
                    const uint r=row+t;
                    float4 w=rows[r].weight;
                    for(uint l=0;l<32;l++){
                        const uint kj=first+l;
                        float4 acc={0.f,0.f,0.f,0.f};
                        for(uint h=0;h<4;h++){
                            float sum=0.f;
                            const half *ah=hi+(t*4+h)*128;
                            const half *bh=lo+(t*4+h)*128;
                            const half *kh=keys+kj*128;
                            for(uint k0=0;k0<128;k0+=32){
                                for(uint dk=0;dk<32;dk++) sum+=h2f(ah[k0+dk])*h2f(kh[k0+dk]);
                                for(uint dk=0;dk<32;dk++) sum+=h2f(bh[k0+dk])*h2f(kh[k0+dk]);
                            }
                            acc[h]=sum;
                        }
                        bool odd = !long_finite(acc.x) || !long_finite(acc.y) || !long_finite(acc.z) || !long_finite(acc.w);
                        if(odd){
                            scores[r*65536+kj]=as_type<float>(0x7f800000u);
                        } else {
                            float4 pos={fmaxf(acc.x,0.f),fmaxf(acc.y,0.f),fmaxf(acc.z,0.f),fmaxf(acc.w,0.f)};
                            scores[r*65536+kj]=pos.x*w.x+pos.y*w.y+pos.z*w.z+pos.w*w.w;
                        }
                    }
                }
            }
        }
    }
}

// Buffers reused across tests (all guarded at end).
struct Harness {
    float4 *x,*mix,*q;
    half4 *split,*keys;
    LongRow *rows;
    float *y,*y2,*approx;
    uint *exact,*want,*got;
    atomic_uint *stats;
    uint2 p[MAX_BATCH+1];

    Harness(){
        x=guarded<float4>(MAX_BATCH*768);
        mix=guarded<float4>(4*768);
        q=guarded<float4>(MAX_BATCH*128);
        split=guarded<half4>(2*LONG_LOW);
        keys=guarded<half4>(65536*32);
        rows=guarded<LongRow>(MAX_BATCH);
        y=guarded<float>(MAX_BATCH*4);
        y2=guarded<float>(MAX_BATCH*4);
        exact=guarded<uint>(MAX_BATCH*65536);
        want=guarded<uint>(MAX_BATCH*2048);
        got=guarded<uint>(MAX_BATCH*2048);
        approx=guarded<float>(MAX_BATCH*65536);
        stats=guarded<atomic_uint>(4);
    }

    // Set x[row] and mix[0..3] so index_weights/long_prep yield exact target weights w[0..3].
    void setExactWeights(uint row,const float w[4]){
        memset(x+row*768,0,768*sizeof(float4));
        memset(mix,0,4*768*sizeof(float4));
        const float invRsqrt=sqrtf(512.f);
        for(uint h=0;h<4;h++){
            x[row*768+h]=Make<float4,float,4>::make(1.f,0.f,0.f,0.f);
            mix[h*768+h]=Make<float4,float,4>::make(w[h]*invRsqrt,0.f,0.f,0.f);
        }
    }

    float computeKeyBound(uint n,float margin=1.002f){
        double top=0;
        for(uint j=0;j<n;j++){
            double s=0;
            for(uint i=0;i<32;i++) for(int k=0;k<4;k++){
                double v=(double)(float)keys[j*32+i][k];
                if(isfinite(v)) s+=v*v;
            }
            if(s>top) top=s;
        }
        return (float)(sqrt(top)*margin);
    }

    void runRef(uint row,uint n){
        dispatch((n+3)/4*128,128,[]{},[&](const Ctx &c){
            index_score(q,keys,y,exact,p,Make<uint2,uint,2>::make(c.pos,row),c.l);
        });
        memset(want+row*2048,0xff,2048*4);
        dispatch(256,256,[]{},[&](const Ctx &c){
            index_top(exact,want,p,Make<uint2,uint,2>::make(c.pos,row));
        });
    }

    void runPrep(uint row,float bound){
        dispatch(128,128,[]{},[&](const Ctx &c){
            index_weights(x,mix,y,Make<uint2,uint,2>::make(c.pos,row),c.l);
        });
        dispatch(128,128,[]{},[&](const Ctx &c){
            long_prep(x,mix,y2,q,split,rows,bound,Make<uint2,uint,2>::make(0u,row),c.sg,c.l);
        });
    }

    void runLongTop(uint width){
        memset(stats,0,16);
        memset(got,0xff,width*2048*4);
        dispatch(width*256,256,[]{},[&](const Ctx &c){
            long_top(approx,got,p,q,keys,y2,rows,stats,Make<uint2,uint,2>::make(0u,c.group),c.pos%256,c.l);
        });
    }

    int countDiffs(uint row,uint *firstPlace=nullptr,uint *wantVal=nullptr,uint *gotVal=nullptr){
        int d=0;
        for(uint i=0;i<2048;i++){
            if(want[row*2048+i]!=got[row*2048+i]){
                if(!d && firstPlace){ *firstPlace=i; *wantVal=want[row*2048+i]; *gotVal=got[row*2048+i]; }
                d++;
            }
        }
        return d;
    }
};

// Reference independent exact top-2048 from sortable uint scores.
static void cpuExactTop(const uint *scores,uint n,uint *out){
    if(n<=2048){ memset(out,0xff,2048*4); return; }
    std::vector<uint> idx(n);
    for(uint j=0;j<n;j++) idx[j]=j;
    std::nth_element(idx.begin(),idx.begin()+2047,idx.end(),[&](uint a,uint b){
        return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;
    });
    idx.resize(2048);
    std::sort(idx.begin(),idx.end());
    memcpy(out,idx.data(),2048*4);
}

// ============================================================================
// SUITE A: Cutoff boundaries (границы отсева)
// ============================================================================
static bool suiteA(Harness &H){
    printf("[Suite A] Cutoff boundaries...\n");
    const uint row=1;
    // Helper: synthesize exact scores s[0..n-1] directly into keys (single head q[0]=1, w[0]=1)
    // so long_exact(keys, q, weights) equals s[j] exactly when s[j] is a positive half-representable value!
    auto setupDirect = [&](uint n,const std::vector<float> &s,const std::vector<float> &a,float rowErr){
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={1.f,0.f,0.f,0.f};
        H.setExactWeights(0,w);
        H.setExactWeights(1,w);
        memset(H.q,0,2*128*sizeof(float4));
        H.q[row*128+0]=Make<float4,float,4>::make(1.f,0.f,0.f,0.f);
        memset(H.keys,0,n*32*sizeof(half4));
        for(uint j=0;j<n;j++){
            H.keys[j*32+0]=Make<half4,half,4>::make((half)s[j],(half)0,(half)0,(half)0);
        }
        H.runPrep(0,100.f);
        H.runPrep(1,100.f);
        H.rows[1].error=rowErr;
        H.rows[1].bad=0;
        H.runRef(1,n);
        for(uint j=0;j<65536;j++) H.approx[row*65536+j]=NAN;
        for(uint j=0;j<n;j++) H.approx[row*65536+j]=a[j];
        H.runLongTop(2);
    };

    // A1: Exact +/-1.0*E worst-case boundary right across bin edges (bin-1, bin, bin+1).
    {
        const uint n=4096;
        // low=0, high=1023 -> scale=1.0, bin b = [b, b+1)
        const float E=0.25f;
        std::vector<float> s(n, 10.f), a(n, 10.f);
        s[0]=0.f; a[0]=0.f;
        s[1]=1023.f; a[1]=1023.f;
        // 2040 strong items at 500
        for(uint j=2;j<2042;j++){ s[j]=500.f; a[j]=500.f; }
        // 6 items right at top of bin 100 (100.5 -> exact 100.5), 1 item (rank 2048) at 100.5 exact
        // Perturb: put rank-2049 exact=100.5 (higher exact! 100.75) DOWN by -E into bin 100/99,
        // and put rank-2048 exact=100.25 UP by +E into bin 101!
        for(uint j=2042;j<2048;j++){ s[j]=100.5f; a[j]=100.5f; }
        // Key 2048: exact=100.75 (MUST BE IN!), approx=100.75 - E = 100.50 (bin 100)
        s[2048]=100.75f; a[2048]=100.75f - E;
        // Key 2049: exact=100.25 (MUST BE OUT!), approx=100.25 + E = 100.50 (bin 100)
        s[2049]=100.25f; a[2049]=100.25f + E;
        // Key 2050: exact=100.625 (MUST BE IN!), approx=100.625 - E = 100.375
        s[2050]=100.625f; a[2050]=100.625f - E;
        // Key 2051: exact=100.375 (MUST BE OUT!), approx=100.375 + E = 100.625
        s[2051]=100.375f; a[2051]=100.375f + E;
        // Key 2052: exact=100.50 (lower exact than 100.75), push UP to 100.50 + E = 100.75 (near top of bin 100)
        // Key 2053: exact=100.75, push DOWN to 100.75 - E = 100.50
        s[2052]=100.50f; a[2052]=100.50f + E;
        // Key 2054: exact=101.0f (MUST BE IN!), approx=101.0f - E = 100.75 -> wait, test bin+1 edge!
        // Put key 2054 exact=100.625 (OUT vs 100.75), approx=100.625 + E = 100.875;
        // Put key 2055 exact=100.875 (IN!), approx=100.875 - E = 100.625;
        // Put key 2056 exact=100.75 (OUT vs 101.0), approx=100.75 + E = 101.0 (bin 101!!);
        // Put key 2057 exact=101.0 (IN!), approx=101.0 - E = 100.75 (bin 100).
        // With a* in bin 100 (~100.625), key 2056 has a=101.0 -> a-2E = 100.5 (bin 100, NOT > 100, so NOT falsely marked in!)
        s[2054]=100.75f; a[2054]=100.75f + E; // 101.0 (bin 101)
        s[2055]=101.0f;  a[2055]=101.0f  - E; // 100.75 (bin 100)
        // Put key 2056 exact=100.875 (IN), approx=100.875 - E = 100.625
        // Also test bin-1 edge: exact=100.25 (pushed DOWN to 100.0 - 0.125 = 99.875, bin 99!)
        // while a* = 100.5 -> bin 100, 99.875 + 2E = 100.375 (bin 100 >= 100, so enters open!)
        // Also test exact 2*E vs 1*E necessity across bin boundary:
        //   Put a* in bin 100 at 100.125 (pushed UP by +E from exact 99.875),
        //   and a true winner j=2058 with exact 100.0 (MUST BEAT 99.875!) pushed DOWN by -E to 99.75 (bin 99!).
        //   With 2*E = 0.50: 99.75 + 0.50 = 100.25 (bin 100 >= 100 -> kept in open -> WINS!).
        //   With 1*E = 0.25 (mutant M1): 99.75 + 0.25 = 100.0 (use 99.70 so 99.70+0.25=99.95 < 100 -> DROPPED!).
        s[2056]=100.125f; a[2056]=100.125f - E; // 99.875 (bin 99)
        s[2057]=100.5f;   a[2057]=100.5f - E;   // 100.25 (bin 100)
        setupDirect(n,s,a,E);
        uint pl,wv,gv;
        CHECK(H.countDiffs(1,&pl,&wv,&gv)==0,"A1 bin-edge +/-1.0*E diff at %u: want %u got %u (fb=%u)",pl,wv,gv,H.stats[2].v);
        CHECK(H.stats[2].v==0,"A1 should stay on fast path (fb=%u, open=%u)",H.stats[2].v,H.stats[1].v);
    }
    // A1b: Exact 2*E necessity test (catches 1*E mutant M1):
    //   2046 strong items at 500.f, 2 items (rank 2047..2048 in exact? no, rank 2049..2050!) with exact=99.875 pushed UP by +E (0.375) to 100.25 (bin 100),
    //   so a* = 100.25 -> bin = 100.
    //   1 true winner (j=2050) with exact=100.0 (> 99.875 -> MUST BE SELECTED!) pushed DOWN by -E (-0.375) to 99.625 (bin 99)!
    //   Real code: 99.625 + 2*0.375 = 100.375 (bin 100 >= 100 -> enters open -> WINS!).
    //   Mutant 1*E: 99.625 + 0.375 = 100.0? Use E=0.35: 99.875+0.35=100.225 (bin 100), 100.0-0.35=99.65 (bin 99),
    //   99.65+0.35=100.0 (still bin 100). Shift base down by 0.05:
    //   exact loser = 99.75, +0.35 -> 100.10 (bin 100 = a*!).
    //   exact winner = 99.875 (> 99.75!), -0.35 -> 99.525 (bin 99!).
    //   Real 2*E: 99.525 + 0.70 = 100.225 (bin 100 >= 100 -> OPEN -> WINS!).
    //   Mutant 1*E: 99.525 + 0.35 = 99.875 (bin 99 < 100 -> DROPPED -> FAILS!).
    {
        const uint n=4096;
        const float E=0.35f;
        std::vector<float> s(n, 10.f), a(n, 10.f);
        s[0]=0.f; a[0]=0.f;
        s[1]=1023.f; a[1]=1023.f;
        for(uint j=2;j<2047;j++){ s[j]=500.f; a[j]=500.f; } // 2046 strong items (incl j=1)
        // 3 exact losers at 99.75 pushed UP by +E to 100.10 (bin 100) -> 2048th approx score is 100.10 -> bin=100!
        for(uint j=2047;j<2050;j++){ s[j]=99.75f; a[j]=99.75f + E; }
        // 2 exact winners at 99.875 pushed DOWN by -E to 99.525 (bin 99)!
        for(uint j=2050;j<2052;j++){ s[j]=99.875f; a[j]=99.875f - E; }
        setupDirect(n,s,a,E);
        uint pl,wv,gv;
        CHECK(H.countDiffs(1,&pl,&wv,&gv)==0,"A1b 2*E necessity diff at %u: want %u got %u (fb=%u)",pl,wv,gv,H.stats[2].v);
        CHECK(H.stats[2].v==0,"A1b should stay on fast path (fb=%u)",H.stats[2].v);
    }

    // A2: Exact LONG_OPEN boundary: maybe==1024 (fast path) vs maybe==1025 (fallback).
    for(uint openCnt : {1024u, 1025u}){
        const uint n=4096;
        std::vector<float> s(n, 0.f), a(n, 0.f);
        // 1500 strong keys at 1000.f, openCnt keys at 500.f, rest at 0.f
        for(uint j=0;j<1500;j++) s[j]=a[j]=1000.f;
        for(uint j=1500;j<1500+openCnt;j++) s[j]=a[j]=500.f;
        setupDirect(n,s,a,0.01f);
        uint pl,wv,gv;
        CHECK(H.countDiffs(1,&pl,&wv,&gv)==0,"A2 openCnt=%u diff at %u: want %u got %u",openCnt,pl,wv,gv);
        if(openCnt==1024) CHECK(H.stats[2].v==0,"A2 maybe==1024 must NOT fallback");
        if(openCnt==1025) CHECK(H.stats[2].v==1,"A2 maybe==1025 MUST fallback");
    }

    // A3: taken==2047 + maybe==1 (need==1), taken==2047 + maybe==1024, taken==1024 + maybe==1024 (need==maybe).
    struct A3Case { uint taken, openCnt; };
    for(auto tc : std::vector<A3Case>{{2047,1},{2047,1024},{1024,1024}}){
        const uint n=4096;
        std::vector<float> s(n, 0.f), a(n, 0.f);
        for(uint j=0;j<tc.taken;j++) s[j]=a[j]=1000.f;
        for(uint j=tc.taken;j<tc.taken+tc.openCnt;j++) s[j]=a[j]=500.f;
        setupDirect(n,s,a,0.01f);
        uint pl,wv,gv;
        CHECK(H.countDiffs(1,&pl,&wv,&gv)==0,"A3 (%u,%u) diff at %u",tc.taken,tc.openCnt,pl);
        CHECK(H.stats[2].v==0,"A3 (%u,%u) should not fallback",tc.taken,tc.openCnt);
    }

    // A4: bin==0 (both fast-path when n-taken<=1024 and fallback when >1024) and bin==1023 (always fallback).
    {
        // bin==0 fast path: n=2500, 2047 keys at 1000, 453 keys at 0
        const uint n=2500;
        std::vector<float> s(n, 0.f), a(n, 0.f);
        for(uint j=0;j<2047;j++) s[j]=a[j]=1000.f;
        setupDirect(n,s,a,0.01f);
        CHECK(H.countDiffs(1)==0,"A4 bin==0 fast path diff");
        CHECK(H.stats[2].v==0,"A4 bin==0 (maybe=453) should stay on fast path");
    }
    {
        // bin==0 fallback: n=4096, 2047 keys at 1000, 2049 keys at 0
        const uint n=4096;
        std::vector<float> s(n, 0.f), a(n, 0.f);
        for(uint j=0;j<2047;j++) s[j]=a[j]=1000.f;
        setupDirect(n,s,a,0.01f);
        CHECK(H.countDiffs(1)==0,"A4 bin==0 fallback diff");
        CHECK(H.stats[2].v==1,"A4 bin==0 (maybe=2049) must fallback");
    }
    {
        // bin==1023: 2048 keys at 1000, 100 keys at 0 -> hist[1023]=2048 -> bin=1023 -> must fallback
        const uint n=2148;
        std::vector<float> s(n, 0.f), a(n, 0.f);
        for(uint j=0;j<2048;j++) s[j]=a[j]=1000.f;
        setupDirect(n,s,a,0.01f);
        CHECK(H.countDiffs(1)==0,"A4 bin==1023 diff");
        CHECK(H.stats[2].v==1,"A4 bin==1023 must fallback");
    }

    // A5: n boundaries (2048, 2049, 2050, 2079, 2080, 2081, 4096, plus 65535/65536 on seed==1) with real simulated long_dot!
    std::vector<uint> nList={2048u,2049u,2050u,2079u,2080u,2081u,4096u};
    if(order==1){ nList.push_back(65535u); nList.push_back(65536u); }
    for(uint n : nList){
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={0.8f,-0.5f,1.2f,-0.3f};
        H.setExactWeights(0,w);
        H.setExactWeights(1,w);
        for(uint i=0;i<2*128;i++) for(int k=0;k<4;k++) H.q[i][k]=uniform_f();
        for(uint j=0;j<n;j++) for(uint i=0;i<32;i++) for(int k=0;k<4;k++) H.keys[j*32+i][k]=(half)uniform_f();
        float c=H.computeKeyBound(n);
        H.runPrep(0,c);
        H.runPrep(1,c);
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        H.runRef(1,n);
        H.runLongTop(2);
        CHECK(H.countDiffs(1)==0,"A5 n=%u real sim_long_dot diff (fb=%u)",n,H.stats[2].v);
        if(n==2048) CHECK(H.stats[0].v==0,"A5 n==2048 must not count sparse row");
    }

    // A6: width not a multiple of 8 (1, 7, 9, 17) crossing n=2048 inside the same block, with real sim_long_dot!
    for(uint width : {1u,7u,9u,17u}){
        const uint startPos=2048-(width/2);
        const uint maxN=startPos+width;
        for(uint r=0;r<width;r++) H.p[r]=Make<uint2,uint,2>::make(0u,startPos+r);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(width,0u);
        for(uint i=0;i<4*768;i++) for(int k=0;k<4;k++) H.mix[i][k]=uniform_f();
        for(uint i=0;i<width*768;i++) for(int k=0;k<4;k++) H.x[i][k]=uniform_f();
        for(uint i=0;i<width*128;i++) for(int k=0;k<4;k++) H.q[i][k]=uniform_f();
        for(uint j=0;j<maxN;j++) for(uint i=0;i<32;i++) for(int k=0;k<4;k++) H.keys[j*32+i][k]=(half)uniform_f();
        float c=H.computeKeyBound(maxN);
        for(uint r=0;r<width;r++) H.runPrep(r,c);
        // Poison rows[width..MAX_BATCH-1] with NaN/garbage to ensure long_dot never corrupts active rows
        for(uint r=width;r<MAX_BATCH;r++){
            H.rows[r].weight=Make<float4,float,4>::make(NAN,NAN,NAN,NAN);
            H.rows[r].error=NAN; H.rows[r].bad=1;
        }
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        for(uint r=0;r<width;r++) H.runRef(r,H.p[r].y+1);
        H.runLongTop(width);
        for(uint r=0;r<width;r++){
            CHECK(H.countDiffs(r)==0,"A6 width=%u row=%u pos=%u diff",width,r,H.p[r].y);
        }
    }

    // A7: All-negative scores & -0.0f vs +0.0f sortable key handling.
    {
        const uint n=3000;
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={-1.f,-2.f,-0.5f,-1.5f};
        H.setExactWeights(0,w);
        H.setExactWeights(1,w);
        for(uint i=0;i<2*128;i++) for(int k=0;k<4;k++) H.q[i][k]=fabsf(uniform_f())+0.1f;
        for(uint j=0;j<n;j++) for(uint i=0;i<32;i++) for(int k=0;k<4;k++) H.keys[j*32+i][k]=(half)(fabsf(uniform_f())+0.1f);
        // Also zero out 100 keys so exact score == 0.0f (highest among negative scores!)
        for(uint j=0;j<100;j++) memset(H.keys+(j*29)*32,0,32*sizeof(half4));
        float c=H.computeKeyBound(n);
        H.runPrep(0,c); H.runPrep(1,c);
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        H.runRef(1,n);
        H.runLongTop(2);
        CHECK(H.countDiffs(1)==0,"A7 all-negative scores diff (fb=%u)",H.stats[2].v);
    }

    printf("  [Suite A] PASS\n");
    return true;
}

// ============================================================================
// SUITE B: Equal keys & adversarial ties (равные ключи)
// ============================================================================
static bool suiteB(Harness &H){
    printf("[Suite B] Equal keys & adversarial ties...\n");
    const uint row=1;

    // B1: Exact duplicate keys straddling rank 2048 under real sim_long_dot (k = 2, 16, 512, 1024, 1025, 2049, 4096).
    for(uint kDup : {2u,16u,512u,1024u,1025u,2049u,4096u}){
        const uint n=std::max(4096u, 2048u+kDup+100u);
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={1.f,0.5f,0.25f,0.125f};
        H.setExactWeights(0,w); H.setExactWeights(1,w);
        memset(H.q,0,2*128*sizeof(float4));
        for(uint h=0;h<4;h++) H.q[row*128+h*32+0]=Make<float4,float,4>::make(1.f,0.5f,0.25f,0.125f);
        // Scatter high keys, tied keys, and low keys in NON-MONOTONIC positions so open[] atomic order differs from j!
        half4 hiKey=Make<half4,half,4>::make((half)8,(half)8,(half)8,(half)8);
        half4 midKey=Make<half4,half,4>::make((half)2,(half)2,(half)2,(half)2);
        half4 loKey=Make<half4,half,4>::make((half)0,(half)0,(half)0,(half)0);
        memset(H.keys,0,n*32*sizeof(half4));
        // Place 2000 high keys, kDup mid keys, rest low keys, shuffled deterministically
        std::vector<uint> perm(n);
        for(uint j=0;j<n;j++) perm[j]=j;
        for(uint j=n-1;j>0;j--){ uint r=rnd(j+1); std::swap(perm[j],perm[r]); }
        const uint hiCnt = (kDup<=2048) ? (2048 - kDup/2) : 100;
        for(uint idx=0;idx<n;idx++){
            uint pos=perm[idx];
            if(idx<hiCnt) H.keys[pos*32+0]=hiKey;
            else if(idx<hiCnt+kDup) H.keys[pos*32+0]=midKey;
            else H.keys[pos*32+0]=loKey;
        }
        float c=H.computeKeyBound(n);
        H.runPrep(0,c); H.runPrep(1,c);
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        H.runRef(1,n);
        H.runLongTop(2);
        uint pl,wv,gv;
        CHECK(H.countDiffs(1,&pl,&wv,&gv)==0,"B1 kDup=%u diff at %u: want %u got %u (fb=%u)",kDup,pl,wv,gv,H.stats[2].v);
        if(kDup<=1024) CHECK(H.stats[2].v==0,"B1 kDup=%u should stay on fast path",kDup);
        if(kDup>1024)  CHECK(H.stats[2].v==1,"B1 kDup=%u (>1024) must fallback",kDup);
    }

    // B2: Adversarial opposite-perturbed ties!
    // Exact s_j == 100.0f for 64 positions straddling rank 2048:
    //   - lower positions j (which MUST win!) pushed DOWN by -E
    //   - higher positions j (which MUST lose!) pushed UP by +E
    {
        const uint n=4096;
        const float E=0.5f;
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={1.f,0.f,0.f,0.f};
        H.setExactWeights(0,w); H.setExactWeights(1,w);
        memset(H.q,0,2*128*sizeof(float4));
        H.q[row*128+0]=Make<float4,float,4>::make(1.f,0.f,0.f,0.f);
        memset(H.keys,0,n*32*sizeof(half4));
        for(uint j=0;j<n;j++){
            float v=10.f;
            if(j==0) v=0.f;
            else if(j==1) v=1023.f;
            else if(j<2018) v=500.f; // 2016 strong items (+j=1 -> 2017)
            else if(j<2082) v=100.f; // 64 tied items! Need 31 lowest (2018..2048), drop 33 highest (2049..2081)
            H.keys[j*32+0]=Make<half4,half,4>::make((half)v,(half)0,(half)0,(half)0);
            H.approx[row*65536+j]=v;
        }
        // Adversarially push winners DOWN by -E and losers UP by +E!
        for(uint j=2018;j<2049;j++) H.approx[row*65536+j]=100.f - E;
        for(uint j=2049;j<2082;j++) H.approx[row*65536+j]=100.f + E;
        H.runPrep(0,100.f); H.runPrep(1,100.f);
        H.rows[1].error=E; H.rows[1].bad=0;
        H.runRef(1,n);
        H.runLongTop(2);
        uint pl,wv,gv;
        CHECK(H.countDiffs(1,&pl,&wv,&gv)==0,"B2 adversarial ties diff at %u: want %u got %u (fb=%u)",pl,wv,gv,H.stats[2].v);
        CHECK(H.stats[2].v==0,"B2 adversarial ties should stay on fast path");
    }

    // B3: All keys identical -> high == low -> must fallback and pick 0..2047.
    {
        const uint n=3000;
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={1.f,1.f,1.f,1.f};
        H.setExactWeights(0,w); H.setExactWeights(1,w);
        for(uint i=0;i<2*128;i++) H.q[i]=Make<float4,float,4>::make(0.5f,-0.25f,0.75f,0.125f);
        for(uint j=0;j<n;j++) for(uint i=0;i<32;i++) H.keys[j*32+i]=Make<half4,half,4>::make((half)1,(half)-0.5,(half)0.25,(half)2);
        float c=H.computeKeyBound(n);
        H.runPrep(0,c); H.runPrep(1,c);
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        H.runRef(1,n);
        H.runLongTop(2);
        CHECK(H.countDiffs(1)==0,"B3 all-equal keys diff");
        CHECK(H.stats[2].v==1,"B3 all-equal keys must fallback");
        for(uint i=0;i<2048;i++) CHECK(H.got[row*2048+i]==i,"B3 expected 0..2047");
    }

    printf("  [Suite B] PASS\n");
    return true;
}

// ============================================================================
// SUITE C: Nearly equal weights & scores (fallback для почти одинаковых весов)
// ============================================================================
static bool suiteC(Harness &H){
    printf("[Suite C] Nearly equal weights & scores...\n");
    const uint row=1;

    // C1: Opposite-sign nearly equal weights (w0=+10, w1=-10+eps) on identical q0==q1 -> huge cancellation!
    for(float eps : {0.f, 1e-6f, 1e-5f, 1e-4f, 1e-3f}){
        const uint n=3000;
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={10.f, -10.f+eps, 0.f, 0.f};
        H.setExactWeights(0,w); H.setExactWeights(1,w);
        memset(H.q,0,2*128*sizeof(float4));
        for(uint i=0;i<32;i++){
            float4 v=Make<float4,float,4>::make(fabsf(uniform_f()),fabsf(uniform_f()),fabsf(uniform_f()),fabsf(uniform_f()));
            H.q[row*128+0*32+i]=v;
            H.q[row*128+1*32+i]=v; // same query in head 0 and head 1 -> cancels!
        }
        for(uint j=0;j<n;j++) for(uint i=0;i<32;i++) for(int k=0;k<4;k++) H.keys[j*32+i][k]=(half)fabsf(uniform_f());
        float c=H.computeKeyBound(n);
        H.runPrep(0,c); H.runPrep(1,c);
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        H.runRef(1,n);
        H.runLongTop(2);
        CHECK(H.countDiffs(1)==0,"C1 cancelling weights eps=%g diff (fb=%u)",eps,H.stats[2].v);
        if(eps<=1e-4f) CHECK(H.stats[2].v==1,"C1 cancelling weights eps=%g must fallback",eps);
    }

    // C2: Nearly equal clustered scores (1 ULP, 2 ULP, 1e-6, 1e-5 apart) around base 10.0f.
    for(int step : {1, 2, 16, 256}){
        const uint n=3500;
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={1.f, 1.f+1e-6f, 1.f-1e-6f, 1.f+2e-6f};
        H.setExactWeights(0,w); H.setExactWeights(1,w);
        memset(H.q,0,2*128*sizeof(float4));
        for(uint h=0;h<4;h++) H.q[row*128+h*32+0]=Make<float4,float,4>::make(1.f,0.f,0.f,0.f);
        memset(H.keys,0,n*32*sizeof(half4));
        for(uint j=0;j<n;j++){
            half base=(half)2.5f;
            // Small perturbation in lane 1 using half step
            half pert=(j%2)?(half)(step*0x1p-11f):(half)0;
            H.keys[j*32+0]=Make<half4,half,4>::make(base,pert,(half)0,(half)0);
        }
        H.q[row*128+0*32+0]=Make<float4,float,4>::make(1.f,1.f,0.f,0.f);
        float c=H.computeKeyBound(n);
        H.runPrep(0,c); H.runPrep(1,c);
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        // Also test direct 1-ULP spread in scores
        if(step<=2){
            float base=10.f;
            uint bu=as_type<uint>(base);
            for(uint j=0;j<n;j++){
                uint u=bu+(j%2?(uint)step:0u);
                H.approx[row*65536+j]=as_type<float>(u);
            }
            H.rows[1].error=1e-7f;
        }
        H.runRef(1,n);
        H.runLongTop(2);
        CHECK(H.countDiffs(1)==0,"C2 clustered step=%d diff (fb=%u)",step,H.stats[2].v);
        if(step<=2) CHECK(H.stats[2].v==1,"C2 %d-ULP spread must fallback",step);
    }

    // C3: One huge outlier key + n-1 nearly identical keys (bin==0 collapse -> fallback).
    {
        const uint n=4096;
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={1.f,0.f,0.f,0.f};
        H.setExactWeights(0,w); H.setExactWeights(1,w);
        memset(H.q,0,2*128*sizeof(float4));
        H.q[row*128+0]=Make<float4,float,4>::make(1.f,0.f,0.f,0.f);
        memset(H.keys,0,n*32*sizeof(half4));
        H.keys[77*32+0]=Make<half4,half,4>::make((half)1000.f,(half)0,(half)0,(half)0);
        for(uint j=0;j<n;j++) if(j!=77) H.keys[j*32+0]=Make<half4,half,4>::make((half)(0.01f+(j%17)*0.001f),(half)0,(half)0,(half)0);
        float c=H.computeKeyBound(n);
        H.runPrep(0,c); H.runPrep(1,c);
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        H.runRef(1,n);
        H.runLongTop(2);
        CHECK(H.countDiffs(1)==0,"C3 single outlier diff");
        CHECK(H.stats[2].v==1,"C3 single outlier + clustered rest must fallback");
    }

    // C4: All weights == 0 -> high == low == 0 -> fallback.
    {
        const uint n=3000;
        H.p[0]=Make<uint2,uint,2>::make(0u,5u);
        H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
        H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
        const float w[4]={0.f,0.f,0.f,0.f};
        H.setExactWeights(0,w); H.setExactWeights(1,w);
        for(uint i=0;i<2*128;i++) for(int k=0;k<4;k++) H.q[i][k]=uniform_f();
        for(uint j=0;j<n;j++) for(uint i=0;i<32;i++) for(int k=0;k<4;k++) H.keys[j*32+i][k]=(half)uniform_f();
        float c=H.computeKeyBound(n);
        H.runPrep(0,c); H.runPrep(1,c);
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        H.runRef(1,n);
        H.runLongTop(2);
        CHECK(H.countDiffs(1)==0,"C4 zero weights diff");
        CHECK(H.stats[2].v==1,"C4 zero weights must fallback");
    }

    printf("  [Suite C] PASS\n");
    return true;
}

// ============================================================================
// SUITE D: Real audit bug repros (D1..D6) against bench/nano_long41.metal
// Each test returns true if the kernel handles it correctly, false if BUG reproduced.
// ============================================================================
static bool testD1_scaledUnderflowZero(Harness &H){
    // STRICT IEEE 754 (no FTZ!):
    // Head 0: q[0] has top = 2^-87 (e=40, passes e>=40&&e<=230!), 1/s = 2^-98.
    //         weight[0] = 2^-52 (normal FP32!).
    //         scaled[0] = 2^-52 * 2^-98 = 2^-150 -> UNDERFLOWS TO 0.0f IN STRICT IEEE 754!
    //         Exact dot(key, q[0]) * weight[0] = (124*1000*2^-87) * 2^-52 = 2^-122.08 (NORMAL FP32!)
    // Head 1: q[1] has top = 2^-87 (e=40, 1/s = 2^-98), weight[1] = 2^-42 -> scaled[1] = 2^-140 (exact power of 2).
    //         error_1 = 2^-140 * 2048 * 11136 * 2^-15 ≈ 2^-130.5 (180x smaller than head1=2^-123!).
    //   2000 keys at j=2048..4047: head1 = 64*2^-129 = 2^-123 (< 2^-122.08) -> bin 1023 -> taken=2000,
    //     60 keys at j=4048..4107: head1 = 32*2^-129 = 2^-124 -> bin 511 -> maybe=60 <= 1024 -> NO fallback!
    //   2048 keys at j=0..2047:    head0 = 2^-122.08 (EXACT HIGHEST!) but approx=0 (bin 0 -> DROPPED!).
    // Exact selects 0..2047; buggy long_prep+long_dot+long_top selects 2048..4095 (2048/2048 wrong, fb=0!).
    const uint row=1, n=4200;
    H.p[0]=Make<uint2,uint,2>::make(0u,5u);
    H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
    H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
    const float w[4]={0x1p-52f, 0x1p-42f, 0.f, 0.f};
    H.setExactWeights(0,w); H.setExactWeights(1,w);
    memset(H.q,0,2*128*sizeof(float4));
    for(uint i=1;i<32;i++) H.q[row*128+0*32+i]=Make<float4,float,4>::make(0x1p-87f,0x1p-87f,0x1p-87f,0x1p-87f);
    H.q[row*128+1*32+0]=Make<float4,float,4>::make(0x1p-87f,0.f,0.f,0.f);
    memset(H.keys,0,n*32*sizeof(half4));
    for(uint j=0;j<2048;j++){
        for(uint i=1;i<32;i++) H.keys[j*32+i]=Make<half4,half,4>::make((half)1000,(half)1000,(half)1000,(half)1000);
    }
    for(uint j=2048;j<4048;j++) H.keys[j*32+0]=Make<half4,half,4>::make((half)64,(half)0,(half)0,(half)0);
    for(uint j=4048;j<4108;j++) H.keys[j*32+0]=Make<half4,half,4>::make((half)32,(half)0,(half)0,(half)0);
    float c=H.computeKeyBound(n); // ~11136 < 60000
    H.runPrep(0,c); H.runPrep(1,c);
    sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
    H.runRef(1,n);
    H.runLongTop(2);
    uint pl=0,wv=0,gv=0;
    int diffs=H.countDiffs(1,&pl,&wv,&gv);
    if(diffs){
        printf("  [D1 BUG REPRODUCED] IEEE scaled[0]=2^-52*2^-98->0.0f: bad=%u fb=%u diffs=%d/2048 (first[%u]: want %u got %u, rows.weight[0]=%g, rows.err=%g)\n",
               H.rows[1].bad,H.stats[2].v,diffs,pl,wv,gv,H.rows[1].weight.x,H.rows[1].error);
        return false;
    }
    printf("  [D1] PASS (bad=%u fb=%u)\n",H.rows[1].bad,H.stats[2].v);
    return true;
}

static bool testD2_scaledSubnormalLoss(Harness &H){
    // STRICT IEEE 754 (no FTZ!):
    // Head 0: e=40 (1/s = 2^-98), weight[0] = 1.37 * 2^-49 -> scaled[0] = 5.48 * 2^-149 -> rounds to 5 * 2^-149 (-8.8% error!!).
    //   600 keys (j=0..599) on head 0: exact = 124000 * 1.37 * 2^-136 ≈ 2^-118.63 (NORMAL!),
    //   approx rounds DOWN -8.8% to 124000 * 1.25 * 2^-136 ≈ 2^-118.76!
    // Head 1: e=40 (1/s = 2^-98), weight[1] = 2^-40 -> scaled[1] = 2^-138 (exact power of 2).
    //   error_0 + error_1 ≈ 2^-127.6 (400x smaller than head1=2^-117.7!).
    //   1500 keys (j=600..2099):  head1 = 2048 * 2^-127 = 2^-116 (strong -> taken=1500),
    //    600 keys (j=2100..2699): head1 = 330  * 2^-127 ≈ 2^-118.69 (STRICTLY BETWEEN approx_0 and exact_0! bin~160 -> maybe=600!),
    //   rest at 0 (low=0).
    // Exact: j=0..599 (2^-118.63) BEAT j=2100..2699 (2^-118.69)!
    // Buggy: approx[0..599] (2^-118.76) < 2^-118.69 by 15x rows.error -> DROPPED without fallback!
    const uint row=1, n=3200;
    H.p[0]=Make<uint2,uint,2>::make(0u,5u);
    H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
    H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
    const float w2[4]={1.37f*0x1p-49f, 0x1p-40f, 0.f, 0.f};
    H.setExactWeights(0,w2); H.setExactWeights(1,w2);
    memset(H.q,0,2*128*sizeof(float4));
    for(uint i=1;i<32;i++) H.q[row*128+0*32+i]=Make<float4,float,4>::make(0x1p-87f,0x1p-87f,0x1p-87f,0x1p-87f);
    H.q[row*128+1*32+0]=Make<float4,float,4>::make(0x1p-87f,0.f,0.f,0.f);
    memset(H.keys,0,n*32*sizeof(half4));
    for(uint j=0;j<600;j++){
        for(uint i=1;i<32;i++) H.keys[j*32+i]=Make<half4,half,4>::make((half)1000,(half)1000,(half)1000,(half)1000);
    }
    for(uint j=600;j<2100;j++)  H.keys[j*32+0]=Make<half4,half,4>::make((half)1024,(half)0,(half)0,(half)0);
    for(uint j=2100;j<2700;j++) H.keys[j*32+0]=Make<half4,half,4>::make((half)320,(half)0,(half)0,(half)0);
    float c=H.computeKeyBound(n);
    H.runPrep(0,c); H.runPrep(1,c);
    sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
    H.runRef(1,n);
    H.runLongTop(2);
    uint pl=0,wv=0,gv=0;
    int diffs=H.countDiffs(1,&pl,&wv,&gv);
    if(diffs){
        float ex0=sortableToFloat(H.exact[row*65536+0]);
        float ap0=H.approx[row*65536+0];
        printf("  [D2 BUG REPRODUCED] IEEE subnormal scaled[0]: bad=%u fb=%u diffs=%d/2048 (|a-s|=%.3e vs E=%.3e, ratio=%.1fx)\n",
               H.rows[1].bad,H.stats[2].v,diffs,fabsf(ap0-ex0),H.rows[1].error,fabsf(ap0-ex0)/fmaxf(H.rows[1].error,1e-45f));
        return false;
    }
    printf("  [D2] PASS (bad=%u fb=%u)\n",H.rows[1].bad,H.stats[2].v);
    return true;
}

static bool testD3_ftzNormalQueryTinyWeight(Harness &H){
    // Hardware ARM64 FTZ (FE_DFL_DISABLE_DENORMS_ENV):
    // COMPLETELY NORMAL query q[0] with top=1.0 (e=127, s=2048, 1/s=2^-11)!
    // Tiny normal weight[0] = 2^-116 -> scaled[0] = 2^-127 -> FLUSHED TO 0.0f under FTZ!
    // Keys j=0..2047 have 124 entries = 5000 (c ≈ 55678 < 60000):
    //   Exact head0 = 124*5000 * 1.0 * 2^-116 ≈ 2^-96.76 (completely normal!).
    // Head 1: COMPLETELY NORMAL q[1]=2048 (e=138, 1/s=1.0), weight[1] = 2^-112 -> scaled[1] = 2^-112 (NORMAL!).
    //   2*error_1 ≈ 2^-99.24 (PASSES long_window(error,100) AND < high-low!), so ONLY long_window(scaled,60) catches this!
    //   2000 keys at j=2048..4047: head1 = 2048*10*2^-112 ≈ 2^-97.7 (< 2^-96.76) -> bin 1023 -> taken=2000,
    //     60 keys at j=4048..4107: head1 = 2048*4 *2^-112 ≈ 2^-99.0 -> bin ~409 -> maybe=60 -> NO fallback!
    ScopedFtz ftz(true);
    const uint row=1, n=4200;
    H.p[0]=Make<uint2,uint,2>::make(0u,5u);
    H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
    H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
    const float w[4]={0x1p-116f, 0x1p-112f, 0.f, 0.f};
    H.setExactWeights(0,w); H.setExactWeights(1,w);
    memset(H.q,0,2*128*sizeof(float4));
    for(uint i=1;i<32;i++) H.q[row*128+0*32+i]=Make<float4,float,4>::make(1.f,1.f,1.f,1.f);
    H.q[row*128+1*32+0]=Make<float4,float,4>::make(2048.f,0.f,0.f,0.f);
    memset(H.keys,0,n*32*sizeof(half4));
    for(uint j=0;j<2048;j++){
        for(uint i=1;i<32;i++) H.keys[j*32+i]=Make<half4,half,4>::make((half)5000,(half)5000,(half)5000,(half)5000);
    }
    for(uint j=2048;j<4048;j++) H.keys[j*32+0]=Make<half4,half,4>::make((half)10,(half)0,(half)0,(half)0);
    for(uint j=4048;j<4108;j++) H.keys[j*32+0]=Make<half4,half,4>::make((half)4,(half)0,(half)0,(half)0);
    float c=H.computeKeyBound(n);
    H.runPrep(0,c); H.runPrep(1,c);
    sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p,true);
    H.runRef(1,n);
    H.runLongTop(2);
    uint pl=0,wv=0,gv=0;
    int diffs=H.countDiffs(1,&pl,&wv,&gv);
    if(diffs){
        printf("  [D3 BUG REPRODUCED] FTZ normal-q(e=127) tiny-w(2^-116)->scaled=0: bad=%u fb=%u diffs=%d/2048 (first[%u]: want %u got %u)\n",
               H.rows[1].bad,H.stats[2].v,diffs,pl,wv,gv);
        return false;
    }
    printf("  [D3] PASS (bad=%u fb=%u)\n",H.rows[1].bad,H.stats[2].v);
    return true;
}

static bool testD4_nanScoreDropped(Harness &H){
    // Verify long_top handles a NaN score (both directly injected into scores[] and via +Inf key * w==0):
    // index_score + index_top maps NaN -> 0xffc00000 (largest uint!) and ALWAYS selects pos 1234.
    // Without explicit !long_finite(v) check in long_top, fminf/fmaxf swallows NaN and silently drops pos 1234!
    const uint row=1, n=4096;
    H.p[0]=Make<uint2,uint,2>::make(0u,5u);
    H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
    H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
    const float w[4]={0.f, 1.f, 0.5f, 0.25f};
    H.setExactWeights(0,w); H.setExactWeights(1,w);
    for(uint i=0;i<2*128;i++) for(int k=0;k<4;k++) H.q[i][k]=fabsf(uniform_f())+0.25f;
    for(uint j=0;j<n;j++) for(uint i=0;i<32;i++) for(int k=0;k<4;k++) H.keys[j*32+i][k]=(half)(fabsf(uniform_f())+0.1f);
    // Inject +Inf half into key 1234 lane 0 (head 0 has w[0]==0 -> +Inf * 0 == NaN in index_score!)
    uint16_t hinf=0x7c00u;
    half infH; memcpy(&infH,&hinf,2);
    H.keys[1234*32+0][0]=infH;
    float c=H.computeKeyBound(n);
    H.runPrep(0,c); H.runPrep(1,c);
    // Test (a) through sim_long_dot (which turns Inf/NaN matmul into +Inf) AND (b) direct NaN in scores[1234]
    // (as if dot(s, weight) itself produced NaN, e.g. +Inf - Inf across heads).
    H.runRef(1,n);
    for(int sub=0;sub<2;sub++){
        sim_long_dot((const half *)H.split,(const half *)H.keys,H.rows,H.approx,H.p);
        if(sub==1) H.approx[row*65536+1234]=NAN;
        H.runLongTop(2);
        uint pl=0,wv=0,gv=0;
        int diffs=H.countDiffs(1,&pl,&wv,&gv);
        if(diffs){
            printf("  [D4 BUG REPRODUCED] NaN score (sub=%d) at pos 1234 silently dropped: bad=%u fb=%u diffs=%d (first[%u]: want %u got %u)\n",
                   sub,H.rows[1].bad,H.stats[2].v,diffs,pl,wv,gv);
            return false;
        }
    }
    printf("  [D4] PASS (bad=%u fb=%u)\n",H.rows[1].bad,H.stats[2].v);
    return true;
}

static bool testD5_errorOverflowUnchecked(Harness &H){
    // Check 3 overflow hazards:
    // (a) long_prep line 56: error in (FLT_MAX/1.01, FLT_MAX] -> rows.error = +Inf while rows.bad == 0!
    // (b) long_top line 158-160: 2.f*rows.error overflows to +Inf -> NOT checked in fallback!
    // (c) long_top line 158-177: low=-1.5e38, high=+1.5e38 (high-low=3e38 finite), error=0.5e38 -> (v+error)-low = +Inf inside long_bin!
    const uint row=1, n=3000;
    H.p[0]=Make<uint2,uint,2>::make(0u,5u);
    H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
    H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
    // Construct head 0 with e=200 (s=2^(138-200)=2^-62, 1/s=2^62), c=10.0, norm~23193 -> part[0].y ~ 7.5
    // Pick weight[0] so abs(scaled[0])*part[0].y ≈ 3.385e38 (in (FLT_MAX/1.01, FLT_MAX] = (3.369e38, 3.4028e38])
    memset(H.q,0,2*128*sizeof(float4));
    for(uint i=0;i<32;i++) H.q[row*128+0*32+i]=Make<float4,float,4>::make(0x1p73f,0x1p73f,0x1p73f,0x1p73f); // e=200
    // First run with w=1 to measure exact part[0].y via rows.error/1.01
    float wprobe[4]={1.f,0.f,0.f,0.f};
    H.setExactWeights(0,wprobe); H.setExactWeights(1,wprobe);
    H.runPrep(0,10.f); H.runPrep(1,10.f);
    double unitErr=(double)H.rows[1].error / 1.01;
    // Now pick weight so pre-1.01 error lands at 3.385e38
    float targetW=(float)(3.385e38 / unitErr);
    float w[4]={targetW,0.f,0.f,0.f};
    H.setExactWeights(0,w); H.setExactWeights(1,w);
    H.runPrep(1,10.f);
    float prepErr=H.rows[1].error;
    uint prepBad=H.rows[1].bad;
    bool bugA = (!prepBad && !isfinite(prepErr));
    // Also check (b) and (c) via long_top: check whether long_top skips the histogram/long_bin path!
    // If long_top sets fallback on line 160, stats[1] (open) stays 0!
    // If long_top enters the histogram+long_bin path with Inf error or Inf (v+error)-low, stats[1] becomes > 0!
    bool bugB=false, bugC=false;
    {
        // (b) rows[1].error = 2e38f (finite), bad=0, low=0, high=10 -> 2*rows.error = +Inf!
        H.rows[1].bad=0; H.rows[1].error=2e38f;
        for(uint j=0;j<n;j++) H.approx[row*65536+j]=(float)j;
        memset(H.keys,0,n*32*sizeof(half4));
        H.runLongTop(2);
        // If fallback triggered on line 160 before long_bin, stats[1] == 0.
        // If it entered long_bin with error == +Inf, stats[1] == n (> 0)!
        if(H.stats[1].v != 0) bugB=true;
    }
    {
        // (c) low=-1.5e38f, high=+1.5e38f, error=0.5e38f -> high+error-low = +Inf in long_bin!
        H.rows[1].bad=0; H.rows[1].error=0.25e38f; // 2*error = 0.5e38f
        for(uint j=0;j<n;j++) H.approx[row*65536+j]=(j<n/2)?-1.5e38f:+1.5e38f;
        H.runLongTop(2);
        if(H.stats[1].v != 0) bugC=true;
    }
    if(bugA || bugB || bugC){
        printf("  [D5 BUG REPRODUCED] Overflow unchecked: prep*1.01->Inf_with_bad0=%d (prepErr=%g prepBad=%u), 2*err->Inf_into_long_bin=%d, (v+err)-low->Inf_into_long_bin=%d\n",
               bugA,prepErr,prepBad,bugB,bugC);
        return false;
    }
    printf("  [D5] PASS\n");
    return true;
}

static bool testD6_ftzErrorCollapse(Harness &H){
    // Hardware ARM64 FTZ (FE_DFL_DISABLE_DENORMS_ENV):
    // Scores in [0, 2^-110] (normal FP32, ~7.7e-34, finite scale = 1.33e36!).
    // 4e-7f * 2^-110 ≈ 3.08e-40 < FLT_MIN -> flushed to 0.0f under FTZ!
    // rows[1].error = 1e-40 < FLT_MIN -> flushed to 0.0f under FTZ!
    // Result: error == 0.0f in long_top! Even a tiny 1e-39 perturbation flips bin 500 vs 499!
    ScopedFtz ftz(true);
    const uint row=1, n=4096;
    H.p[0]=Make<uint2,uint,2>::make(0u,5u);
    H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
    H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);
    // Use normal q[0] = 2^-50, w[0] = 2^-60 -> exact scores ~ key * 2^-110 (all NORMAL FP32!)
    const float w[4]={0x1p-60f, 0.f, 0.f, 0.f};
    H.setExactWeights(0,w); H.setExactWeights(1,w);
    memset(H.q,0,2*128*sizeof(float4));
    H.q[row*128+0]=Make<float4,float,4>::make(0x1p-50f,0.f,0.f,0.f);
    memset(H.keys,0,n*32*sizeof(half4));
    const float unit = 0x1p-110f;
    // low = 0, high = 1.0 * unit -> bin 500 boundary = (500/1023)*unit ≈ 0.48875855 * unit
    H.keys[0*32+0]=Make<half4,half,4>::make((half)0.f,(half)0,(half)0,(half)0);
    H.keys[1*32+0]=Make<half4,half,4>::make((half)1.f,(half)0,(half)0,(half)0);
    for(uint j=2;j<2048;j++) H.keys[j*32+0]=Make<half4,half,4>::make((half)0.75f,(half)0,(half)0,(half)0);
    // Rank 2048 (j=2048) exact = 0.50*unit, Rank 2049 (j=2049) exact = 0.49*unit
    // Give both a tiny 1e-40 perturbation across the bin boundary at 500/1023 * unit!
    const float edge = (500.f/1023.f)*unit;
    // j=2048: exact = 0.48828125*unit (half 0.48828125 < edge), approx = edge + 1e-39 (bin 500!)
    // j=2049: exact = 0.48876953*unit (half 0.48876953 > edge, MUST WIN!), approx = edge - 1e-39 (bin 499!)
    // Notice exact difference = 4.88e-4 * unit ≈ 3.7e-37, wait: make actual perturbation = 1e-40 (<= true E = 1e-40)!
    // Put edge = 0.48875855*unit; make j=2048 exact=0.48828125*unit, j=2049 exact=0.48876953*unit,
    // and set approx[2048] = edge + 1e-40f (bin 500), approx[2049] = edge - 1e-40f (bin 499),
    // with rows[1].error = 1e-39f (subnormal -> flushed to 0 under FTZ, though > 1e-40!)
    H.keys[2048*32+0]=Make<half4,half,4>::make((half)0.48828125f,(half)0,(half)0,(half)0);
    H.keys[2049*32+0]=Make<half4,half,4>::make((half)0.48876953f,(half)0,(half)0,(half)0);
    for(uint j=2050;j<n;j++) H.keys[j*32+0]=Make<half4,half,4>::make((half)0.1f,(half)0,(half)0,(half)0);
    H.runPrep(0,1.f); H.runPrep(1,1.f);
    H.runRef(1,n);
    for(uint j=0;j<n;j++) H.approx[row*65536+j]=sortableToFloat(H.exact[row*65536+j]);
    // Both scores around edge = 3.767e-34; 1 ULP of edge is ~4.5e-41!
    // Under FTZ, 4e-7*unit = 3.08e-40 -> 0.0f, and rows[1].error = 5e-39 (< FLT_MIN=1.175e-38) -> 0.0f!
    // Perturb j=2048 up to nextafterf(edge, +inf) (bin 500) and j=2049 down to nextafterf(edge, -inf) (bin 499)
    // Actual perturbation is ~3.8e-37 (wait: make j=2048 exact = edge - 2 ulp, j=2049 exact = edge + 2 ulp? half can't resolve 2 ulp,
    // use 2 heads or set exact directly! Actually half(0.48876953) vs half(0.48876953): use 2048=0.48828125, 2049=0.48876953,
    // and scale q[0] = 2^-53, w[0] = 2^-60 so unit = 2^-113 ≈ 9.6e-35 -> 0.0005*unit = 4.8e-38, wait: use 128 components to resolve!)
    // Cleanest: use keys with 2 components: lane 0 = 0.48828125, lane 1 = 0 or 2^-14 (smallest normal half) with q.y = 2^-50*2^-2
    // so diff = 2^-16 * 2^-110 = 2^-126 -> wait, even simpler: put q.x = 2^-50, q.y = 2^-60 -> diff = 2^-120 ≈ 7.5e-37!
    // And rows[1].error = 1e-38 (subnormal < 1.175e-38 -> flushed to 0 under FTZ, while true error is 5e-39 < rows[1].error!).
    H.q[row*128+0]=Make<float4,float,4>::make(0x1p-50f,0x1p-62f,0.f,0.f);
    // Exact values near edge = (500/1023)*2^-110 = 0.48875855327 * 2^-110:
    // 0.48876953125 - 0.48875855327 = +1.098e-5; 2^-12 * 0.0449 = 1.096e-5!
    // Base key = (0.48876953125, -0.044921875) -> exact = (0.48876953125 - 0.044921875/4096) * 2^-110 = 0.488758564 * 2^-110 (just ABOVE edge!)
    // Slightly smaller key = (0.48876953125, -0.045166015625) -> exact = 0.488758504 * 2^-110 (just BELOW edge! Diff = 6e-8 * 2^-110 = 4.6e-41!)
    // Actually with w[0] = 2^-60 and q.y = 2^-62, diff is ~4.6e-41, wait: 1 ULP of 3.77e-34 is 4.49e-41!
    // Use q.y = 2^-60 so diff = 4 * 4.49e-41 = 1.8e-40 (4 ULP, well inside 1e-39 subnormal error!).
    H.q[row*128+0]=Make<float4,float,4>::make(0x1p-50f,0x1p-60f,0.f,0.f);
    // j=2048 (MUST LOSE): exact = edge - 2 ULP
    // j=2049 (MUST WIN!): exact = edge + 2 ULP
    H.keys[2048*32+0]=Make<half4,half,4>::make((half)0.48876953125f,(half)(-0.0112533569f),(half)0,(half)0);
    H.keys[2049*32+0]=Make<half4,half,4>::make((half)0.48876953125f,(half)(-0.01123046875f),(half)0,(half)0);
    H.runRef(1,n);
    float ex2048=sortableToFloat(H.exact[row*65536+2048]);
    float ex2049=sortableToFloat(H.exact[row*65536+2049]);
    for(uint j=0;j<n;j++) H.approx[row*65536+j]=sortableToFloat(H.exact[row*65536+j]);
    // Swap their approx scores by +/- 5e-40 (which is < subnormal E = 1e-38f, wait: under FTZ 1e-38f is stored as subnormal bit pattern!)
    uint subErrBits=0x00600000u; // ~8.8e-39, subnormal!
    float subErr; memcpy(&subErr,&subErrBits,4);
    H.rows[1].bad=0;
    H.rows[1].error=subErr; // < FLT_MIN (1.175e-38) -> 2.f*subErr flushes to 0.0f under FTZ!
    H.approx[row*65536+2048]=ex2049; // pushed UP by |ex2049-ex2048| < subErr into bin 500!
    H.approx[row*65536+2049]=ex2048; // pushed DOWN by |ex2049-ex2048| < subErr into bin 499!
    H.runLongTop(2);
    uint pl=0,wv=0,gv=0;
    int diffs=H.countDiffs(1,&pl,&wv,&gv);
    if(diffs){
        double exactDiff=fabs((double)ex2049-(double)ex2048);
        printf("  [D6 BUG REPRODUCED] FTZ error collapse (high=2^-110, scale=1.33e36 finite, 4e-7*high & subnormal E flush->0): fb=%u diffs=%d (first[%u]: want %u got %u, |ex2049-ex2048|=%.3e < E=%.3e)\n",
               H.stats[2].v,diffs,pl,wv,gv,exactDiff,(double)8.8e-39);
        return false;
    }
    printf("  [D6] PASS (fb=%u)\n",H.stats[2].v);
    return true;
}

static bool testD7_windowBoundaries(Harness &H){
    // Verify exact boundaries of long_window(top,60), long_window(scaled,60),
    // max(|low|,|high|)<=2^100 (exp<=227), long_window(error,100), and -0.0f handling.
    const uint row=1, n=3000;
    H.p[0]=Make<uint2,uint,2>::make(0u,5u);
    H.p[1]=Make<uint2,uint,2>::make(0u,n-1);
    H.p[MAX_BATCH]=Make<uint2,uint,2>::make(2u,0u);

    auto prepBad = [&](float qval,float wval)->uint{
        const float w[4]={wval,0.f,0.f,0.f};
        H.setExactWeights(0,w); H.setExactWeights(1,w);
        memset(H.q,0,2*128*sizeof(float4));
        H.q[row*128+0]=Make<float4,float,4>::make(qval,0.f,0.f,0.f);
        H.runPrep(1,10.f);
        return H.rows[1].bad;
    };

    // -0.0f in q and weight must NOT trigger bad
    if(prepBad(-0.0f,-0.0f)!=0){ printf("  [D7 FAIL] -0.0f triggered bad\n"); return false; }
    // top window: 2^-60 (e=67) ok, 2^-61 (e=66) bad; 2^60 (e=187) ok, 2^61 (e=188) bad
    // Choose wval = 2^11 * qval? No, pick wval=0 so only top is tested!
    if(prepBad(0x1p-60f,0.f)!=0){ printf("  [D7 FAIL] top=2^-60 should be ok\n"); return false; }
    if(prepBad(0x1p-61f,0.f)!=1){ printf("  [D7 FAIL] top=2^-61 must be bad\n"); return false; }
    if(prepBad(0x1p60f,0.f)!=0){  printf("  [D7 FAIL] top=2^60 should be ok\n"); return false; }
    if(prepBad(0x1p61f,0.f)!=1){  printf("  [D7 FAIL] top=2^61 must be bad\n"); return false; }
    // scaled window with qval=2048 (e=138, 1/s=1.0 -> scaled==weight); use 1.5*2^k so sqrt(512)*rsqrt(512) stays in same exponent
    if(prepBad(2048.f,1.5f*0x1p-60f)!=0){ printf("  [D7 FAIL] scaled=1.5*2^-60 should be ok\n"); return false; }
    if(prepBad(2048.f,1.5f*0x1p-61f)!=1){ printf("  [D7 FAIL] scaled=1.5*2^-61 must be bad\n"); return false; }
    if(prepBad(2048.f,1.5f*0x1p60f)!=0){  printf("  [D7 FAIL] scaled=1.5*2^60 should be ok\n"); return false; }
    if(prepBad(2048.f,1.5f*0x1p61f)!=1){  printf("  [D7 FAIL] scaled=1.5*2^61 must be bad\n"); return false; }
    // long_top peak>2^100 (e=228) and error<2^-100 (e=26) must fallback BEFORE histogram (stats[1]==0)
    memset(H.keys,0,n*32*sizeof(half4));
    H.rows[1].bad=0; H.rows[1].error=1.f;
    for(uint j=0;j<n;j++) H.approx[row*65536+j]=(j<1500)?0.f:0x1p101f;
    H.runLongTop(2);
    if(H.stats[2].v!=1 || H.stats[1].v!=0){ printf("  [D7 FAIL] peak=2^101 did not early-fallback (fb=%u open=%u)\n",H.stats[2].v,H.stats[1].v); return false; }
    H.rows[1].bad=0; H.rows[1].error=0x1p-102f; // 2*err=2^-101, peak=2^-90 -> 4e-7*peak < 2^-110 -> error < 2^-100
    for(uint j=0;j<n;j++) H.approx[row*65536+j]=(j<1500)?0.f:0x1p-90f;
    H.runLongTop(2);
    if(H.stats[2].v!=1 || H.stats[1].v!=0){ printf("  [D7 FAIL] error<2^-100 did not early-fallback (fb=%u open=%u)\n",H.stats[2].v,H.stats[1].v); return false; }
    printf("  [D7] PASS\n");
    return true;
}

int main(int argc,char **argv){
    stacks=(char *)mmap(NULL,1024*STACK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if(stacks==MAP_FAILED){ perror("mmap stacks"); return 2; }
    bool runD=true, onlyD=false, onlyD4=false, onlyD123=false, onlyD56=false;
    int seed=1;
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--no-d")) runD=false;
        else if(!strcmp(argv[i],"--only-d")) onlyD=true;
        else if(!strcmp(argv[i],"--only-d4")) onlyD4=true;
        else if(!strcmp(argv[i],"--only-d123")) onlyD123=true;
        else if(!strcmp(argv[i],"--only-d56")) onlyD56=true;
        else seed=atoi(argv[i]);
    }
    rng^=(uint64_t)seed*0x9e3779b97f4a7c15ULL;
    for(int i=0;i<20;i++) rnd(2);
    order=seed%4;

    Harness H;
    if(onlyD4) return testD4_nanScoreDropped(H) ? 0 : 1;
    if(onlyD123){
        bool ok = testD1_scaledUnderflowZero(H) && testD2_scaledSubnormalLoss(H) && testD3_ftzNormalQueryTinyWeight(H);
        return ok ? 0 : 1;
    }
    if(onlyD56){
        bool ok = testD5_errorOverflowUnchecked(H) && testD6_ftzErrorCollapse(H);
        return ok ? 0 : 1;
    }
    if(!onlyD){
        bool okA=suiteA(H);
        bool okB=suiteB(H);
        bool okC=suiteC(H);
        if(!okA || !okB || !okC){
            fprintf(stderr,"Baseline suite failed (A=%d B=%d C=%d)\n",okA,okB,okC);
            return 1;
        }
        if(!runD){
            printf("ALL A/B/C PASS (seed=%d)\n",seed);
            return 0;
        }
    }
    printf("[Suite D] Negative audit repros (D1..D7)...\n");
    int dFail=0;
    dFail += !testD1_scaledUnderflowZero(H);
    dFail += !testD2_scaledSubnormalLoss(H);
    dFail += !testD3_ftzNormalQueryTinyWeight(H);
    dFail += !testD4_nanScoreDropped(H);
    dFail += !testD5_errorOverflowUnchecked(H);
    dFail += !testD6_ftzErrorCollapse(H);
    dFail += !testD7_windowBoundaries(H);
    printf("Summary: A/B/C PASS, Suite D: %d/7 passed, %d/7 bug(s) reproduced\n",7-dFail,dFail);
    return dFail ? 1 : 0;
}
