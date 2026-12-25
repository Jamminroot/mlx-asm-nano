// CPU execution of the actual Metal sources: sp_masks + sp_dual_span + sp_join
// from nano_sparse.metal against the fused kernels of nano_opt_down.metal.
// Every thread is a fiber; SIMD operations check that all 32 lanes reach the
// same operation (uniform control flow), threadgroup memory is poisoned and
// SIMD groups run in random order between barriers. simd_sum is evaluated in
// several orders: results must not depend on which one the hardware uses, as
// long as both versions use the same. Built by nano_opt_down.sh.
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <functional>
#include <type_traits>
#include <vector>
typedef unsigned uint;typedef unsigned short ushort;typedef unsigned char uchar;typedef __fp16 half;
#define VEC(t) typedef t t##2 __attribute__((ext_vector_type(2)));typedef t t##4 __attribute__((ext_vector_type(4)));
VEC(uint) VEC(ushort) VEC(uchar) VEC(float) VEC(half) typedef int int4 __attribute__((ext_vector_type(4)));
#define CHECK(ok,...) do{ if(!(ok)){ fprintf(stderr,"nano_opt_down: " __VA_ARGS__);fputc('\n',stderr);exit(1); } }while(0)

template<class V,class S,int N> struct Make {
    template<class A> static V one(A a){
        if constexpr(std::is_arithmetic_v<A>) return V((S)a);
        else return __builtin_convertvector(a,V);
    }
    template<class...A> static V many(A...a){ V v;S s[]={(S)a...};static_assert(sizeof...(A)==N);for(int i=0;i<N;i++) v[i]=s[i];return v; }
    template<class...A> static V make(A...a){ if constexpr(sizeof...(A)==1) return one(a...);else return many(a...); }
};
template<class T,class A> static T as_type(A a){ static_assert(sizeof(T)==sizeof(A));T t;memcpy(&t,&a,sizeof t);return t; }
static uint4 select(uint4 a,uint4 b,int4 c){ return c?b:a; }
static uint ctz(uint x){ CHECK(x,"ctz of zero");return __builtin_ctz(x); }
static float2 fma(float2 a,float2 b,float2 c){ return {__builtin_fmaf(a.x,b.x,c.x),__builtin_fmaf(a.y,b.y,c.y)}; }
static float4 fma(float4 a,float4 b,float4 c){ return vfmaq_f32(c,a,b); }
static float dot(float4 a,float4 b){ a*=b;return a.x+a.y+a.z+a.w; } // sp_four only, not run
static uint4 min(uint4 a,uint b){ return vminq_u32(a,vdupq_n_u32(b)); }

// Fibers.
extern "C" void fiberSwitch(void **save,void *load);
__asm__(".text\n.p2align 2\n.globl _fiberSwitch\n_fiberSwitch:\n"
    "stp x29,x30,[sp,#-160]!\nstp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\n"
    "mov x9,sp\nstr x9,[x0]\nmov sp,x1\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\nldp x29,x30,[sp],#160\nret\n");
enum { STACK=32768 };
enum State { RUN,BARRIER,DONE };
struct Ctx { uint pos,group;ushort l,sg,groups; };
struct Fiber { void *sp;State state;uint ops;Ctx c; };
struct Slot { uint op;char kind;float4 f;uint u; };
static Fiber fibers[1024],*self;
static Slot slots[32][2][32]; // SIMD group, parity of the operation, lane
static void *scheduler;
static char *stacks;
static const std::function<void(const Ctx &)> *body;
static uint order;
static uint64_t loads,simdOps;
static uint64_t rng=88172645463325252ULL;
static uint rnd(uint n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (uint)(rng>>32)%n; }
static void yield(){ fiberSwitch(&self->sp,scheduler); }
static void entry(){ (*body)(self->c);self->state=DONE;yield();abort(); }
static Slot *meet(char kind,float4 f,uint u){
    Slot *s=slots[self->c.sg][self->ops&1];
    uint op=self->ops++;
    s[self->c.l]={op,kind,f,u};
    yield();
    for(int i=0;i<32;i++) CHECK(s[i].op==op && s[i].kind==kind,"lanes diverge at a SIMD operation");
    simdOps+=!self->c.l;
    return s;
}
template<class T,class G> static T reduce(G get){
    T v[32];
    for(int i=0;i<32;i++) v[i]=get(i);
    if(order==0){ for(int n=16;n;n/=2) for(int i=0;i<n;i++) v[i]=v[i]+v[i+n];return v[0]; }
    if(order==1){ for(int n=1;n<32;n*=2) for(int i=0;i<32;i+=2*n) v[i]=v[i]+v[i+n];return v[0]; }
    T s=v[order==2?0:31];
    for(int i=1;i<32;i++) s=s+v[order==2?i:31-i];
    return s;
}
static uint simd_sum(uint x){ Slot *s=meet('u',float4(0),x);uint r=0;for(int i=0;i<32;i++) r+=s[i].u;return r; }
static float simd_sum(float x){ Slot *s=meet('f',float4(x),0);return reduce<float>([&](int i){return s[i].f.x;}); }
static float4 simd_sum(float4 x){ Slot *s=meet('v',x,0);return reduce<float4>([&](int i){return s[i].f;}); }
static float simd_broadcast(float x,ushort lane){
    Slot *s=meet('b',float4(x),lane);
    for(int i=0;i<32;i++) CHECK(s[i].u==lane && lane<32,"broadcast lane is not uniform");
    return s[lane].f.x;
}
namespace mem_flags { enum { mem_threadgroup }; }
static void threadgroup_barrier(int){ self->state=BARRIER;yield(); }
static void dispatch(uint threads,uint group,std::function<void()> poison,std::function<void(const Ctx &)> f){
    CHECK(threads%group==0 && group%32==0 && group<=1024,"dispatch size");
    body=&f;
    for(uint g=0;g<threads/group;g++){
        poison();
        for(uint t=0;t<group;t++){
            Fiber &b=fibers[t];
            b.state=RUN;b.ops=0;b.c={g*group+t,g,(ushort)(t%32),(ushort)(t/32),(ushort)(group/32)};
            uint64_t *top=(uint64_t *)(stacks+(t+1)*STACK-160);
            memset(top,0,160);
            top[1]=(uint64_t)entry;b.sp=top;
        }
        for(;;){
            uint first=rnd(group/32),done=0,waiting=0;
            for(uint k=0;k<group/32;k++){
                uint sg=(k*(group/32>1?group/32-1:1)+first)%(group/32); // descending
                Fiber *lanes=fibers+sg*32;
                while(lanes[0].state==RUN){
                    State s=RUN;
                    for(uint l=0;l<32;l++){
                        self=lanes+l;fiberSwitch(&scheduler,self->sp);
                        if(!l) s=self->state;
                        CHECK(self->state==s,"lanes diverge at a barrier or the end");
                    }
                }
                done+=lanes[0].state==DONE;waiting+=lanes[0].state==BARRIER;
            }
            if(done==group/32) break;
            CHECK(waiting==group/32,"barrier not reached by all SIMD groups");
            for(uint t=0;t<group;t++) fibers[t].state=RUN;
        }
    }
}

// Metal as C++.
#define kernel static
#define device
#define thread
#define threadgroup static
#define constant const
#define uint2(...) Make<uint2,uint,2>::make(__VA_ARGS__)
#define uint4(...) Make<uint4,uint,4>::make(__VA_ARGS__)
#define ushort4(...) Make<ushort4,ushort,4>::make(__VA_ARGS__)
#define uchar4(...) Make<uchar4,uchar,4>::make(__VA_ARGS__)
#define float2(...) Make<float2,float,2>::make(__VA_ARGS__)
#define float4(...) Make<float4,float,4>::make(__VA_ARGS__)
struct RouteMap;
template<uint K,uint N,bool T,class...A> static void expert_tile(A...){} // cooperative tensors: not run here
namespace old {
#include "old.h"
}
#undef FOR_UNROLL
#undef ID
#undef LANE
#undef F
#undef R
#undef SP_AT
namespace flat {
#include "new.h"
#include "tile.h"
}
#undef FOR_UNROLL
#undef ID
#undef LANE
#undef F
#undef R
#undef SP_AT
#define SP_PAIRED 1
namespace paired {
#include "new.h"
#include "tile.h"
}

enum { EXPERTS=3, BLOCKS=EXPERTS*128*768, ROUTES=20 };
template<class T> static T *guarded(size_t n){ // ends at an inaccessible page
    size_t page=getpagesize(),size=(n*sizeof(T)+page-1)/page*page;
    char *p=(char *)mmap(NULL,size+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    CHECK(p!=MAP_FAILED && !mprotect(p+size,page,PROT_NONE),"mmap");
    return (T *)(p+size-n*sizeof(T));
}
static float value(){ return (int32_t)(uint32_t)(rng=rng*6364136223846793005ULL+1442695040888963407ULL,rng>>32)*0x1p-31f; }
int main(int argc,char **argv){
    rng^=(argc>1?atoi(argv[1]):1)*0x9e3779b97f4a7c15ULL;
    stacks=(char *)mmap(NULL,1024*STACK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    uchar *raw=guarded<uchar>(BLOCKS*17);
    for(size_t i=0;i<BLOCKS*17;i++) raw[i]=i%17?rnd(256):rnd(64)?112+rnd(20):(uchar[]){0,1,2,240,241,254}[rnd(6)];
    ushort *q[3];uchar4 *ex[3];
    auto none=[]{};
#define PACK(k,ns) q[k]=guarded<ushort>(BLOCKS*8);ex[k]=guarded<uchar4>(BLOCKS/4); \
    dispatch(BLOCKS/4,256,none,[&](const Ctx &c){ ns::sp_tile_pack((ns::block_mxfp4 *)raw,q[k],ex[k],c.pos); });
    PACK(0,old) PACK(1,flat) PACK(2,paired)
    CHECK(!memcmp(q[0],q[1],BLOCKS*16) && !memcmp(ex[0],ex[1],BLOCKS) && !memcmp(ex[0],ex[2],BLOCKS),"default layout changed");
    // Every weight, through the index expression of the prompt kernel.
    for(uint e=0;e<EXPERTS;e++) for(uint row=0;row<768;row++) for(uint col=0;col<4096;col++){
        uint k=col/32*32,ix[2]={0,col%32},base=(e*128+k/32)*768;
        uchar two=raw[(((size_t)e*768+row)*128+col/32)*17+1+col%16];
        uint want=col%32<16?two&15:two>>4,flat,pair;
        {
#include "off_flat.h"
        flat=off; }
        {
#include "off_paired.h"
        pair=off; }
        CHECK(((q[1][flat]>>(row%4*4))&15)==want && ((q[2][pair]>>(row%4*4))&15)==want,"packed weight %u %u %u",e,row,col);
    }
    float *x=guarded<float>(ROUTES*4096);uint *masks=guarded<uint>(ROUTES*128),*ord=guarded<uint>(ROUTES);
    old::Picks *p=guarded<old::Picks>(ROUTES/10);
    float4 *tmp=guarded<float4>(ROUTES*32*192),*tmp2=guarded<float4>(ROUTES*32*192);
    float *want=guarded<float>(ROUTES*768);
    float4 *got=guarded<float4>(ROUTES*192);
    unsigned long long active=0,compared=0,runs=0;
    for(uint i=0;i<ROUTES;i++) for(uint j=0;j<4096;j++){
        // Empty, dense, block-sparse, single column, extreme values, then 16% like the model.
        float v=value(),r=0;
        if(i==1) r=v;
        else if(i==2) r=rnd(2)?v:0;
        else if(i==3) r=j/32%3?0:v;
        else if(i==4) r=j%32==j/32%32?v:0;
        else if(i==5) r=rnd(8)?0:(float[]){-0.f,0x1p-149f,-0x1p-127f,0x1p100f,-0x1.8p60f,INFINITY,1}[rnd(rnd(40)?6-1:7)];
        else if(i>5) r=v>.68f?16*v*v:0;
        x[i*4096+j]=r;active+=i>5 && r!=0;
    }
    for(uint i=0;i<ROUTES;i++) p[i/10].ids[i%10]=rnd(EXPERTS);
    for(uint i=0;i<ROUTES;i++) ord[i]=i;
    for(uint i=ROUTES;i>1;i--){ uint j=rnd(i),t=ord[i-1];ord[i-1]=ord[j];ord[j]=t; }
    for(order=0;order<4;order++){
        dispatch(ROUTES*4096,256,none,[&](const Ctx &c){ old::sp_masks(x,masks,c.pos,c.l); });
        dispatch(ROUTES*3072,128,none,[&](const Ctx &c){ old::sp_dual_span(q[0],ex[0],x,masks,p,ord,tmp,c.pos); });
        dispatch(ROUTES*768*32,128,none,[&](const Ctx &c){ old::sp_join((float *)tmp,want,c.pos,c.l); });
        // The original on the other layout.
        dispatch(ROUTES*3072,128,none,[&](const Ctx &c){ paired::sp_dual_span(q[2],ex[2],x,masks,(paired::Picks *)p,ord,tmp2,c.pos); });
        CHECK(!memcmp(tmp,tmp2,ROUTES*32*192*16),"sp_dual_span with paired spans");
#define SPAN(k,ns) memset(tmp2,0xa5,ROUTES*32*192*16); \
        dispatch(ROUTES*3072,128,none,[&](const Ctx &c){ ns::sp_opt_span(q[k],ex[k],x,(ns::Picks *)p,ord,tmp2,c.pos,c.l); }); \
        CHECK(!memcmp(tmp,tmp2,ROUTES*32*192*16),"sp_opt_span " #ns);runs++;
#define TILE(k,ns) for(uint group=order?1024:32;group<=1024;group*=2){ \
        memset(got,0xa5,ROUTES*768*4); \
        dispatch(ROUTES*3*group,group,[]{ memset(ns::part,0x7f,sizeof ns::part); },[&](const Ctx &c){ \
            ns::sp_opt_tile(q[k],ex[k],x,(ns::Picks *)p,ord,got,c.l,c.group,c.sg,c.groups); }); \
        for(uint i=0;i<ROUTES*768;i++) CHECK(as_type<uint>(((float *)got)[i])==as_type<uint>(want[i]),"sp_opt_tile " #ns " group %u, route %u row %u: %a, %a",group,i/768,i%768,((float *)got)[i],want[i]); \
        compared+=ROUTES*768;runs++; }
        SPAN(1,flat) SPAN(2,paired) TILE(1,flat) TILE(2,paired)
    }
    printf("seed %s: %.1f%% active inputs, %llu fused runs, %llu outputs bit-identical\n",argc>1?argv[1]:"1",100.*active/((ROUTES-6)*4096),runs,compared);
    return 0;
}
