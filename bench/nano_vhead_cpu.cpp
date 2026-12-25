// CPU execution of nano_vhead.metal on the fiber emulator, with a model of
// matmul2d that hands every lane a shuffled set of elements. Checks codes and
// scales against a scalar packer, the integer products, and both rejection
// bounds |z - w.x| <= |y|*bound in FP64. With a dump: the whole graph on the
// real head, h6_cut and h6_merge included, against brute force BF16.
// argv: seed | seed gguf output gain | seed gguf output gain dump
#include "emulator.h"
#include <fcntl.h>
#include <thread>
typedef signed char schar;typedef schar char4 __attribute__((ext_vector_type(4)));typedef signed char int8_t;
typedef unsigned long ulong;
struct bfloat4 { ushort v[4];operator float4() const { float4 r;for(int i=0;i<4;i++) r[i]=as_type<float>((uint)v[i]<<16);return r; } };
static float dot4(float4 a,float4 b){ return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w; }
#define dot dot4
static float max(float a,float b){ return a>b?a:b; }
static float simd_max(float x){ Slot *s=meet('X',float4(x),0);float r=s[0].f.x;for(int i=1;i<32;i++) r=max(r,s[i].f.x);return r; }
static float4 abs(float4 x){ return vabsq_f32(x); }
static float4 floor(float4 x){ return vrndmq_f32(x); }
static uint simd_min(uint x){ Slot *s=meet('n',float4(0),x);uint r=~0u;for(int i=0;i<32;i++) r=s[i].u<r?s[i].u:r;return r; }
static uint min(uint a,uint b){ return a<b?a:b; }
static float simd_broadcast_first(float x){ return simd_broadcast(x,0); }
static float4 rint(float4 x){ return vrndnq_f32(x); }
static float4 clamp(float4 x,float a,float b){ return vminq_f32(vmaxq_f32(x,vdupq_n_f32(a)),vdupq_n_f32(b)); }
static uint64_t products;
// matmul2d: M x K int8 times N x K int4 (transposed right input).
template<class T> struct tag {};
struct int4b_format {};
template<class I,int R> struct dextents { int k,n;dextents(int a,int b):k(a),n(b){} };
struct tensor_inline;
template<class T,class S,class D> struct tensor4 { uchar *p;S s;tensor4(uchar *a,S b):p(a),s(b){}
    int at(uint row,int k) const { return (int)((p[(size_t)row*s.k/2+k/2]>>(k&1?4:0)&15)^8)-8; } };
struct tensor8 { int8_t *p;dextents<int,2> s;int at(uint row,int k) const { return p[(size_t)row*s.k+k]; } };
static tensor8 makeTensor(int8_t *p,dextents<int,2> s){ return {p,s}; }
struct matmul2d_descriptor { int m,n,k;bool tl,tr;constexpr matmul2d_descriptor(int a,int b,int c,bool d,bool e):m(a),n(b),k(c),tl(d),tr(e){} };
template<class T> constexpr T dynamic_length_v=-1;
struct execution_simdgroup;
static uint shuffleMul;
template<class T> struct Coop {
    int m,n;T v[16];
    int get_capacity() const { return 12; } // more than M*N/32: some elements are invalid
    int slot(int i) const { return self->c.l*12+i; }
    bool is_valid_element(int i) const { return slot(i)<m*n; }
    uint2 at(int i) const { uint p=(uint)slot(i)*shuffleMul%(uint)(m*n);return (uint2){p%n,p/n}; }
    uint2 get_multidimensional_index(int i) const { CHECK(is_valid_element(i),"index of an invalid element");return at(i); }
    T &operator[](int i){ return v[i]; }
};
template<const matmul2d_descriptor &D,class Scope> struct Matmul {
    template<class A,class B,class C> Coop<C> get_destination_cooperative_tensor(){ Coop<C> c={D.m,D.n,{}};for(auto &x:c.v) x=(C)0x5a5a5a5a;return c; }
    template<class A,class B> void run(A a,B b,Coop<int> &c){
        static_assert(!D.tl && D.tr);
        CHECK(a.s.k==b.s.k && a.s.n==D.m && b.s.n==D.n && a.s.k%32==0,"matmul extents");
        (void)meet('*',float4(0),0);
        for(int i=0;i<c.get_capacity();i++) if(c.is_valid_element(i)){
            uint2 e=c.at(i);long s=0;
            for(int k=0;k<a.s.k;k++){
                s+=(long)a.p[(size_t)e.y*a.s.k+k]*b.at(e.x,k);
            }
            CHECK(s==(int)s,"INT32 overflow");c.v[i]=(int)s;products++;
        }
    }
};
#define kernel static
#define device
#define constant const
#define threadgroup static
#define matmul2d Matmul
#define int4(...) Make<int4,int,4>::make(__VA_ARGS__)
#define uint4(...) Make<uint4,uint,4>::make(__VA_ARGS__)
template<class A> static float4 toFloat4(A a){ if constexpr(std::is_same_v<A,bfloat4>) return a;else return Make<float4,float,4>::make(a); }
#define float4(...) toFloat4(__VA_ARGS__)
#define uchar4(...) Make<uchar4,uchar,4>::make(__VA_ARGS__)
#define char4(...) Make<char4,schar,4>::make(__VA_ARGS__)
#define float2(...) Make<float2,float,2>::make(__VA_ARGS__)
#define FOR_UNROLL(x) for(x)
#define ID uint i
#define LANE ushort l
#define F float *
#define R const float *
#define GRID uint2 grid
#define constexpr static constexpr
#define tensor(...) TENSOR(__VA_ARGS__)
#include "screen.h"
#include "kernels.h"
#undef constexpr
#undef dot
enum { K=3072,ROWS=262144 };
static float value(ushort b){ return as_type<float>((uint)b<<16); }
static ushort bf(float x){ return as_type<uint>(x)>>16; }
// Scalar packer, one row. Returns the FP64 errors of both stages.
static void packRow(const ushort *w,const float *c,ushort *q,uint *rest,float2 *bound,float *fine){
    float v[K],peak=0;double n=0;
    for(uint k=0;k<K;k++){ v[k]=value(w[k])*c[k];peak=max(peak,fabsf(v[k]));n+=(double)v[k]*v[k]; }
    peak=max(peak,1e-20f);
    double best=INFINITY,d1=0,e1=0;float scale=0;
    for(int k=0;k<12;k++){
        float s=peak*(1.f-.06f*k)/7.f,inv=1/s;double d=0,e=0;
        for(uint j=0;j<K;j+=4){
            float4 x=vld1q_f32(v+j),a=x-s*clamp(rint(x*inv),-8.f,7.f),b=a-s*.25f*(clamp(floor(a*4.f*inv),-2.f,1.f)+.5f);
            d+=dot4(a,a);e+=dot4(b,b);
        }
        if(d+4.8*e<best){ best=d+4.8*e;scale=s;d1=d;e1=e; }
    }
    memset(q,0,K/2);memset(rest,0,K/4);
    for(uint k=0;k<K;k++){
        float z=fminf(fmaxf(rintf(v[k]/scale),-8),7),f=fminf(fmaxf(floorf((v[k]-scale*z)*4/scale),-2),1);
        q[k/4]|=((int)z&15)<<(k%4*4);
        uint j=k/4;
        rest[j/128*32+j%32]|=(uint)(f+2)<<(k%4*8+j/32%4*2);
    }
    *bound=(float2){scale,(float)(sqrt(d1)*1.004+sqrt(n)*.0025)};
    *fine=sqrt(e1)*1.001+sqrt(d1)*.002+sqrt(n)*.0022;
}
// Real balancing columns, as in nano_vhead.inc.
static std::vector<float> columns(int fd,size_t at,size_t gainAt){
    std::vector<float> g(K),c(K);std::vector<double> sum(K);std::vector<ushort> w(K);
    CHECK(pread(fd,g.data(),K*4,gainAt)==K*4,"gain");
    for(int r=0;r<1024;r++){ CHECK(pread(fd,w.data(),K*2,at+(size_t)r*256*K*2)==K*2,"read");for(int k=0;k<K;k++) sum[k]+=pow(value(w[k]),2); }
    double mean=0;
    for(int k=0;k<K;k++) mean+=(c[k]=sqrt(fabs(g[k])/sqrt(sum[k]/1024)))/(double)K;
    for(auto &v:c) v/=mean;
    return c;
}
static void whole(const char *path,size_t at,size_t gainAt,const char *dump,int part){
    int fd=open(path,O_RDONLY);
    size_t page=getpagesize(),off=at/page*page,bytes=(size_t)ROWS*K*2;
    char *map=(char *)mmap(NULL,bytes+at-off,PROT_READ,MAP_PRIVATE,fd,off);CHECK(map!=MAP_FAILED,"mmap");
    const ushort *w=(const ushort *)(map+at-off);
    std::vector<float> c=columns(fd,at,gainAt);
    std::vector<ushort> q((size_t)ROWS*768);std::vector<uint> rest((size_t)ROWS*192);std::vector<float2> bounds(ROWS);std::vector<float> fine(ROWS);
    auto each=[](auto f){ std::vector<std::thread> p;for(int t=0;t<8;t++) p.emplace_back([=]{ for(uint r=t;r<ROWS;r+=8) f(r); });for(auto &x:p) x.join(); };
    each([&](uint r){ packRow(w+(size_t)r*K,c.data(),&q[(size_t)r*768],&rest[(size_t)r*192],&bounds[r],&fine[r]); });
    FILE *f=fopen(dump,"rb");CHECK(f,"dump");
    std::vector<float> rec(12302),z((size_t)4*ROWS),exact(z.size()),y(4*K),cut(514*4),scale(4);std::vector<schar> digits(8*K);
    fseek(f,0,SEEK_END);const int cases=ftell(f)/(4*12302);
    auto none=[]{};order=0;
    for(int n=0;n<2;n++){
        fseek(f,(long)((part*2+n)*37%cases)*4*12302,SEEK_SET);CHECK(fread(rec.data(),4,12302,f)==12302,"dump read");
        const float *x=rec.data(),*margin=x+4*K+8;
        dispatch(128,128,none,[&](const Ctx &a){ vhead_quant((const float4 *)x,(const float4 *)c.data(),(float4 *)y.data(),(char4 *)digits.data(),scale.data(),a.pos,a.l); });
        each([&](uint r){ // vhead_four itself is checked on small matrices
            schar v[K];for(uint k=0;k<K;k++) v[k]=(schar)((q[(size_t)r*768+k/4]>>(k%4*4)&15)^8)-8;
            for(int t=0;t<4;t++){ int a=0,b=0;for(uint k=0;k<K;k++){ a+=v[k]*digits[t*K+k];b+=v[k]*digits[(t+4)*K+k]; }
                z[(size_t)t*ROWS+r]=(float)(a*128+b)*(bounds[r].x*scale[t]);
                // Lanes, then the reduction order the emulator uses for dense<1>.
                float s[32]={};const ushort *p=w+(size_t)r*K;
                for(uint j=0;j<768;j++) s[j%32]+=dot4(float4((bfloat4{p[4*j],p[4*j+1],p[4*j+2],p[4*j+3]})),vld1q_f32(x+t*K+4*j));
                for(int m=16;m;m/=2) for(int i=0;i<m;i++) s[i]+=s[i+m];
                exact[(size_t)t*ROWS+r]=s[0]; }
        });
        for(uint t=0;t<4;t++) dispatch(65536,256,none,[&](const Ctx &a){ h6_cut(z.data(),bounds.data(),y.data(),margin,cut.data(),(uint2){a.pos,t},a.l); });
        for(uint t=0;t<4;t++) dispatch(256,256,none,[&](const Ctx &a){ h6_merge(cut.data(),(const ushort4 *)w,(const float4 *)x,margin,(uint2){a.pos,t},a.l); });
        std::vector<float> first=z;
        dispatch(ROWS,128,none,[&](const Ctx &a){ vhead_exact((const ushort4 *)w,(const float4 *)x,z.data(),bounds.data(),cut.data(),rest.data(),(const float4 *)y.data(),fine.data(),a.pos,a.l); });
        uint stage2=0;
        for(uint r=0;r<ROWS;r++){ int any=0;for(int t=0;t<4;t++) any|=first[(size_t)t*ROWS+r]+cut[2*t]*bounds[r].y>=cut[2*t+1];stage2+=any; }
        printf("case %d: %u rows in stage 2, BF16 rows",(part*2+n)*37%cases,stage2);
        for(int t=0;t<4;t++){
            const float *e=&exact[(size_t)t*ROWS],*g=&z[(size_t)t*ROWS];
            float peak=-INFINITY;for(int r=0;r<ROWS;r++) peak=max(peak,e[r]);
            float lo=fmaf(margin[0],margin[1],peak);uint left=0,need=0;
            for(int r=0;r<ROWS;r++){
                left+=g[r]!=-INFINITY;need+=e[r]>=lo;
                CHECK(g[r]==e[r] || (g[r]==-INFINITY && e[r]<lo),"input %d token %d: %g, exact %g, cutoff %g",t,r,g[r],e[r],lo);
            }
            printf(" %u (needed %u, before %u)",left,need,((uint *)rec.data())[4*K+10+t]);
        }
        puts("");
    }
}
int main(int argc,char **argv){
    stacks=(char *)mmap(NULL,1024*STACK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    if(argc==6){ whole(argv[2],strtoull(argv[3],0,10),strtoull(argv[4],0,10),argv[5],atoi(argv[1]));return 0; }
    rng^=(argc>1?atoi(argv[1]):1)*0x9e3779b97f4a7c15ULL;
    int real=argc>4;
    const uint rows=256;
    std::vector<ushort> w(rows*K);
    auto unit=[]{ return ((int)rnd(1<<20)-(1<<19))*0x1p-19f; };
    int fd=real?open(argv[2],O_RDONLY):-1;
    std::vector<float> c(K);
    for(auto &v:c) v=1+.75f*unit();
    if(real) c=columns(fd,strtoull(argv[3],0,10),strtoull(argv[4],0,10));
    for(uint r=0;r<rows;r++){
        ushort *v=w.data()+r*K;
        if(real){ size_t n=K*2;CHECK(pread(fd,v,n,strtoull(argv[3],0,10)+(size_t)rnd(ROWS)*n)==(ssize_t)n,"read");continue; }
        for(uint k=0;k<K;k++){
            float a=.02f*(unit()+unit()+unit());
            switch(r%8){
                case 1: if(k%509==3) a*=40;break;
                case 2: a=0;break;
                case 3: a=k&1?-.07f:.07f;break;
                case 4: a=-.07f;break;
                case 5: a*=0x1p-40f;break;
                case 6: if(k!=r) a=0;break;
            }
            v[k]=bf(a);
        }
    }
    std::vector<ushort> codes(rows*768+1,0x5a5a);std::vector<uint> rest(rows*192+1,0x5a5a5a5a);
    std::vector<float2> bounds(rows+1);std::vector<float> fine(rows+1,-7);
    auto none=[]{};
    double worst=0,worst2=0,loose=0,loose2=0;uint64_t compared=0;
    for(order=0;order<4;order+=3){
        dispatch(rows*32,128,none,[&](const Ctx &a){ vhead_pack((const bfloat4 *)w.data(),(const float4 *)c.data(),codes.data(),rest.data(),bounds.data(),fine.data(),a.pos,a.l); });
        CHECK(codes[rows*768]==0x5a5a && rest[rows*192]==0x5a5a5a5a && fine[rows]==-7,"pack overrun");
        for(uint r=0;r<rows;r++){
            float s=bounds[r].x;CHECK(s>0 && std::isfinite(s),"scale");
            double n=0,d=0,e=0;
            for(uint k=0;k<K;k++){
                float v=value(w[r*K+k])*c[k];
                int z=(int)fminf(fmaxf(rintf(v/s),-8),7),f=(int)fminf(fmaxf(floorf((v-s*z)*4.f/s),-2),1);
                uint j=k/4;
                int code=(int)(((codes[r*768+j]>>(k%4*4))&15)^8)-8,more=(int)(rest[r*192+j/128*32+j%32]>>(k%4*8+j/32%4*2)&3)-2;
                CHECK(code==z && more==f,"row %u weight %u: codes %d %d, expected %d %d",r,k,code,more,z,f);
                n+=(double)v*v;d+=pow(v-(double)s*z,2);e+=pow(v-(double)s*(z+(f+.5)/4),2);
            }
            n=sqrt(n);d=sqrt(d);e=sqrt(e);
            CHECK(bounds[r].y>=d+.00171*(n+d)+.0005*n && fine[r]>=e+.00171*(n+d)+.0003*n,"row %u: bounds %g %g, errors %g %g",r,bounds[r].y,fine[r],d,e);
            if(n && (real || r%8==0)){ loose=fmax(loose,bounds[r].y/n);loose2=fmax(loose2,fine[r]/n); }
        }
        for(int kind=0;kind<6;kind++){
            std::vector<float> x(4*K),y(4*K+1,-7),scale(5,-7);std::vector<schar> digits(8*K+1,99);
            for(uint t=0;t<4;t++) for(uint k=0;k<K;k++){
                const ushort *row=w.data()+(size_t)(t*41+kind)%rows*K;
                x[t*K+k]=kind==0?unit():kind==1?(value(row[k])>0?3.f:-3.f):kind==2?(k==77+t?500.f:unit()):kind==3?0:kind==4?value(row[k])*20+unit()*.2f:unit()*0x1p30f;
            }
            dispatch(128,128,none,[&](const Ctx &a){ vhead_quant((const float4 *)x.data(),(const float4 *)c.data(),(float4 *)y.data(),(char4 *)digits.data(),scale.data(),a.pos,a.l); });
            CHECK(digits[8*K]==99 && scale[4]==-7 && y[4*K]==-7,"quant overrun");
            double n[4]={};
            for(uint t=0;t<4;t++){
                double d=0;
                for(uint k=0;k<K;k++){
                    CHECK(y[t*K+k]==x[t*K+k]/c[k],"balanced input");
                    double v=y[t*K+k],e=v-(double)scale[t]*(128*digits[t*K+k]+digits[(t+4)*K+k]);n[t]+=v*v;d+=e*e;
                }
                n[t]=sqrt(n[t]);
                CHECK(sqrt(d)<=.00171*n[t]+1e-30,"input residual %g of %g",sqrt(d),n[t]);
            }
            std::vector<float> z((size_t)4*ROWS,-7),want(4*rows);std::vector<double> refined(4*rows);
            shuffleMul=(uint[]){1,37,101,255}[rnd(4)];
            dispatch(rows,32,none,[&](const Ctx &a){ vhead_four((uchar *)codes.data(),bounds.data(),digits.data(),scale.data(),z.data(),a.group,a.l); });
            for(uint t=0;t<4;t++) for(uint r=0;r<ROWS;r++){
                float got=z[(size_t)t*ROWS+r];
                if(r>=rows){ CHECK(got==-7,"stray write");continue; }
                double s=0,m=0;long hi=0,lo=0;
                for(uint k=0;k<K;k++){
                    s+=(double)value(w[r*K+k])*x[t*K+k];uint j=k/4;
                    m+=(double)((int)(rest[r*192+j/128*32+j%32]>>(k%4*8+j/32%4*2)&3)-1.5)*y[t*K+k];
                }
                for(uint k=0;k<K;k++){ int v=(int)((codes[r*768+k/4]>>(k%4*4)&15)^8)-8;hi+=v*digits[t*K+k];lo+=v*digits[(t+4)*K+k]; }
                CHECK(got==(float)(hi*128+lo)*(bounds[r].x*scale[t]),"kind %d input %u row %u: matrix score",kind,t,r);
                refined[t*rows+r]=m=got+m*bounds[r].x/4;
                CHECK(fabs(got-s)<=n[t]*bounds[r].y && fabs(m-s)<=n[t]*fine[r],"kind %d input %u row %u: %g %g vs %g, bounds %g %g",kind,t,r,got,m,s,n[t]*bounds[r].y,n[t]*fine[r]);
                if(n[t]*bounds[r].y>0){ worst=fmax(worst,fabs(got-s)/(n[t]*bounds[r].y));worst2=fmax(worst2,fabs(m-s)/(n[t]*fine[r])); }
                compared++;
            }
            // Stages 2 and 3 with thresholds inside the score range.
            std::vector<float> first=z,cut(8);
            for(uint t=0;t<4;t++){ cut[2*t]=n[t]*1.001;uint r=rnd(rows);cut[2*t+1]=first[(size_t)t*ROWS+r]+(rnd(3)?1:0)*cut[2*t]*fine[r]; }
            dispatch(rows,128,none,[&](const Ctx &a){ vhead_exact((const ushort4 *)w.data(),(const float4 *)x.data(),z.data(),bounds.data(),cut.data(),rest.data(),(const float4 *)y.data(),fine.data(),a.pos,a.l); });
            dispatch(rows*32,128,none,[&](const Ctx &a){ dense<4>((const uint[]){K,rows,rows},(const ushort4 *)w.data(),(const float4 *)x.data(),want.data(),a.pos/32,a.l); });
            for(uint t=0;t<4;t++) for(uint r=0;r<ROWS;r++){
                float got=z[(size_t)t*ROWS+r];
                if(r>=rows){ CHECK(got==-7,"stray write");continue; }
                float e=want[t*rows+r];
                CHECK(got==e || (got==-INFINITY && e<cut[2*t+1]),"kind %d input %u row %u: kept %g, exact %g, threshold %g",kind,t,r,got,e,cut[2*t+1]);
                double a=first[(size_t)t*ROWS+r]+cut[2*t]*bounds[r].y-cut[2*t+1],b=refined[t*rows+r]+cut[2*t]*fine[r]-cut[2*t+1],near=1e-5*(cut[2*t]+fabs(cut[2*t+1]))+1e-30;
                if(fabs(a)>near && fabs(b)>near) CHECK((got!=-INFINITY)==(a>0 && b>0),"kind %d input %u row %u: wrong survivor, margins %g %g",kind,t,r,a,b);
            }
        }
    }
    printf("%s seed %s: %llu scores within both bounds (closest %.3f, %.3f), widest ordinary bounds %.3f %.3f of |v|, %llu exact products\n",
           real?"real rows,":"synthetic,",argc>1?argv[1]:"1",(unsigned long long)compared,worst,worst2,loose,loose2,(unsigned long long)products);
}
