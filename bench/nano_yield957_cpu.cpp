// CPU execution of mtp_tile_stats and mtp_yield1..3 on the fiber emulator
// against a direct FP64 implementation: candidates, their probabilities, the
// three shape decisions, the tree they describe, and tree_accept on it.
#include "emulator.h"
#undef CHECK
#define CHECK(ok,...) do{ if(!(ok)){ fprintf(stderr,"nano_yield957: " __VA_ARGS__);fputc('\n',stderr);exit(1); } }while(0)
#include <algorithm>
#include <map>
static float max(float a,float b){ return a>b?a:b; }
static float min(float a,float b){ return a<b?a:b; }
static uint min(uint a,uint b){ return a<b?a:b; }
static float clamp(float x,float a,float b){ return x<a?a:x>b?b:x; }
static float rsqrt(float x){ return 1.f/sqrtf(x); }
static float simd_max(float x){ Slot *s=meet('X',float4(x),0);float r=s[0].f.x;for(int i=1;i<32;i++) r=max(r,s[i].f.x);return r; }
static uint simd_min(uint x){ Slot *s=meet('n',float4(0),x);uint r=~0u;for(int i=0;i<32;i++) r=min(r,s[i].u);return r; }
static float prefix(float x,int self_){ int l=self->c.l;Slot *s=meet('p',float4(x),0);float r=0;for(int i=0;i<l+self_;i++) r+=s[i].f.x;return r; }
static float simd_prefix_exclusive_sum(float x){ return prefix(x,0); }
static float simd_prefix_inclusive_sum(float x){ return prefix(x,1); }
static float simd_shuffle(float x,ushort lane){ return simd_broadcast(x,lane); }
static bool distinct(uint t,uint4 id){ return t!=id.x && t!=id.y && t!=id.z; }
#define kernel static
#define device
#define constant const
#define threadgroup static
#define thread
#define float4(...) Make<float4,float,4>::make(__VA_ARGS__)
#define uint2(...) Make<uint2,uint,2>::make(__VA_ARGS__)
#define ID uint i
#define LANE ushort l
#define F float *
#define R const float *
#include "kernels.h"
#undef float4
#undef uint2
#undef device
#undef thread
#undef kernel
enum { SHORT=65536 };
static std::vector<float> z(SHORT),hz(256);
static uint high[257],ctl[48],y[512],p[1026*2],nexts[8];
static MtpTileStat tiles[64];
struct Cand { uint id;double cdf,p,v; };
static double band(double a,double p,double v){ double b=a+p;return .5*(b/sqrt(b*b+v)-a/sqrt(a*a+v)); }
static double value(double cdf,double p,double u,double temp,bool root){
    if(!(p>0)) return 0;
    if(temp<=0) return p<1?p:1;
    double a=cdf-u,x[4]={band(a,p,.0003),band(a,p,.04),band(a,p,.15),p};
    static const double w[2][5]={{.092,.064,.326,.218,.257},{.1,.12,.27,.22,.259}};
    double s=w[root][4]*p*p*p*p;for(int i=0;i<4;i++) s+=w[root][i]*x[i];
    return s<0?0:s>1?1:s;
}
// Top three in (score, lowest ID) order and the token whose mass covers u.
static std::vector<Cand> reference(double temp,double cut,double u,bool root,bool &edge){
    std::vector<std::pair<double,uint>> all;
    for(uint i=0;i<SHORT;i++) all.push_back({z[i],i});
    for(uint i=0;i<high[0];i++) all.push_back({hz[i],high[i+1]});
    auto top=all;
    std::partial_sort(top.begin(),top.begin()+3,top.end(),[](auto a,auto b){return a.first>b.first || (a.first==b.first && a.second<b.second);});
    // As in CDF3: a tile's sum drops its tail relative to the tile's own top.
    double t=temp>.85?temp:.85,Z=0,run=0;cut=temp>0 && std::isfinite(cut)?(cut>-8?cut:-8):-8;
    auto mass=[&](double v,double m){ double d=(v-m)/t;return d>=cut?exp(d):0; };
    const double peak=top[0].first;
    double sums[65]={0};
    for(int g=0;g<64;g++){
        double m=*std::max_element(z.begin()+g*1024,z.begin()+g*1024+1024);
        for(int i=0;i<1024;i++) sums[g]+=mass(z[g*1024+i],m);
        sums[g]*=mass(m,peak);
    }
    for(uint i=0;i<high[0];i++) sums[64]+=mass(hz[i],peak);
    for(double v:sums) Z+=v;
    std::vector<Cand> c(4,Cand{~0u,0,0,0});
    for(int k=0;k<3;k++) c[k].id=top[k].second;
    bool found=!(temp>0);
    for(int g=0;g<65;g++){
        double in=run,target=u*Z;
        bool here=!found && sums[g]>0 && run+sums[g]>=target;
        if(!found && sums[g]>0 && fabs((run+sums[g]-target)/Z)<3e-6) edge=true;
        size_t from=g<64?g*1024:SHORT,to=g<64?from+1024:all.size();
        for(size_t i=from;i<to;i++){
            auto &a=all[i];double m=mass(a.first,peak);
            for(int k=0;k<3;k++) if(c[k].id==a.second){c[k].cdf=in/Z;c[k].p=m/Z;}
            if(here && !found && m>0 && in+m>=target){
                found=true;
                if(fabs(in/Z-u)<3e-6 || fabs((in+m)/Z-u)<3e-6) edge=true;
                if(a.second!=c[0].id && a.second!=c[1].id && a.second!=c[2].id) c[3]={a.second,in/Z,m/Z,0};
            }
            in+=m;
        }
        if(here) found=true; // the rest of the tile was cut: no fourth candidate
        run+=sums[g];
    }
    for(auto &a:c) a.v=value(a.cdf,a.p,u,temp,root);
    return c;
}
static float gauss(){ float s=0;for(int i=0;i<6;i++) s+=rnd(1<<20)/float(1<<20);return (s-3)*1.4142f; }
static void scores(float peak,float gap){
    for(auto &v:z) v=4*gauss()-6;
    for(auto &v:hz) v=4*gauss()-6;
    for(int k=0;k<3+(int)rnd(12);k++) z[rnd(8)?rnd(SHORT):rnd(16)]=peak-gap*k*(rnd(1000)/1000.f);
    if(high[0] && rnd(2)) hz[rnd(high[0])]=peak+(rnd(3)-1.f)*gap*.5f;
    if(rnd(4)==0){ uint a=rnd(SHORT);z[a]=z[rnd(SHORT)];z[(a+1024*rnd(64))%SHORT]=z[a]=peak; } // ties
}
static float word(uint i){ return as_type<float>(y[i]); }
static bool near(double a,double b,double e){ return fabs(a-b)<=e; }
int main(int argc,char **argv){
    int seed=argc>1?atoi(argv[1]):1;rng^=seed*0x9e3779b97f4a7c15ULL;for(int i=0;i<20;i++) rnd(2);
    stacks=(char *)mmap(NULL,1024*STACK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    auto none=[]{};
    std::map<int,uint> shapes;uint edges=0,crossings=0,highPicks=0,stale=0;
    const int cases=argc>2?atoi(argv[2]):150;
    for(int c=0;c<cases;c++){
        order=c%4;
        const uint pos=c%5?rnd(60000):rnd(3);
        const float temp=c%6==5?0.f:c%6==4?.3f:c%6==3?1.7f:1.f,minp=c%7==6?-INFINITY:logf(.005f);
        memset(ctl,0,sizeof ctl);ctl[2]=as_type<uint>(temp);ctl[3]=as_type<uint>(minp);
        ctl[0]=c%5; // rows already drawn for: the draft continues after them
        for(int d=0;d<8;d++) ctl[4+d]=as_type<uint>((rnd(1<<24)+1)/float(1<<24));
        float u[4];for(int d=0;d<4;d++) u[d]=as_type<float>(ctl[4+ctl[0]+d]);
        high[0]=c%3==0?0:c%3==1?1+rnd(20):128;
        for(uint i=0,at=SHORT;i<high[0];i++) high[i+1]=at+=1+rnd(1400);
        for(auto &w:y) w=0xdeadbeef;
        const uint mask=c%9==8?1+rnd(2):3;
        const float cost=.08f,second=.45f,third=.55f;
        y[0]=mask;y[1]=as_type<uint>(cost);y[2]=as_type<uint>(second);y[3]=as_type<uint>(third);y[8]=y[9]=0;
        for(int i=0;i<96;i++) y[64+i]=1+rnd(5000);
        // CPU words of nano_mtp_propose; tokens of the last cycle remain.
        memset(p,0x7f,sizeof p);
        p[0]=17;for(int d=0;d<4;d++){ p[2*d+1]=pos+d;if(d) p[2*d]=1000+d; }
        const uint rows[16]={0,0,0,1,1,2,0,1,0,0,4,0,36,0,12,0};memcpy(p+32,rows,sizeof rows);
        p[1024]=4;p[1025]=2;
        for(auto &w:nexts) w=0x55555555;nexts[0]=17;nexts[1]=pos-1;
        // Expected machine state
        uint tok[4]={17,0,0,0},parent[4]={0,0,0,0};
        double pick=0,leaf=0,both=0;uint opened=1,outcome=0;bool edge=false;
        const float conf=c%4==0?1.f:c%4==1?6.f:c%4==2?12.f:3.f;
        uint before[48];memcpy(before,ctl,sizeof ctl);
        for(uint r=0;r<3;r++){
            const bool flat=r==2 && c%4==2 && c%3;
            scores(8.f+rnd(8),flat?.1f:r==0?conf:conf*1.5f);
            if(flat) for(int k=0;k<400;k++) z[rnd(SHORT)]=8+rnd(1000)*1e-3f; // nothing stands out
            if(c%4==2 && temp>0 && !flat){ // likely chain: u within the peak's mass
                uint best=std::max_element(z.begin(),z.end())-z.begin();z[best]+=9;
            }
            for(auto &t:tiles) memset(&t,0x7f,sizeof t);
            dispatch(SHORT/4,256,[]{},[&](const Ctx &a){ mtp_tile_stats(z.data(),ctl,tiles,a.pos,a.l); });
            if(r==2 && opened==2 && c%5==2){ leaf=.5f;y[11]=as_type<uint>(.5f); } // a strong older leaf
            uint old[512];memcpy(old,y,sizeof y);uint oldp[64];memcpy(oldp,p,sizeof oldp);
            auto run=[&](const Ctx &a){
                (r==0?mtp_yield1:r==1?mtp_yield2:mtp_yield3)(tiles,(uint2 *)nexts,(uint2 *)p,z.data(),ctl,y,high,hz.data(),a.l); };
            dispatch(32,32,none,run);
            if(r && opened!=r){ // must be inert when its arguments were stale
                CHECK(!memcmp(old,y,sizeof y) && !memcmp(oldp,p,sizeof oldp),"closed pass %u wrote",r);
                stale++;continue;
            }
            auto e=reference(temp,minp,u[r],r==0,edge);
            if(edge){edges++;break;}
            if(e[3].id!=~0u) crossings++;
            highPicks+=e[0].id>=SHORT;
            for(int k=0;k<4;k++){
                uint id=y[16+8*r+k];
                CHECK(id==(e[k].id==~0u?262144u:e[k].id),"case %d pass %u candidate %d: %u, not %u",c,r,k,id,e[k].id);
                CHECK(near(word(20+8*r+k),e[k].v,3e-5),"case %d pass %u value %d: %.7f, not %.7f",c,r,k,word(20+8*r+k),e[k].v);
            }
            // From here on use the kernel's own rounded values for comparisons.
            float v[4];for(int k=0;k<4;k++) v[k]=word(20+8*r+k);
            std::vector<int> s={1,2};if(e[3].id!=~0u) s.push_back(3);
            std::stable_sort(s.begin(),s.end(),[&](int a,int b){return v[a]>v[b];});
            if(r==0){
                bool wide=(mask&1) && v[s[1]]+cost>v[0]*second;
                pick=v[0];leaf=v[s[0]];tok[1]=e[0].id;tok[3]=e[s[0]].id;
                tok[2]=e[s[1]].id;parent[2]=0;
                opened=wide?0:1;outcome=wide?1:0;
                CHECK(nexts[2]==e[0].id && nexts[3]==pos,"next row 1");
            }else if(r==1){
                tok[2]=e[0].id;parent[2]=1;
                if((float)pick*v[s[0]]>(float)leaf){tok[3]=e[s[0]].id;parent[3]=1;leaf=(float)pick*v[s[0]];}
                both=(float)pick*v[0];
                opened=(mask&2) && (float)both*third>(float)leaf+cost?2:1;outcome=opened==2?5:2;
                CHECK(nexts[4]==e[0].id && nexts[5]==pos+1,"next row 2");
            }else{
                int b=0;for(int k=1;k<4;k++) if(e[k].id!=~0u && v[k]>v[b]) b=k;
                outcome=3;opened=3;
                if((float)both*v[b]>(float)leaf){tok[3]=e[b].id;parent[3]=2;outcome=4;}
            }
            CHECK(y[8]==opened && y[9]==outcome,"case %d pass %u: opened %u outcome %u, not %u %u",c,r,y[8],y[9],opened,outcome);
            for(uint q=r;q<2;q++) for(uint k=0;k<48;k++){
                const uint *a=y+160+144*q+3*k;bool on=q==r && opened==r+1;
                CHECK(a[0]==(on?y[64+48*q+k]:0) && a[1]==1 && a[2]==1,"indirect arguments");
            }
            // After every pass the four rows are a complete, valid tree.
            uint depth[4]={0},anc[4]={0};
            for(uint d=1;d<4;d++){
                depth[d]=depth[parent[d]]+1;anc[d]=anc[parent[d]]|d<<(2*depth[d]);
                CHECK(parent[d]<d && p[2*d]==tok[d] && p[2*d]<262144 && p[2*d+1]==pos+d,"row %u token",d);
                CHECK(p[32+2*d]==parent[d] && p[33+2*d]==depth[d] && p[40+2*d]==anc[d] && !p[41+2*d],"case %d pass %u row %u: parent %u depth %u path %u",c,r,d,p[32+2*d],p[33+2*d],p[40+2*d]);
                for(uint q=1;q<d;q++) CHECK(parent[q]!=parent[d] || tok[q]!=tok[d],"equal siblings");
            }
        }
        CHECK(!memcmp(before,ctl,sizeof ctl) && p[0]==17 && p[1]==pos && p[1024]==4,"target words changed");
        if(edge) continue;
        shapes[outcome]++;
        // tree_accept must follow every node of this tree.
        for(uint node=1;node<4;node++){
            uint path[4],n=0;for(uint q=node;q;q=parent[q]) path[n++]=q;
            uint t[48]={0};t[1]=~0u;for(uint q=0;q<4;q++) t[32+q]=262143;
            uint at=0;for(uint k=n;k-->0;){t[32+at]=tok[path[k]];at=path[k];}
            tree_accept((const uint2 *)p,t);
            CHECK(t[24]==n+1 && t[0]==n+1 && t[19+t[24]]==node,"tree_accept: %u rows to node %u",t[24],node);
        }
    }
    printf("seed %d: %d cases, wide %u fork %u kept %u deep %u; %u u-crossings, %u high picks, %u closed passes, %u on a CDF edge\n",
           seed,cases,shapes[1],shapes[2],shapes[3],shapes[4],crossings,highPicks,stale,edges);
    CHECK(cases<150 || (shapes[1] && shapes[2] && shapes[3] && shapes[4] && crossings && highPicks && stale && edges<(uint)cases/8),"weak case mix");
}
