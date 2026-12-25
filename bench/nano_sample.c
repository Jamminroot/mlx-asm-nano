// Differential test of the Nano CPU sampler against the original C/vDSP code.
// clang -O3 -Wall -Wextra -framework Accelerate bench/nano_sample.c \
//     src/aarch64/nano_{draw,ties,exp,log,zip,sample}.S -o /tmp/nano-sample && /tmp/nano-sample
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static void require(int ok,const char *msg){ if(!ok){ fprintf(stderr,"%s\n",msg);exit(1); } }
// Add -DNANO_TIES_COMPARE and bench/nano_ties_scalar.S for paired timing.
#ifdef NANO_TIES_COMPARE
#define nano_ties compareTies
static unsigned scalar,calls;
#endif
#include "../src/metal/nano_sample.inc"
#ifdef NANO_TIES_COMPARE
#undef nano_ties
extern unsigned nano_ties(Candidate *,unsigned,unsigned);
extern unsigned nano_ties_scalar(Candidate *,unsigned,unsigned);
unsigned compareTies(Candidate *c,unsigned n,unsigned rank){
    calls++;
    return scalar?nano_ties_scalar(c,n,rank):nano_ties(c,n,rank);
}
#endif
enum { V=262144 };
static int descending(const void *a,const void *b){
    float x=((const Candidate *)a)->p,y=((const Candidate *)b)->p;
    return (y>x)-(y<x);
}
static unsigned oldSample(float *z,const int32_t *ids,unsigned pos,const Sampling *s,uint64_t *rng,
                          unsigned *at,float *mass){
    float peak,penalty=s->penalty;
    if(penalty>0 && penalty!=1){
        static unsigned seen[V],epoch;
        if(!++epoch){ memset(seen,0,sizeof seen); epoch++; }
        for(unsigned i=pos-MIN(pos,s->window);i<pos;i++){
            unsigned t=ids[i];
            if(seen[t]==epoch) continue;
            seen[t]=epoch;
            z[t]=z[t]>0?z[t]/penalty:z[t]*penalty;
        }
    }
    vDSP_Length best=0;
    vDSP_maxvi(z,1,&peak,&best,V);
    require(isfinite(peak),"invalid logits");
    *at=best;*mass=1;
    float temp=s->temp;
    if(temp<=0) return (unsigned)best;
    static Candidate pool[V];
    unsigned n=0,k=s->topK;
    float cutoff=peak+temp*logf(s->minP);
    for(unsigned i=0;i<V;i++) if(z[i]>=cutoff)
        pool[n++]=(Candidate){i,expf((z[i]-peak)/temp)};
    float top=s->topP;
    if(k || top<1) qsort(pool,n,sizeof(*pool),descending);
    if(k && k<n) n=k;
    float total=0;
    for(unsigned i=0;i<n;i++) total+=pool[i].p;
    *mass=total;
    if(top<1){
        float bound=total*top; total=0;
        for(unsigned i=0;i<n;i++) if((total+=pool[i].p)>=bound){ n=i+1; break; }
    }
    *rng=*rng*6364136223846793005ULL+1442695040888963407ULL;
    float pick=(*rng>>32)*0x1p-32*total;
    for(unsigned i=0;i<n;i++) if((pick-=pool[i].p)<=0) return pool[i].id;
    return (unsigned)best;
}
static uint64_t state=20261223;
static uint32_t rnd(void){ state=state*6364136223846793005ULL+1442695040888963407ULL;return state>>32; }
static float uni(void){ return (rnd()>>8)*0x1p-24f; }
static double now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }
static float base[V],a[V],b[V];
static int32_t history[65536];
extern unsigned nano_suffix(const int32_t *,unsigned,unsigned *,unsigned);
static void checkSuffix(void){
    uint64_t saved=state;
    unsigned counts[9]={};
    for(unsigned j=0;j<40000;j++){
        unsigned pos=j<256?j:j%128==0?65535:rnd()%512;
        unsigned budget=4+rnd()%9,alphabet=1+rnd()%256;
        for(unsigned i=0;i<=pos;i++) history[i]=rnd()%alphabet;
        if(pos>=12 && j%3){
            unsigned dist=3+rnd()%(pos-4);
            unsigned n=5+rnd()%40;
            if(n>pos+1-dist) n=pos+1-dist;
            for(unsigned t=pos+1-n;t<=pos;t++) history[t]=history[t-dist];
        }
        unsigned best=4,width=0,want[8]={(unsigned)history[pos]},got[9]={(unsigned)history[pos]};
        if(pos>=7) for(unsigned k=pos-3;k>=4;k--){
            unsigned n=0;
            while(n<=k && n<32 && history[k-n]==history[pos-n]) n++;
            if(n<=best) continue;
            best=n;
            width=n>=12 && k+7<=pos && budget>=8?8:4;
            for(unsigned t=1;t<width;t++) want[t]=history[k+t];
            if(best==32) break;
        }
        require(nano_suffix(history,pos,got,budget)==width && !memcmp(want,got,width*4) &&
                !got[8],"suffix lookup");
        NanoPlan plan;
        unsigned flags=j&31,available=j%13;
        if(available>=4) available=budget;
        nano_plan(history,pos,pos+available,1,flags,&plan);
        unsigned eligible=(flags&1) && available>=4;
        unsigned copy=eligible?width:0,spec=eligible && (copy || (flags&2));
        unsigned rows=copy?copy:spec?4:1;
        unsigned cycles=spec && !copy && (flags&4)?1+!!((flags&8) && available>=8):0;
        require(plan.spec==spec && plan.copy==copy && plan.width==rows && plan.draws==rows &&
                plan.cycles==cycles && plan.graph==(rows==1?0:rows==4?3:4) &&
                plan.prepareUntil==((flags&16) && !(flags&2)?pos+available:0) &&
                !memcmp(want,plan.path,copy?4*copy:4),"decode plan");
        counts[width]++;
    }
    state=saved;
    printf("suffix: %u misses, %u four-row, %u eight-row paths exact\n",counts[0],counts[4],counts[8]);
}
static void checkLinear(void){
    float temps[]={0,.79f,nextafterf(.8f,0),.8f,1,nextafterf(1,2),10};
    for(unsigned i=0;i<sizeof temps/sizeof *temps;i++)
    for(unsigned flags=0;flags<16;flags++) for(unsigned opts=0;opts<4;opts++)
    for(unsigned limit=31;limit<=32;limit++) for(unsigned prompt=8191;prompt<=8192;prompt++){
        Sampling cfg={temps[i],.005f,opts&1?.95f:1,1,opts&2?20:0,64};
        int tree=(flags&1) && (cfg.temp<=0 || (cfg.topP==1 && !cfg.topK));
        int draft=(flags&6)==6 && (!(flags&8) ||
            (limit>=32 && prompt<8192 && (tree?cfg.temp<=1:cfg.temp<.8f)));
        require(nano_policy(&cfg,flags,limit,prompt)==(unsigned)(tree+2*draft),"tree policy crossover");
    }
    static float logits[8][V];
    unsigned path[8],ctl[48]={0},params[1027];
    uint64_t seeds[9],rng=43;
    volatile int cancel=0;
    Sampling s={0,.005f,1,1,0,0};
    LinearDraw ctx={logits[0],history,&s,&rng,&cancel,2,0,0,0};
    for(unsigned j=0;j<8;j++){
        path[j]=100+j;
        logits[j][101+j]=9;
    }
    for(unsigned w=1;w<=8;w++) for(unsigned stop=1;stop<=w;stop++){
        unsigned old=stop<w?path[stop]:0;
        if(stop<w) path[stop]=7;
        memset(history,0,64);
        require(nano_linear(&ctx,3,path,w,NULL)==stop && history[3+stop]==0,"rejected suffix escaped");
        for(unsigned j=0;j<stop;j++) require(history[3+j]==101+(int)j,"wrong accepted row");
        if(stop<w) path[stop]=old;
        ctx.eos=100+stop;
        require(nano_linear(&ctx,3,path,w,NULL)==stop,"EOS advancement");
        ctx.eos=2;
        cancel=1;
        require(nano_linear(&ctx,3,path,w,NULL)==1,"cancel advancement");
        cancel=0;
    }
    for(unsigned j=0;j<=8;j++) seeds[j]=1000+j;
    for(unsigned n=1;n<=8;n++){
        ctl[0]=n;
        for(unsigned j=0;j<n;j++) ctl[12+j]=10+j;
        require(nano_commit_ids(history,ctl,n,&rng,seeds)==n && rng==seeds[n],"GPU RNG advancement");
        for(unsigned j=0;j<n;j++) require(history[j]==10+(int)j,"GPU history");
        ctl[11+n]=V;
        history[0]=-1;rng=17;
        require(!nano_commit_ids(history,ctl,n,&rng,seeds) && rng==17 && history[0]==-1,"partial invalid GPU commit");
    }
    for(unsigned n=1;n<=512;n++){
        for(unsigned i=0;i<n;i++) history[i]=V-i-1;
        memset(params,0xff,sizeof params);
        nano_params(params,history,65536-n,n,n<=8);
        for(unsigned i=0;i<n;i++) require(params[2*i]==V-i-1 && params[2*i+1]==65536-n+i,"GPU parameter order");
        require(params[1024]==n && params[1025]==(n<=8) && params[1026]==~0u &&
                (n==512 || params[2*n]==~0u),"GPU parameter bounds");
    }
    puts("linear: rejection, EOS, cancellation, GPU commits and 512 parameter widths exact");
}
static void fill(unsigned kind){
    for(unsigned i=0;i<V;i++){
        float g=0;
        for(unsigned j=0;j<4;j++) g+=uni()-.5f;
        base[i]=kind==4?-INFINITY:kind==5?3:g*5;
        if(kind==1) base[i]=rintf(base[i]*2)/2;       // heavy ties
        if(kind==2) base[i]=g*.001f+1;                 // almost flat
    }
    unsigned hot=kind==5?0:1+rnd()%300;
    for(unsigned j=0;j<hot;j++){
        float v=8+12*uni();
        base[rnd()%V]=kind==1 || kind==4?rintf(v):v;
    }
    if(kind==3) for(unsigned i=0;i<V;i++) base[i]-=40; // all negative
}
static void checkTopK(void){
    static float tmp[V+1],out[V],ref[V];
    unsigned checks=0;
    for(unsigned tail=0;tail<64;tail++){
        unsigned n=tail==0?V:8192+tail;
        for(unsigned shape=0;shape<5;shape++){
            for(unsigned j=0;j<n;j++){
                unsigned key=(j*2654435761u)^(j>>3);
                base[j]=shape==0?1.f:shape==1?(float)(key%4)/4:
                        shape==2?(j>=n-63?1.f:0.f):shape==3?(float)j/n:(float)key*0x1p-32f;
            }
            nano_sort(base,tmp,ref,n);
            for(unsigned k=1;k<=n/256;k*=2){
                tmp[n]=-2;
                nano_block_max(base,tmp,n/64);
                nano_sort(tmp,tmp,out,n/64);
                unsigned keep=nano_above(base,tmp,n,k,out[k-1]);
                require(keep>=k && keep<=n && tmp[n]==-2,"top-k compact bounds");
                nano_sort(tmp,tmp,out,keep);
                require(!memcmp(out,ref,k*sizeof(float)),"top-k ordering");
                checks++;
            }
        }
    }
    printf("%u top-k prefixes exact including 64 tails and repeated cutoffs\n",checks);
}
int main(void){
    checkLinear();
    checkSuffix();
    checkTopK();
    const float temps[]={0,.01f,.1f,.7f,1,1.5f,10},mins[]={0,1e-6f,.005f,.05f,1};
    const float tops[]={0,.1f,.5f,.9f,.95f,.999999f,1},pens[]={0,.5f,1,1.1f,2,100};
    const unsigned ks[]={0,1,2,20,40,1000,V-1,V},wins[]={0,1,64,65536};
#define PICK(x) x[rnd()%(sizeof(x)/sizeof(*x))]
    unsigned tests=0,ordered=0;
    for(unsigned round=0;round<240;round++){
        fill(round%6);
        for(unsigned t=0;t<12;t++){
            Sampling s={PICK(temps),PICK(mins),PICK(tops),PICK(pens),PICK(ks),PICK(wins)};
            unsigned count=rnd()%4?rnd()%200:rnd()%65536;
            for(unsigned j=0;j<count;j++) history[j]=rnd()%(rnd()%2?V:50);
            memcpy(a,base,sizeof a);memcpy(b,base,sizeof b);
            uint64_t r0=((uint64_t)rnd()<<32)|rnd(),r1=r0;
            if(t==0) r0=r1=0;
            unsigned at0,at1;float m0,m1;
            unsigned x=oldSample(a,history,count,&s,&r0,&at0,&m0);
            unsigned y=drawToken(b,history,count,&s,nano_logf(s.minP),&r1,&at1,&m1,NULL);
            if(x!=y || r0!=r1 || at0!=at1 || memcmp(&m0,&m1,4) || memcmp(a,b,sizeof a)){
                printf("FAIL kind %u old %u new %u best %u %u mass %.9g %.9g rng %d T %g min %g top %g k %u pen %g win %u\n",
                    round%6,x,y,at0,at1,m0,m1,r0==r1,s.temp,s.minP,s.topP,s.topK,s.penalty,s.window);
                return 1;
            }
            tests++;ordered+=s.temp>0 && (s.topK || s.topP<1);
        }
    }
    printf("%u rows exact: ID, RNG, peak, mass, penalized logits (%u sorted)\n",tests,ordered);
    static unsigned ballots[V/32];
    // Construct exact min-p boundary values where separate multiply/add
    // would reject the last ID. Poison every unmarked logit.
    for(unsigned i=0;i<V;i++) a[i]=NAN;
    ballots[0]=1;ballots[V/32-1]=0x80000000u;
    unsigned boundaries=0;
    for(unsigned j=1;j<=4096;j++){
        float temp=j*.00037f,logMin=logf(.005f),peak=4.f;
        volatile float rounded=temp*logMin;
        float limit=fmaf(temp,logMin,peak);
        if(limit>=peak+rounded) continue;
        a[0]=peak;a[V-1]=limit;
        unsigned list[2],best;float m;
        require(nano_masked(a,ballots,list,&best,&m,temp,logMin)==2 && best==0 &&
                m==peak && list[0]==0 && list[1]==V-1,"masked cutoff rounding");
        boundaries++;
    }
    require(boundaries>0,"no cutoff boundaries");
    printf("%u single-rounding cutoff cases exact\n",boundaries);
    double elapsed[2]={};
    for(unsigned trial=0;trial<1024;trial++){
        memset(ballots,0,sizeof ballots);
        for(unsigned i=0;i<V;i++) a[i]=-INFINITY;
        unsigned count=trial<2?V:trial<512?1+rnd()%32:1+rnd()%3000;
        for(unsigned j=0;j<count;j++){
            unsigned id=count==V?j:rnd()%V;
            if(!j) id=trial&1?0:V-1;
            a[id]=trial%3?uni()*16-8:(float)(rnd()%8);
            ballots[id/32]|=1u<<(id%32);
        }
        Sampling s={PICK(temps),.005f,PICK(tops),1,PICK(ks),64};
        if(trial<512 && trial>=2) s=(Sampling){1,.005f,1,1,0,64};
        unsigned at[2],id[2];float m[2];uint64_t r[2]={state,state};
        for(unsigned j=0;j<2;j++){
            unsigned k=j^(trial&1);
            double start=now();
            id[k]=drawToken(a,history,0,&s,nano_logf(s.minP),r+k,at+k,m+k,k?ballots:NULL);
            if(trial>=2 && trial<512) elapsed[k]+=now()-start;
        }
        require(id[0]==id[1] && at[0]==at[1] && r[0]==r[1] && !memcmp(m,m+1,4),"masked draw");
    }
    printf("1024 masked rows exact; 1-32 survivors mean %.2f -> %.2f us\n",elapsed[0]/510,elapsed[1]/510);
#ifdef NANO_TIES_COMPARE
    for(unsigned levels=16;levels<=4096;levels*=16){
        Sampling s={1,0,1,1,1000,64};
        double times[2][51];
        unsigned tied=0;
        for(unsigned i=0;i<51;i++){
            for(unsigned j=0;j<V;j++) base[j]=-16.f*(rnd()%levels)/levels;
            uint64_t rng[2]={i+1,i+1};
            unsigned token[2],best[2];
            float mass[2];
            calls=0;
            for(unsigned pass=0;pass<2;pass++){
                unsigned side=scalar=(i+pass)%2;
                double start=now();
                token[side]=drawToken(base,history,0,&s,-INFINITY,rng+side,best+side,mass+side,NULL);
                double dt=now()-start;
                unsigned j=i;
                while(j && times[side][j-1]>dt){times[side][j]=times[side][j-1];j--;}
                times[side][j]=dt;
            }
            require(token[0]==token[1] && best[0]==best[1] && mass[0]==mass[1] &&
                    rng[0]==rng[1] && !(calls%2),"paired full sampler");
            tied+=calls/2;
        }
        printf("drawToken top-k 1000, %u levels, %u/51 ties: full scalar %.1f -> bounded NEON %.1f us\n",
               levels,tied,times[1][25],times[0][25]);
    }
    scalar=0;
#endif
    const struct { const char *name; Sampling s; } cases[]={
        {"greedy",{0,.005f,1,1,0,64}},{"default T=1 min-p .005",{1,.005f,1,1,0,64}},
        {"top-p .95 min-p .005",{1,.005f,.95f,1,0,64}},{"top-p .95, no min-p",{1,0,.95f,1,0,64}},
        {"top-k 40, no min-p",{1,0,1,1,40,64}},{"penalty 1.1, 64",{1,.005f,1,1.1f,0,64}},
        {"penalty 1.1, 65536",{1,.005f,1,1.1f,0,65536}}};
    fill(0);
    for(unsigned j=0;j<65536;j++) history[j]=rnd()%V;
    for(unsigned c=0;c<sizeof cases/sizeof *cases;c++){
        double best[2]={1e30,1e30};
        uint64_t r[2]={7,7};
        float logMinP=nano_logf(cases[c].s.minP);
        for(unsigned i=0;i<60;i++) for(unsigned side=0;side<2;side++){
            unsigned at;float m;
            memcpy(a,base,sizeof a);
            double start=now();
            if(side) drawToken(a,history,65536,&cases[c].s,logMinP,r+1,&at,&m,NULL);
            else oldSample(a,history,65536,&cases[c].s,r,&at,&m);
            best[side]=fmin(best[side],now()-start);
        }
        printf("%-24s %9.1f -> %8.1f us\n",cases[c].name,best[0],best[1]);
    }
}
