// CPU sampler over one 262144-token row. nano_exp accepts nonpositive
// quotients, guaranteed by the finite maximum and positive temperature.
extern void nano_exp(const float *,const unsigned *,float *,unsigned,float,float);
extern float nano_logf(float);
extern float nano_peak(const float *z);
extern unsigned nano_candidates(const float *z,unsigned *out,float cutoff);
extern unsigned nano_first(const float *z,float value);
extern void nano_penalty(float *z,const int32_t *ids,unsigned n,float penalty,unsigned *seen);
extern void nano_sort(const float *p,float *tmp,float *out,unsigned n);
extern void nano_block_max(const float *,float *,unsigned);
extern unsigned nano_above(const float *,float *,unsigned,unsigned,float);
extern unsigned nano_choose(const float *p,unsigned n,float top,uint64_t *rng,float *mass);
extern unsigned nano_match(const float *p,unsigned n,float value);
extern unsigned nano_masked(const float *,const unsigned *,unsigned *,unsigned *,float *,float,float);

typedef struct { float temp,minP,topP,penalty; unsigned topK,window; } Sampling;
_Static_assert(sizeof(Sampling)==24 && offsetof(Sampling,topK)==16 && offsetof(Sampling,window)==20,"ASM sampling layout");
typedef struct { unsigned id; float p; } Candidate;
_Static_assert(sizeof(Candidate)==8 && offsetof(Candidate,p)==4,"ASM candidate layout");
extern unsigned nano_ties(Candidate *c,unsigned n,unsigned rank);
extern void nano_zip(const unsigned *,const float *,Candidate *,unsigned);
// history holds the count consumed IDs. best and mass describe the peak
// token and the unnormalized sum before the nucleus cut (greedy: 1).
extern unsigned nano_sample(float *,const int32_t *,unsigned,const Sampling *,float,uint64_t *,unsigned *,float *,const unsigned *);
typedef struct {
    float *logits;
    int32_t *ids;
    const Sampling *sampling;
    uint64_t *rng;
    const volatile int *cancelled;
    unsigned eos;
    float logMinP;
    unsigned best;
    float mass;
} LinearDraw;
_Static_assert(offsetof(LinearDraw,eos)==40 && offsetof(LinearDraw,mass)==52,"ASM linear draw layout");
extern unsigned nano_linear(LinearDraw *,unsigned,const unsigned *,unsigned,const unsigned *);
extern unsigned nano_commit_ids(int32_t *,const unsigned *,unsigned,uint64_t *,const uint64_t *);
extern void nano_params(unsigned *,const void *,unsigned,unsigned,unsigned);
typedef struct {
    unsigned path[8],copy,spec,cycles,prepareUntil,graph,width,draws;
} NanoPlan;
_Static_assert(offsetof(NanoPlan,copy)==32 && offsetof(NanoPlan,draws)==56,"ASM plan layout");
extern void nano_plan(const int32_t *,unsigned,unsigned,unsigned,unsigned,NanoPlan *);
extern unsigned nano_policy(const Sampling *,unsigned,unsigned,unsigned);
#ifndef NANO_TIES_COMPARE
#define drawToken nano_sample
#else
static unsigned drawToken(float *z,const int32_t *history,unsigned count,const Sampling *s,
                          float logMinP,uint64_t *rng,unsigned *best,float *mass,const unsigned *masks){
    static unsigned seen[262144/32],list[262144];
    static float p[262144];
    static union { float v[2][262144]; Candidate c[262144]; } work;
    if(s->penalty>0 && s->penalty!=1){
        unsigned n=count<s->window?count:s->window;
        nano_penalty(z,history+count-n,n,s->penalty,seen);
    }
    float temp=s->temp,peak;
    unsigned n=0;
    if(masks) n=nano_masked(z,masks,list,best,&peak,temp,temp>0?logMinP:0);
    else peak=nano_peak(z);
    require(isfinite(peak),"invalid logits");
    if(!masks) *best=nano_first(z,peak);
    *mass=1;
    if(temp<=0) return *best;
    float cutoff=fmaf(temp,logMinP,peak),full=cutoff;
    if(s->topP<1){
        // The sorted sum starts at p=1, so p<2^-24 cannot change it: such a
        // tail is never inside the nucleus. exp(-17) < 2^-24.
        float tail=peak-17*temp;
        if(cutoff<tail) cutoff=tail;
    }
    if(!masks || cutoff!=full) n=nano_candidates(z,list,cutoff);
    nano_exp(z,list,p,n,peak,temp);
    int ordered=s->topK || s->topP<1;
    float *v=p;
    unsigned m=n;
    if(ordered){
        float *tmp=work.v[0];
        v=work.v[1];
        // The first radix pass consumes src entirely before writing tmp.
        // Keep p untouched for unique-ID lookup and Darwin tie order.
        int bounded=s->topK && n>=8192 && s->topK<=n/256;
#ifdef NANO_TIES_COMPARE
        if(scalar) bounded=0;
#endif
        if(bounded){
            nano_block_max(p,tmp,n/64);
            nano_sort(tmp,tmp,v,n/64);
            unsigned keep=nano_above(p,tmp,n,s->topK,v[s->topK-1]);
            nano_sort(tmp,tmp,v,keep);
        }else nano_sort(p,tmp,v,n);
        if(s->topK && s->topK<n) m=s->topK;
    }
    unsigned rank=nano_choose(v,m,s->topP,rng,mass);
    if(rank==~0u) return *best;
    if(!ordered) return list[rank];
    unsigned at=nano_match(p,n,v[rank]);
    if(at!=~0u) return list[at];
    // Equal probabilities: only their order is ambiguous, not the rank.
    // Reproduce the order of the original qsort over the original pool.
    // The radix sort never writes to p or list. Only the top-p tail
    // shortcut can have omitted members of the original tie pool.
    if(cutoff!=full){
        n=nano_candidates(z,list,full);
        nano_exp(z,list,p,n,peak,temp);
    }
    nano_zip(list,p,work.c,n);
    return nano_ties(work.c,n,rank);
}
#endif
