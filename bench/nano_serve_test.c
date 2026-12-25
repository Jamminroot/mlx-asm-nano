// nano_serve (src/aarch64/nano_serve.S) vs the request handling of generate()
// in nano.m: whole sessions of random requests, CPU only. Both sides run at the
// same addresses against the same scripted receive, parts, control, generate
// and drop; nano_policy, nano_prefix and nano_logf are real, and the first and
// last are observed. See nano_serve_test.sh.
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#define CTX 65536
#define MIN(a,b) ((a)<(b)?(a):(b))
typedef struct { float temp,minP,topP,penalty; unsigned topK,window; } Sampling;
typedef struct __attribute__((packed,aligned(4))) { uint32_t magic,bytes,limit; uint64_t seed; Sampling sampling; } Wire;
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
typedef struct {
    LinearDraw *linear;
    unsigned *params,*control,*ballots;
    const void *table;
    unsigned *ahead;
    void **prepared;
    void (*drop)(void);
    void *draft,*target;
    unsigned pos,prompt,end,policy,spanFlags,tile,adaptive,threshold,cost;
    float radius;
    void *queue,*ranges;
    unsigned treeFlags,discard;
    char *output;
    unsigned last;
} Generation;
typedef struct {
    Generation gen;
    LinearDraw draw;
    uint64_t seed;
    const uint8_t *classes;
    int32_t *history;
    unsigned *ballots;
    float *margin;
    void *heads[6];
    unsigned policy,tree;
    float radius;
} Worker;
typedef struct { void *start,*stop,*filter,*filterEnd,*rest[14]; } Plan;
typedef struct { void *chain[8],*queue; unsigned *params; int32_t *ids; void *books[4]; unsigned words[4]; void *fail,*graphs[8]; Plan plans[8]; } Runtime;
_Static_assert(sizeof(Wire)==44 && offsetof(Wire,seed)==12 && offsetof(Wire,sampling)==20,"NAS1");
_Static_assert(offsetof(Generation,pos)==80 && offsetof(Generation,radius)==116 && offsetof(Generation,discard)==140 &&
    offsetof(Generation,last)==152 && sizeof(Generation)==160 && offsetof(Worker,draw)==160 && offsetof(Worker,seed)==216 &&
    offsetof(Worker,heads)==256 && offsetof(Worker,policy)==304,"NanoWorker");
_Static_assert(offsetof(Runtime,ids)==80 && offsetof(Runtime,graphs)==144 && offsetof(Runtime,plans)==208 && sizeof(Plan)==144 &&
    sizeof(Runtime)==1360,"NanoRuntime");
_Alignas(64) Runtime nano_runtime;
extern int nano_serve(Worker *);
extern unsigned nano_policy(const Sampling *,unsigned,unsigned,unsigned);
extern float nano_logf(float);

static unsigned long long session;
static const char *side="";
static void check(int ok,const char *msg){ if(!ok){fprintf(stderr,"nano_serve: %s (session %llu, %s)\n",msg,session,side);exit(1);} }
#define CLOBBER() __asm__ volatile( \
    ".irp r,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17\nmov x\\r,#-1\n.endr\n" \
    ".irp r,0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\nmovi v\\r\\().16b,#255\n.endr\n" \
    :::"x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17", \
    "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26", \
    "v27","v28","v29","v30","v31","cc")
static uint64_t rng;
static unsigned rnd(unsigned n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (unsigned)(rng>>32)%n; }

enum { CONTROL=1,RECEIVE,PARTS,POLICY,LOGF,GENERATE,DROP };
typedef struct { unsigned kind,a,b,c;int cancelled; Worker worker; int32_t *ids; void *filters[8][2]; uint32_t margin[2]; } Event;
static Event logs[2][400],*events;
static unsigned counts[2],*count;
static Worker *worker;
static Wire *wire;
static float *margin;
static volatile int cancelled;
static int32_t *buffers[2];
static unsigned remaining,failControl,failGenerate,controls,generations,consumed,highWater;
static void *preparedSlot;
static unsigned aheadWord;
static struct { unsigned long long requests,errors[4],cached,cold,screened,masked,tree,draft,eos,cancel,length,failures; } seen;
static void add(unsigned kind,unsigned a,unsigned b,unsigned c){
    check(*count<400,"runaway");
    Event *e=events+(*count)++;
    memset(e,0,sizeof *e);
    e->kind=kind;e->a=a;e->b=b;e->c=c;e->cancelled=cancelled;e->worker=*worker;e->ids=nano_runtime.ids;
    for(unsigned i=0;i<8;i++){ e->filters[i][0]=nano_runtime.plans[i].filter;e->filters[i][1]=nano_runtime.plans[i].filterEnd; }
    memcpy(e->margin,margin,8);
    // State in the middle of a request is each side's own business; what has
    // to agree is what generate sees. Both sides keep these current.
    if(kind!=GENERATE){ memset(&e->worker,0,sizeof e->worker);memset(e->filters,0,sizeof e->filters);e->ids=NULL;memset(e->margin,0,8); }
}
static float pick(const float *v,unsigned n){ return v[rnd(n)]; }
#define PICK(...) pick((const float[]){__VA_ARGS__},sizeof((const float[]){__VA_ARGS__})/4)

int nano_control(unsigned kind,unsigned value){
    add(CONTROL,kind,value,0);
    int r=++controls==failControl?-(int)rnd(2):(int)(1+rnd(3));
    CLOBBER();
    return r;
}
const Wire *nano_receive(void){
    add(RECEIVE,0,0,0);
    if(!remaining){ CLOBBER();return NULL; }
    remaining--;
    memset(wire,0xa5,sizeof *wire);
    wire->bytes=rnd(1u<<25);
    wire->limit=rnd(12)?1+rnd(rnd(2)?40:3000):rnd(3)?rnd(2)*0xffffffffu:65535+rnd(3);
    wire->seed=((uint64_t)rnd(~0u)<<32)|rnd(~0u);
    Sampling *s=&wire->sampling;
    s->temp=PICK(0.f,-0.f,.5f,.79999f,.8f,.80001f,1.f,1.00001f,10.f);s->minP=PICK(0.f,-0.f,.05f,.05f,.1f,1.f,1e-40f);
    s->topP=PICK(1.f,1.f,1.f,.95f,0.f,.99999994f);s->penalty=PICK(1.f,1.f,0.f,-0.f,1.1f,.99999994f,100.f);
    s->topK=rnd(3)?0:rnd(3)?1+rnd(100):262144;s->window=rnd(3)?rnd(65537):65536;
    if(!rnd(8)) switch(rnd(6)){ // out of range
        case 0: s->temp=PICK(-1e-45f,-1.f,10.000001f,INFINITY,-INFINITY,NAN,-NAN);break;
        case 1: s->minP=PICK(-1e-45f,1.0000001f,INFINITY,-INFINITY,NAN);break;
        case 2: s->topP=PICK(-1e-45f,1.0000001f,INFINITY,-INFINITY,NAN);break;
        case 3: s->penalty=PICK(-1e-45f,100.00001f,INFINITY,-INFINITY,NAN);break;
        case 4: s->topK=(const unsigned[]){262145,0x7fffffff,0x80000000,~0u}[rnd(4)];break;
        default: s->window=(const unsigned[]){65537,0x7fffffff,0x80000000,~0u}[rnd(4)];
    }
    if(!rnd(6)) cancelled=1; // a signal that arrived while idle
    CLOBBER();
    return wire;
}
unsigned nano_parts(const void *table,const uint8_t *classes,const uint8_t *src,size_t bytes,int32_t *ids,unsigned capacity){
    check(table==worker->gen.table && classes==worker->classes && src==(const uint8_t *)wire+44 && bytes==wire->bytes && capacity==CTX,
          "nano_parts arguments");
    check(ids==worker->draw.ids && (ids==buffers[0] || ids==buffers[1]) && worker->history==buffers[ids==buffers[0]],"token buffers");
    add(PARTS,ids==buffers[1],0,0);
    unsigned kind=rnd(16),n;
    const int32_t *old=worker->history;
    if(!kind){ ids[0]=1;CLOBBER();return 0; }
    if(kind==1){ n=CTX-rnd(3);for(unsigned i=0;i<n;i++) ids[i]=(int32_t)(i*7+3); }
    else if(kind<11 && consumed && consumed<CTX-64){ // continue the last conversation
        n=kind==2?consumed:kind==3?1+rnd(consumed):consumed+1+rnd(60);
        memcpy(ids,old,MIN(n,consumed)*4);
        for(unsigned i=consumed;i<n;i++) ids[i]=(int32_t)rnd(262144);
        if(kind==4) ids[rnd(consumed)]^=1<<rnd(18);       // edited history
        if(kind==5) ids[consumed-1]^=1;
    }else{ n=1+rnd(rnd(4)?80:9000);for(unsigned i=0;i<n;i++) ids[i]=(int32_t)rnd(262144); }
    if(n>highWater) highWater=n;
    if(!rnd(12)) cancelled=1; // now it belongs to this request
    CLOBBER();
    return n;
}
unsigned observedPolicy(const Sampling *s,unsigned flags,unsigned limit,unsigned prompt){
    check(s==&wire->sampling,"policy sampling");
    add(POLICY,flags,limit,prompt);
    unsigned r=nano_policy(s,flags,limit,prompt);
    CLOBBER();
    return r;
}
float observedLogf(float v){
    uint32_t bits;
    memcpy(&bits,&v,4);
    add(LOGF,bits,0,0);
    register float r __asm__("s8")=nano_logf(v);
    __asm__("":"+w"(r));
    CLOBBER();
    return r;
}
int nano_generate(Generation *g){
    check(g==&worker->gen,"generation argument");
    add(GENERATE,0,0,0);
    // Bindings that must be ready before the first command is encoded.
    check(nano_runtime.ids==worker->draw.ids && !g->discard && g->pos<g->prompt && g->end>=g->prompt-1 && g->end<CTX,"generation state");
    seen.requests++;seen.cached+=g->pos!=0;seen.cold+=!g->pos && consumed;seen.screened+=nano_runtime.plans[3].filter!=NULL;
    seen.masked+=g->ballots!=NULL;seen.tree+=(g->policy>>2)&1;seen.draft+=(g->policy>>1)&1;
    if(++generations==failGenerate){ CLOBBER();return 0; }
    int32_t *ids=worker->draw.ids;
    unsigned span=g->end-g->pos;
    unsigned stop=cancelled?0:rnd(4);                    // 0 cancel, 1 eos, 2.. length
    g->pos=stop>1?g->end:g->pos+rnd(MIN(span,2000u)+1);
    if(g->pos-g->prompt+1<3000 && g->pos>=g->prompt) for(unsigned i=g->prompt;i<=g->pos;i++) ids[i]=(int32_t)rnd(262144);
    if(g->pos+1>highWater) highWater=g->pos+1;
    g->last=stop==1?worker->draw.eos:rnd(6)?3+rnd(1000):0;
    if(!stop) cancelled=1;
    if(stop==2 && !rnd(8)) cancelled=1;                  // after the last token
    if(stop==1 && !rnd(8)) cancelled=1;
    if(!rnd(3)) g->policy&=~2u;                           // drafting given up
    g->discard=rnd(5)?0:1+rnd(3);
    consumed=g->discard?0:g->pos;
    worker->seed=rnd(~0u);aheadWord=rnd(100);worker->draw.best=rnd(100);
    preparedSlot=rnd(2)?&preparedSlot:NULL;
    CLOBBER();
    return 1+(int)rnd(3);
}
void nano_drop(void){ add(DROP,0,0,0);preparedSlot=NULL;CLOBBER(); }

// generate() of nano.m around its token loop, on the worker's fields.
static int reference(Worker *w){
    unsigned previous=0,draftCacheValid=0;
    if(nano_control(0xfffffff0u,1)<=0) return 1;
    #define control(kind,value) do{ if(nano_control(kind,value)<=0) return 1; }while(0)
    const Wire *in;
    while((in=nano_receive())){
        cancelled=0;
        int32_t *ids=w->draw.ids,*history=w->history;
        unsigned prompt=nano_parts(w->gen.table,w->classes,(const uint8_t *)in+44,in->bytes,ids,CTX);
        if(!prompt){ control(0xfffffff1u,1);seen.errors[1]++;continue; }
        unsigned limit=MIN(CTX-prompt,in->limit);
        if(!limit){ control(0xfffffff1u,2);seen.errors[2]++;continue; }
        const Sampling s=in->sampling;
        float temp=s.temp,minP=s.minP,penalty=s.penalty;
        if(!(temp>=0 && temp<=10 && minP>=0 && minP<=1 && s.topP>=0 &&
             s.topP<=1 && penalty>=0 && penalty<=100 && s.topK<=262144 && s.window<=CTX)){
            control(0xfffffff1u,3);seen.errors[3]++;continue;
        }
        int screenActive=w->margin && (temp<=0 || minP>0) && (penalty==0 || penalty==1);
        int useMasks=w->ballots && screenActive && !s.topK && s.topP==1;
        float logMinP=temp>0?observedLogf(minP):0;
        if(screenActive) memcpy(w->margin,(float[]){temp,logMinP},8);
        unsigned pos=0,same=0;
        while(same<previous && same<prompt && ids[same]==history[same]) same++;
        if(previous && previous<prompt && same==previous) pos=previous;
        unsigned allowed=(w->tree && screenActive) | ((w->policy&1)<<1) | ((!pos || draftCacheValid)<<2) | (!!w->gen.adaptive<<3);
        unsigned selection=observedPolicy(&in->sampling,allowed,limit,prompt);
        w->draw.sampling=&in->sampling;w->draw.logMinP=logMinP;w->seed=in->seed;
        w->gen.ballots=useMasks?w->ballots:NULL;
        w->gen.pos=pos;w->gen.prompt=prompt;w->gen.end=prompt+limit-1;w->gen.discard=0;
        w->gen.radius=temp>0?w->radius:0;
        w->gen.policy=w->policy | ((selection&1)<<2) | ((selection>>1)<<1);
        for(unsigned i=0;i<8;i++){ // initRuntime()
            unsigned head=i==3?4:(i==0 || i==7)?(useMasks?2:0):6;
            nano_runtime.plans[i].filter=screenActive && head<6?w->heads[head]:NULL;
            nano_runtime.plans[i].filterEnd=screenActive && head<6?w->heads[head+1]:NULL;
        }
        nano_runtime.ids=ids;
        control(0x80000000u|prompt,pos);
        if(!nano_generate(&w->gen)) return 1;
        nano_drop();
        previous=w->gen.discard?0:w->gen.pos;
        draftCacheValid=(w->gen.policy>>1)&1;
        w->history=ids;w->draw.ids=history;
        int eos=w->gen.last==w->draw.eos;
        seen.eos+=eos;seen.cancel+=cancelled!=0;seen.length+=!eos && !cancelled;
        control(0xfffffff2u,!eos && !cancelled);
    }
    return 0;
}

uint64_t serveABI(Worker *,int *result);
__asm__(".text\n.p2align 2\n_serveABI:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x1,[sp,#160]\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "bl _nano_serve\nldr x3,[x29,#160]\nstr w0,[x3]\nmov x0,#0\nmov x2,sp\ncmp x2,x29\ncinc x0,x0,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x0,x0,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x0,x0,ne\n.endr\n"
    "mov sp,x29\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");
// n bytes up to an unreadable page.
static void *edge(size_t n){
    size_t page=(size_t)getpagesize(),size=(n+page-1)/page*page;
    char *p=mmap(NULL,size+page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    check(p!=MAP_FAILED && !mprotect(p+size,page,PROT_NONE),"mmap");
    return p+size-n;
}
int main(int argc,char **argv){
    unsigned long long seed=argc>1?strtoull(argv[1],NULL,10):1,sessions=argc>2?strtoull(argv[2],NULL,10):3000;
    static uint8_t things[4096]; // distinct addresses, never read
    static uint64_t anySeed;
    worker=edge(sizeof *worker);wire=edge(sizeof *wire);margin=edge(8);
    for(unsigned i=0;i<2;i++) buffers[i]=edge(CTX*4);
    for(session=0;session<sessions;session++){
        rng=88172645463325252ULL*(2*(seed*1000003+session)+1);
        for(unsigned i=0;i<8;i++) rnd(2);
        Worker start;
        Runtime runtime;
        memset(&start,0,sizeof start);
        for(size_t i=0;i<sizeof runtime/8;i++) ((uint64_t *)&runtime)[i]=((uint64_t)rnd(~0u)<<32)|rnd(~0u);
        for(unsigned i=0;i<8;i++) if(i!=0 && i!=3 && i!=7) runtime.plans[i].filter=runtime.plans[i].filterEnd=NULL; // by initRuntime
        start.gen=(Generation){&worker->draw,(void *)(things+8),(void *)(things+16),NULL,things+24,&aheadWord,&preparedSlot,nano_drop,
            things+32,things+40,0,0,0,0,rnd(4),48,rnd(2),5+rnd(2),rnd(2)*32,0,things+48,things+56,rnd(8),0,(char *)things+64,0};
        start.draw=(LinearDraw){(void *)(things+72),buffers[0],NULL,&worker->seed,&cancelled,rnd(5)?2:0,0,0,0};
        start.classes=things+80;start.history=buffers[1];
        start.margin=rnd(4)?margin:NULL;start.ballots=rnd(3)?(void *)(things+88):NULL;
        for(unsigned i=0;i<6;i++) start.heads[i]=things+100+8*i;
        unsigned draft=rnd(4)!=0;
        start.policy=draft | rnd(2)<<3 | rnd(2)<<4;start.tree=draft && rnd(4);start.radius=rnd(3)*.25f;
        anySeed=rng;
        Worker ends[2];Runtime after[2];int results[2];uint32_t margins[2][2];uint64_t tails[2];
        for(unsigned k=0;k<2;k++){
            side=k?"ASM":"C";
            rng=anySeed;events=logs[k];count=counts+k;*count=0;
            *worker=start;nano_runtime=runtime;
            memset(margin,0x5a,8);
            for(unsigned i=0;i<2;i++) memset(buffers[i],0,(highWater+1<CTX?highWater+1:CTX)*4);
            cancelled=(int)rnd(2);preparedSlot=NULL;aheadWord=0;consumed=0;controls=generations=0;
            remaining=rnd(30);failControl=rnd(8)?0:1+rnd(40);failGenerate=rnd(10)?0:1+rnd(12);
            if(k) check(!serveABI(worker,&results[1]),"callee-saved register changed");
            else results[0]=reference(worker);
            ends[k]=*worker;after[k]=nano_runtime;memcpy(margins[k],margin,8);tails[k]=rng;
        }
        seen.failures+=results[0]!=0;
        for(unsigned i=0;i<counts[0] && i<counts[1];i++) if(memcmp(logs[0]+i,logs[1]+i,sizeof(Event))){
            const Event *a=logs[0]+i,*b=logs[1]+i;
            fprintf(stderr,"event %u: kind %u/%u, %x %x %x / %x %x %x, cancelled %d/%d\n",i,a->kind,b->kind,a->a,a->b,a->c,b->a,b->b,b->c,a->cancelled,b->cancelled);
            for(unsigned j=0;j<sizeof(Worker)/4;j++) if(((const unsigned *)&a->worker)[j]!=((const unsigned *)&b->worker)[j])
                fprintf(stderr,"worker+%u: %x/%x\n",j*4,((const unsigned *)&a->worker)[j],((const unsigned *)&b->worker)[j]);
            check(0,"events differ");
        }
        check(counts[0]==counts[1] && results[0]==results[1] && tails[0]==tails[1],"sessions differ");
        // A session cut short may leave the next request half prepared.
        if(!results[0]) check(!memcmp(ends,ends+1,sizeof(Worker)) && !memcmp(after,after+1,sizeof(Runtime)) && !memcmp(margins[0],margins[1],8),"final state differs");
    }
    // Every branch has to have been taken often.
    const unsigned long long *hits=(const unsigned long long *)&seen;
    for(unsigned i=0;i<sizeof seen/8;i++) check(i==1 || hits[i]>=sessions/20,"branch not covered");
    printf("seed %llu: %llu sessions, %llu generations (cached %llu, cold %llu, screen %llu, masked %llu, tree %llu, draft %llu, eos %llu, "
           "cancelled %llu, length %llu), rejected %llu/%llu/%llu, %llu aborted: identical\n",seed,sessions,seen.requests/2,seen.cached/2,seen.cold/2,
           seen.screened/2,seen.masked/2,seen.tree/2,seen.draft/2,seen.eos,seen.cancel,seen.length,seen.errors[1],seen.errors[2],seen.errors[3],seen.failures);
    return 0;
}
