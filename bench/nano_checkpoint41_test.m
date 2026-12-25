// NANO_CHECKPOINT on a model engine: real nano_checkpoint41.inc,
// nano_prompt_step and nano_prefix; the network is a hash of how every value
// was made (step position, width, tile, tail, tokens, previous state, batch of
// MTP rows). After every prompt that is not a plain continuation, state, KV,
// MTP rows, watermark and pending row must equal those of a cold run.
// argv: seed requests. Run through nano_checkpoint41.sh.
#import <Foundation/Foundation.h>
#define CTX 65536u
#define NSTATES 6u
@interface FakeBuffer : NSObject { @public size_t length;void *contents; } @end
@implementation FakeBuffer
- (size_t)length { return length; }
- (void *)contents { return contents; }
@end
typedef FakeBuffer *Buffer;
static Buffer make(size_t n){ Buffer b=[FakeBuffer new];b->length=n;b->contents=calloc(1,n);return b; }
static void require(int ok,const char *what){ if(!ok){ fprintf(stderr,"FAILED: %s\n",what);exit(1); } }
typedef struct { Buffer b;size_t off,stride; } Ref;
typedef struct { id pipeline;Ref args[8]; } Step;
typedef struct { Step steps[8];unsigned n; } Graph;
static Buffer states[80];static unsigned nstates;
static Ref mtpInput;static Graph block,mtpBody,mtpKey;static NSDictionary *pipelines;
typedef struct { unsigned span,assistant,eos,tile,remain,width,tail,activeTile; } NanoSpanState;
extern unsigned nano_prompt_step(const int32_t *,unsigned,unsigned,NanoSpanState *,unsigned);
extern unsigned nano_prefix(const int32_t *,const int32_t *,unsigned);
typedef struct { int32_t *ids;unsigned eos; } LinearDraw;
typedef struct { LinearDraw *linear;unsigned spanFlags,tile; } NanoGeneration;
static struct { unsigned count,*synced,targetOnly; } nano_mtp_host;static unsigned synced;
#define CK_NEEDS_MTP(prompt) (!nano_mtp_host.targetOnly) // as in nano.m
#include "nano_checkpoint41.inc"

static uint64_t rng;
static unsigned rnd(unsigned n){ rng=rng*6364136223846793005ull+1442695040888963407ull;return (unsigned)(rng>>33)%n; }
static uint64_t mix(uint64_t h,uint64_t x){ h=(h^x)*0x9e3779b97f4a7c15ull;return h^h>>31; }
typedef struct {
    uint64_t *state[NSTATES],*kv,*mkv,*ring;  // ring row: 1536 words, two used
    unsigned count,synced;
} Engine;
static Engine real,cold;
static uint64_t *row(Engine *e,unsigned t){ return e->ring+(t&1023)*1536ul; }
static void put(Engine *e,unsigned t,uint64_t v){ uint64_t *r=row(e,t);r[0]=v;r[1535]=~v; }
static void mtpRows(Engine *e,const int32_t *ids,unsigned end){
    unsigned from=e->synced;
    for(unsigned t=from;t<end;t++){
        uint64_t *r=row(e,t);
        e->mkv[t]=mix(mix(mix(mix(1,r[0]),r[1535]),(uint32_t)ids[t+1]),(uint64_t)from<<32|end);
    }
    if(end>from) e->synced=end;
}
static void promptStep(Engine *e,const int32_t *ids,unsigned pos,const NanoSpanState *s,int mtp){
    uint64_t how=mix(pos,(uint64_t)s->width<<32|s->tail<<16|s->activeTile),h=how;
    for(unsigned i=0;i<NSTATES;i++) h=mix(h,pos?e->state[i][pos&7]:0);
    if(pos) h=mix(h,e->kv[(how>>7)%pos]);
    for(unsigned t=0;t<s->width;t++){
        h=mix(h,(uint32_t)ids[pos+t]);
        e->kv[pos+t]=h;
        if(mtp) put(e,pos+t,mix(h,1));
    }
    unsigned end=pos+s->width;
    for(unsigned i=0;i<NSTATES;i++) e->state[i][end&7]=mix(h,i);
    if(mtp){ require(e->count==pos,"MTP count");e->count=end;mtpRows(e,ids,end-1); }
}
// Four provisional rows, a prefix of them accepted.
static unsigned decode(Engine *e,int32_t *ids,unsigned pos,unsigned end,int mtp){
    unsigned take=1+rnd(4);
    if(take>end-pos) take=end-pos;
    if(mtp){
        require(e->count==pos,"MTP count in decode");mtpRows(e,ids,pos-1);
        e->mkv[pos-1]=rng;if(pos<CTX) e->mkv[pos]=~rng;
    }
    for(unsigned t=0;t<4 && pos+t<CTX;t++){
        e->kv[pos+t]=mix(rng,t);
        for(unsigned i=0;i<NSTATES;i++) e->state[i][(pos+t+1)&7]=mix(rng,t*8+i);
    }
    for(unsigned t=0;t<take;t++){
        if(mtp) put(e,pos+t,mix(rng,100+t));
        ids[pos+t+1]=rnd(40)?1000+(int)rnd(9000):(int[]){2,8,7,3,36}[rnd(5)];
    }
    if(mtp) e->count=pos+take;
    return pos+take;
}
static void share(Engine *e){ nano_mtp_host.count=e->count;synced=e->synced; }
static LinearDraw draw={NULL,2};
static NanoGeneration gen={&draw,3,128};
static int32_t *history,*fresh,*text;     // previous request, this request, conversation
static unsigned consumed,textLen,lastPrompt;
static unsigned kinds[3],crossed,repeats,longOn,drafted,valid;static unsigned long long total,skipped;

static void request(unsigned prompt,unsigned budget,int stop){
    memcpy(fresh,text,prompt*4ul);
    draw.ids=fresh;
    unsigned start=consumed && consumed<prompt && nano_prefix(fresh,history,consumed)==consumed?consumed:0;
    int warm=start!=0;
    // nano_policy and the length gate of nano_serve.S, before the checkpoint.
    int mtp=prompt<8192 || (longOn && budget>=512 && (!start || valid));
    nano_mtp_host.targetOnly=!mtp;
    if(!start){ real.count=0;real.synced=0; }
    share(&real);
    unsigned from=nano_checkpoint_begin(&gen,start,prompt);
    if(!warm){ real.count=nano_mtp_host.count;real.synced=synced; }
    require(!warm || from==start,"continuation moved");
    require(from<prompt,"nothing left to compute");
    require(!mtp || !from || real.count==from,"draft position");
    drafted+=!warm && prompt>=8192 && from && mtp;
    kinds[warm?1:from?2:0]++;total+=prompt;skipped+=from;
    crossed+=!warm && from && from<8192 && !mtp;repeats+=!warm && from && prompt==lastPrompt;
    lastPrompt=prompt;
    NanoSpanState span={.eos=2,.tile=128};
    unsigned pos=from,steps=0,cancelled=0;
    share(&real);nano_checkpoint_step(&gen,pos,&span);
    while(pos<prompt){
        if(stop>=0 && steps++>=(unsigned)stop){ cancelled=1;break; }
        nano_prompt_step(fresh,pos,prompt,&span,3);
        promptStep(&real,fresh,pos,&span,mtp);
        pos+=span.width;
        share(&real);nano_checkpoint_step(&gen,pos,&span);
    }
    require(cancelled || pos==prompt,"prompt end");
    if(!cancelled && (!warm || ckLive)){
        span=(NanoSpanState){.eos=2,.tile=128};
        cold.count=cold.synced=0;
        for(unsigned p=0;p<prompt;p+=span.width){
            nano_prompt_step(fresh,p,prompt,&span,3);
            promptStep(&cold,fresh,p,&span,mtp);
        }
        for(unsigned i=0;i<NSTATES;i++) require(real.state[i][prompt&7]==cold.state[i][prompt&7],"recurrent state");
        require(!memcmp(real.kv,cold.kv,prompt*8ul),"KV");
        if(mtp){
            require(real.count==cold.count && real.synced==cold.synced,"MTP watermark");
            require(!memcmp(real.mkv,cold.mkv,real.synced*8ul),"MTP KV");
            for(unsigned t=real.synced;t<prompt;t++) require(!memcmp(row(&real,t),row(&cold,t),12288),"pending MTP row");
        }
    }
    unsigned end=MIN(prompt+budget-1,CTX-1);
    if(!cancelled) fresh[prompt]=5000;
    share(&real);nano_checkpoint_step(&gen,pos,&span); // the first token does not move pos
    while(!cancelled && pos<end){
        pos=decode(&real,fresh,pos,end,mtp);
        if(stop>=0 && !rnd(20)) cancelled=1;
    }
    consumed=cancelled?0:pos;
    valid=mtp;
    if(mtp && consumed!=real.count) consumed=0;
    // The caller sees the reply; whether it returns all of it is its choice.
    if(!cancelled){ textLen=pos+1;memcpy(text,fresh,textLen*4ul); }
    int32_t *old=history;history=fresh;fresh=old;
}
static void add(int32_t t){ if(textLen<CTX-600) text[textLen++]=t; }
static void words(unsigned n){ while(n--) add(1000+(int)rnd(9000)); }
static void user(unsigned n){ add(3);words(n);add(rnd(12)?4:8);if(!rnd(12)) words(1+rnd(40)); }
static unsigned size(void){ unsigned k=rnd(10);return k<6?1+rnd(700):k<9?500+rnd(2500):3000+rnd(9000); }

int main(int argc,char **argv){ @autoreleasepool {
    longOn=atoi(argc>1?argv[1]:"1")&1;
    rng=strtoull(argc>1?argv[1]:"1",NULL,10)*0x9e3779b97f4a7c15ull+1;
    unsigned n=argc>2?atoi(argv[2]):400;
    for(unsigned i=0;i<NSTATES;i++){ states[nstates++]=make(64);real.state[i]=states[i].contents;cold.state[i]=calloc(8,8); }
    mtpInput.b=make(1024*12288);real.ring=mtpInput.b.contents;cold.ring=calloc(1024,12288);
    Engine *both[]={&real,&cold};
    for(unsigned i=0;i<2;i++){ both[i]->kv=calloc(CTX+8,8);both[i]->mkv=calloc(CTX+8,8); }
    history=calloc(CTX+8,4);fresh=calloc(CTX+8,4);text=calloc(CTX+8,4);
    nano_mtp_host.synced=&synced;pipelines=@{};
    setenv("NANO_CHECKPOINT","1",1);initCheckpoint();
    require(ckMode,"mode");
    user(size());
    int32_t *before=malloc(CTX*4ul);unsigned beforeLen=textLen; // prompt of the last request
    for(unsigned i=0;i<n;i++){
        unsigned kind=rnd(100);
        if(textLen>CTX-9000 || kind<3){ textLen=0;add(17);words(rnd(3)?size():0);add(18);user(size()); }              // new conversation
        else if(kind<45){                                                        // JAW: reply without its reasoning
            unsigned end=textLen,answer=MIN(end-beforeLen,1+rnd(60));
            int32_t tail[64];memcpy(tail,text+end-answer,answer*4ul);
            memcpy(text,before,beforeLen*4ul);textLen=beforeLen;
            for(unsigned t=0;t<answer;t++) add(tail[t]);
            add(2);user(size());
        }else if(kind<58){ add(2);user(size()); }                                // plain continuation
        else if(kind<68){ memcpy(text,before,beforeLen*4ul);textLen=beforeLen; }  // the same prompt again
        else if(kind<78){ text[rnd(textLen)]=1000+(int)rnd(9000);add(2);user(size()); } // edit anywhere
        else if(kind<86){ unsigned at=MIN(beforeLen-1,rnd(600));memcpy(text,before,beforeLen*4ul);textLen=beforeLen;text[textLen-1-at]=77; } // edit near the end
        else if(kind<90){ unsigned at=0;while(at<textLen && text[at]!=3) at++;textLen=at?at:1;user(size()); } // new chat, same system
        else if(kind<94){ textLen=1+rnd(textLen);user(size()); }                  // branch
        else textLen=1+rnd(textLen);                                             // shorter prompt
        if(!rnd(5)){                                                             // a cut inside, then the whole again
            beforeLen=textLen;memcpy(before,text,textLen*4ul);
            unsigned back=rnd(3)?1+rnd(200):rnd(textLen);
            request(back<textLen?textLen-back:1,1+rnd(3000),-1);
            memcpy(text,before,beforeLen*4ul);textLen=beforeLen;
        }
        beforeLen=textLen;memcpy(before,text,textLen*4ul);
        request(textLen,1+rnd(rnd(4)?300:2500),rnd(8)?-1:(int)rnd(30));
        if(textLen<beforeLen){ memcpy(text,before,beforeLen*4ul);textLen=beforeLen; }
        for(unsigned j=1;j<ckCount;j++) require(ck[j-1].at<ck[j].at,"order");
        require(ckCount<=CK_SLOTS && (!ckCount || ck[ckCount-1].at<=ckClean),"lineage");
    }
    require(kinds[0] && kinds[1] && kinds[2] && (!longOn || drafted),"coverage");
    printf("ok: cold %u warm %u restored %u, crossing 8192 %u, long with drafts %u, repeated %u, prefill skipped %.0f%%\n",
           kinds[0],kinds[1],kinds[2],crossed,drafted,repeats,100.*skipped/total);
}return 0; }
