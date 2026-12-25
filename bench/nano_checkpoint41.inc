// NANO_CHECKPOINT=1: a prompt that leaves the previous history restarts from a
// saved recurrent state instead of position zero, with the bits of a cold run.
//
// KV rows and index keys below the restart are still in place; only the
// recurrent state (slot c&7 of every states[]) and the one pending MTP input
// row c-1 are copied. A cold prefill splits a prompt by nano_prompt_step, so a
// checkpoint is used only when the same walk over the NEW prompt gives the
// same steps up to c. Rows after a decode continuation are never saved.
// The GPU is idle in both hooks: every command has been waited for.
//
// All checkpoints belong to one lineage, ckIds[0,ckClean): rows written by
// prefill steps ckSteps[], counted from position zero. Starting a request at r
// overwrites the rows from r on, so everything beyond r is dropped first.
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <time.h>
#define CK_SLOTS 8u                 // 8 x 31.7 MB < 256 MiB
#define CK_BYTES (256u<<20)
#define CK_POSITIONS 65536u
#define CK_MIN 64u                  // cheaper to recompute below this
#define CK_SPACING 1024u
#ifndef CK_NEEDS_MTP
// Historical test fixture before the long-context draft policy.
#define CK_NEEDS_MTP(prompt) ((prompt)<8192u)
#endif
#define CK_ROW 12288u
typedef struct { unsigned at,step,mtp; unsigned char *data; } Checkpoint;
static Checkpoint ck[CK_SLOTS];     // [0,ckCount) ordered by position; the rest are free
static int ckMode,ckHash,ckLive;
static unsigned ckCount,ckClean,ckSteps,ckPrompt,ckLast,ckRoot;
static int32_t ckIds[CK_POSITIONS];
static unsigned ckStep[CK_POSITIONS];
static size_t ckState;              // bytes of all recurrent slots
static struct { unsigned saved,evicted,restored,nomtp;unsigned long long tokens; } ckStats;

static void initCheckpoint(void){
    const char *mode=getenv("NANO_CHECKPOINT");
    ckHash=getenv("NANO_CHECKPOINT_HASH")!=NULL;
    require(!mode || !strcmp(mode,"0") || !strcmp(mode,"1"),"invalid NANO_CHECKPOINT (0|1)");
    ckState=0;
    for(unsigned i=0;i<nstates;i++) ckState+=states[i].length/8;
    ckMode=mode && *mode=='1' && nstates && nstates<=80 && (ckState+CK_ROW)*CK_SLOTS<=CK_BYTES;
    if(mode && *mode=='1')
        fprintf(stderr,"checkpoint: %s, %u x %.1f MB\n",ckMode?"on":"off, over budget",CK_SLOTS,(ckState+CK_ROW)/1e6);
}
// Copies slot at&7 of every recurrent buffer and the pending MTP row.
static void ckCopy(unsigned char *data,unsigned at,int save,int mtp){
    size_t offset[80],sum=0;
    for(unsigned i=0;i<nstates;i++){ offset[i]=sum;sum+=states[i].length/8; }
    const size_t *start=offset;
    dispatch_apply(nstates,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i){
        size_t n=states[i].length/8;
        unsigned char *live=(unsigned char *)states[i].contents+(at&7)*n;
        memcpy(save?data+start[i]:live,save?live:data+start[i],n);
    });
    if(!mtp) return;
    unsigned char *row=(unsigned char *)mtpInput.b.contents+((at-1)&1023)*(size_t)CK_ROW;
    memcpy(save?data+sum:row,save?row:data+sum,CK_ROW);
}
static void ckTruncate(unsigned at,unsigned steps){
    while(ckCount && ck[ckCount-1].at>at) ckCount--;
    ckClean=at;ckSteps=steps;
}
static void ckSave(unsigned at){
    if(ckCount==CK_SLOTS){
        // Drop the one whose loss adds the fewest rows to a later restart,
        // but not the start of the last step, for a repeated prompt, or the
        // end of the system part, for a new chat.
        unsigned drop=0,gap=UINT_MAX;
        for(unsigned i=0;i<CK_SLOTS;i++){
            unsigned next=i+1<CK_SLOTS?ck[i+1].at:at,g=next-(i?ck[i-1].at:0);
            if(ck[i].at!=ckLast && ck[i].at!=ckRoot && g<gap){ gap=g;drop=i; }
        }
        Checkpoint old=ck[drop];
        memmove(ck+drop,ck+drop+1,(CK_SLOTS-1-drop)*sizeof *ck);
        ck[--ckCount]=old;
        ckStats.evicted++;
    }
    Checkpoint *c=ck+ckCount;
    if(!c->data){
        void *p=mmap(NULL,ckState+CK_ROW,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        if(p==MAP_FAILED) return;
        c->data=p;
    }
    // After a prompt step only row at-1 is pending. Anything else: no MTP.
    int mtp=CK_NEEDS_MTP(ckPrompt) && nano_mtp_host.count==at && *nano_mtp_host.synced==at-1;
    ckCopy(c->data,at,1,mtp);
    c->at=at;c->step=ckSteps;c->mtp=mtp;
    ckCount++;ckStats.saved++;
}
static unsigned ckCode(const NanoSpanState *s){ return s->width|(s->tail!=0)<<10|s->activeTile<<11; }
// Called by nano_serve.S for every accepted request. start is the direct
// continuation or 0; returns the position to continue from.
unsigned nano_checkpoint_begin(const NanoGeneration *g,unsigned start,unsigned prompt){
    ckLive=0;ckPrompt=prompt;
    if(!ckMode) return start;
    const int32_t *new=g->linear->ids;
    unsigned common=nano_prefix(ckIds,new,MIN(ckClean,prompt-1));
    // The cold partition of the new prompt: how far it repeats the recorded one.
    NanoSpanState span={.eos=g->linear->eos,.tile=g->tile};
    unsigned pos=0,k=0;
    while(k<ckSteps){
        unsigned w=nano_prompt_step(new,pos,prompt,&span,g->spanFlags);
        if(pos+w>common || ckCode(&span)!=ckStep[k]) break;
        pos+=w;k++;
    }
    unsigned from=start,boundary=pos;
    const char *kind=start?"warm":"cold";
    if(start){
        // Decoded rows follow the clean ones, unless nothing was decoded.
        ckLive=start==ckClean && pos==start;
        if(start<ckClean) ckTruncate(0,0);
    }else{
        unsigned i=ckCount;
        while(i && (ck[i-1].at>pos || (CK_NEEDS_MTP(prompt) && !ck[i-1].mtp))){
            ckStats.nomtp+=ck[i-1].at<=pos;i--;
        }
        if(i){
            const Checkpoint *c=ck+i-1;
            int mtp=CK_NEEDS_MTP(prompt);
            from=c->at;kind="restored";
            ckCopy(c->data,from,0,mtp);
            nano_mtp_host.count=mtp?from:0;
            *nano_mtp_host.synced=mtp?from-1:0;
            ckTruncate(from,c->step);
            ckStats.restored++;ckStats.tokens+=from;
        }else ckTruncate(0,0);
        ckLive=1;
    }
    if(ckLive){
        // Starts of the last step and of the one with the first user turn (3).
        unsigned user=0;
        while(user<prompt && new[user]!=3) user++;
        span=(NanoSpanState){.eos=g->linear->eos,.tile=g->tile};
        for(pos=ckLast=ckRoot=0;pos<prompt;pos+=nano_prompt_step(new,pos,prompt,&span,g->spanFlags)){
            ckLast=pos;
            if(pos<=user) ckRoot=pos;
        }
    }
    if(ckHash) fprintf(stderr,"checkpoint: prompt %u start %u %s common %u boundary %u valid %u saved %u evicted %u restored %u tokens %llu nomtp %u\n",
            prompt,from,kind,common,boundary,ckCount,ckStats.saved,ckStats.evicted,ckStats.restored,ckStats.tokens,ckStats.nomtp);
    return from;
}
static uint64_t ckDigest(uint64_t h,const void *p,size_t bytes){
    const uint64_t *w=p;
    for(size_t i=0;i<bytes/8;i++) h=(h^w[i])*0x9e3779b97f4a7c15ull,h^=h>>29;
    return h;
}
// Everything later steps read, at the end of a prompt.
static void ckReport(const int32_t *new,unsigned at){
    uint64_t state=ckDigest(1,new,at/2*8ul),kv=1,mtp=1;
    unsigned caches=0;
    for(unsigned i=0;i<nstates;i++){
        size_t n=states[i].length/8;
        state=ckDigest(state,(char *)states[i].contents+(at&7)*n,n);
    }
    for(unsigned i=0;i<block.n;i++){
        const Step *s=block.steps+i;
        if(s->pipeline==pipelines[@"cache_kv"]){ kv=ckDigest(kv,s->args[2].b.contents,at*1024ul);caches++; }
        if(s->pipeline==pipelines[@"index_key"]){ kv=ckDigest(kv,s->args[3].b.contents,at*256ul);caches++; }
    }
    if(CK_NEEDS_MTP(ckPrompt)){
        unsigned done=*nano_mtp_host.synced;
        mtp=ckDigest(nano_mtp_host.count*65536ull+done,mtpBody.steps[6].args[2].b.contents,done*1024ul);
        mtp=ckDigest(mtp,mtpKey.steps[1].args[3].b.contents,done*256ul);
        for(unsigned t=done;t<at;t++) mtp=ckDigest(mtp,(char *)mtpInput.b.contents+(t&1023)*(size_t)CK_ROW,CK_ROW);
    }
    fprintf(stderr,"checkpoint hash prompt %u caches %u state %016llx kv %016llx mtp %016llx\n",at,caches,
            (unsigned long long)state,(unsigned long long)kv,(unsigned long long)mtp);
}
// Called by nano_generate.S between steps while pos<=prompt. span describes
// the step that ended at pos; the first call of a request has none.
void nano_checkpoint_step(const NanoGeneration *g,unsigned pos,const NanoSpanState *span){
    static unsigned reported;
    const int32_t *new=g->linear->ids;
    if(ckHash){
        if(pos<ckPrompt) reported=0;
        else if(!reported){ reported=1;ckReport(new,pos); }
    }
    if(!ckLive || pos==ckClean) return;
    if(ckClean+span->width!=pos || pos>CK_POSITIONS){ ckLive=0;return; }
    memcpy(ckIds+ckClean,new+ckClean,(pos-ckClean)*4ul);
    ckStep[ckSteps++]=ckCode(span);
    ckClean=pos;
    if(pos<CK_MIN) return;
    unsigned before=ckCount?ck[ckCount-1].at:0;
    unsigned spacing=MAX(CK_SPACING,(ckPrompt+CK_SLOTS-3)/(CK_SLOTS-2));
    if(pos==ckPrompt || pos-before>=(pos==ckLast || pos==ckRoot?512:spacing)) ckSave(pos);
}
