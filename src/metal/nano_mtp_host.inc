// Pinned bindings shared with nano_mtp_host.S. Only one worker per process.
#include "nano_mtp_rows.inc"
#include <fcntl.h>

// Only the two target shards may supply sparse experts. The temporary
// buffers stay owned until nano_mtp_pack has waited for the last layer.
static int directFD[2]={-1,-1};
typedef struct {
    Buffer buffer;
    void *dst;
    size_t offset,length;
    int fd,failed;
} StageRead;
_Static_assert(sizeof(StageRead)==40 && offsetof(StageRead,fd)==32,"stage ABI");
extern int nano_gguf_keep(gguf_file_t *,const char *,int *);
extern int nano_mtp_pack(id,Step *,unsigned,unsigned,StageRead *);
#include "../../bench/nano_autoload.inc"
static int packSparse(void){
    autoloadPause();
    StageRead reads[28];
    Buffer slots[2]={nil,nil};
    int staged=directFD[0]>=0 && directFD[1]>=0 && sparsePack.n==28;
    for(unsigned i=0;i<2 && staged;i++)
        staged=fcntl(directFD[i],F_NOCACHE,1)==0;
    size_t largest=0;
    for(unsigned i=0;i<28 && staged;i++){
        Ref src=sparsePack.steps[i].args[0];
        uintptr_t ptr=(uintptr_t)src.b.contents;
        unsigned shard=ptr-(uintptr_t)file.mmap_base>=file.mmap_size;
        const gguf_file_t *g=shard?&second:&file;
        size_t off=ptr-(uintptr_t)g->mmap_base;
        if(off>=g->mmap_size){staged=0;break;}
        size_t len=src.b.length;
        largest=MAX(largest,len);
        reads[i]=(StageRead){nil,NULL,off,MIN(len,g->mmap_size-off),directFD[shard],0};
    }
    for(unsigned i=0;i<2 && staged;i++){
        slots[i]=[gpu newBufferWithLength:largest options:MTLResourceStorageModeShared];
        staged=slots[i]!=nil && slots[i].contents!=NULL;
    }
    if(staged) for(unsigned i=0;i<28;i++){
        reads[i].buffer=slots[i&1];
        reads[i].dst=slots[i&1].contents;
    }
    int ok=nano_mtp_pack(queue,sparsePack.steps,sparsePack.n,1,staged?reads:NULL);
    int taken=autoloadResume();
    for(unsigned i=0;i<2;i++){
        if(!taken){
            if(directFD[i]>=0) close(directFD[i]);
            directFD[i]=-1;
        }
        [slots[i] release];
    }
    if(staged){
        unsigned good=0;
        for(unsigned i=0;i<28;i++) good+=!reads[i].failed;
        fprintf(stderr,"direct sparse reads %u/28\n",good);
    }
    return ok;
}
typedef struct {
    unsigned prompt, count, begin, cap;
    unsigned *synced,*highCount,*highIds,*age;
    int32_t **tokens;
    Step *read,*linear;
    id ring;
    unsigned *params,*control;
    NanoMtpRows *rows;
    Step *choices[4];
    unsigned plain,targetOnly,longDraft;
} MtpHost;
_Static_assert(offsetof(MtpHost,targetOnly)==140 && offsetof(MtpHost,longDraft)==144,"long draft ABI");
_Static_assert(offsetof(MtpHost,synced)==16 && offsetof(MtpHost,read)==56 &&
               offsetof(MtpHost,control)==88 && offsetof(MtpHost,plain)==136 &&
               offsetof(NanoMtpRows,root)==32 && offsetof(NanoMtpRows,plain)==456 &&
               offsetof(Step,args)==32 &&
               sizeof(Ref)==24 && sizeof(Step)==224,"MTP host ABI");
MtpHost nano_mtp_host;
static void initMtpHost(void){
    require(mtpCapacity==1024 && !treeQueue,"native MTP geometry");
    mtpMode=5;mtpBatch=mtpLong=1;
    mtpForkSelectConfig(957);
    mtpForkHighConfig(957);
    (void)nativeMtpRows; // differential harness entry
    mtpRowsInit();
    mtpRows.keys=1;
    nano_mtp_host=(MtpHost){0,0,0,mtpHighCap,&mtpRows.synced,&mtpHighCount,mtpHighIdsWords,
        mtpHighRecency,&ids,mtpRead.steps,&mtpLinearStep,mtpInput.b,paramWords,controlWords,
        &mtpRows,{mtpForkSelectMode?mtpForkSel1.steps:mtpFork.steps,
                  mtpForkSelectMode?mtpForkSel2.steps:mtpChoose.steps,
                  mtpForkHigh1.steps,mtpForkHigh2.steps},!mtpForkSelectMode,0,0};
    const char *extend=getenv("NANO_LONG_DRAFT");
    if(extend){
        require(!strcmp(extend,"0") || !strcmp(extend,"1"),"invalid NANO_LONG_DRAFT");
        nano_mtp_host.longDraft=extend[0]=='1';
    }
    unsigned replaced=0;
    for(unsigned j=0;j<commitTree.n;j++) if(commitTree.steps[j].args[0].b==taps.b){
        nano_copy(&commitTree.steps[j],&mtpGatherStep,sizeof(Step));
        replaced++;
    }
    require(replaced==1,"native MTP gather binding");
    fprintf(stderr,"native MTP 957: CDF %u high %u\n",mtpForkSelectMode,mtpHighCap);
}
