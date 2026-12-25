// The worker's real main() on the fake Metal device of nano_mtp_only_test.m.
// TRACE=file: whole requests, mtpEncodeRows calls routed by MTP_ROWS=c|native.
// PART=i/n: direct differential of nativeMtpRows against mtpEncodeRows: every
// Metal message with its arguments, the CPU-written words and the result.
// The fake encoder scribbles over the by-reference sizes and over all
// caller-saved registers. PART=time: CPU time per call.
#include "nano_mtp_only_test.m"
typedef struct { uintptr_t kind,a,b,c,d,e,f; } Msg;
static Msg *logNow;
static unsigned logCount;
enum { LOG_MAX=4096 };
static void put(uintptr_t k,uintptr_t a,uintptr_t b,uintptr_t c,uintptr_t d,uintptr_t e,uintptr_t f){
    if(!logNow) return;
    require(logCount<LOG_MAX-1,"log");logNow[logCount++]=(Msg){k,a,b,c,d,e,f};
}
static void trash(void){
    __asm__ volatile("mov x0,#-1\nmov x1,x0\nmov x2,x0\nmov x3,x0\nmov x4,x0\nmov x5,x0\nmov x6,x0\nmov x7,x0\nmov x8,x0\nmov x9,x0\nmov x10,x0\n"
        "mov x11,x0\nmov x12,x0\nmov x13,x0\nmov x14,x0\nmov x15,x0\nmov x16,x0\nmov x17,x0\n"
        "movi v0.16b,#255\nmovi v1.16b,#255\nmovi v2.16b,#255\nmovi v3.16b,#255\nmovi v4.16b,#255\nmovi v5.16b,#255\nmovi v16.16b,#255\nmovi v17.16b,#255\n"
        "movi v18.16b,#255\nmovi v19.16b,#255\nmovi v20.16b,#255\nmovi v21.16b,#255\n"
        :::"x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17","cc",
        "v0","v1","v2","v3","v4","v5","v16","v17","v18","v19","v20","v21");
}
static int quiet;
static void sizes(uintptr_t kind,MTLSize *a,MTLSize *g){
    put(kind,a->width,a->height,a->depth,g->width,g->height,g->depth);
    *(volatile MTLSize *)a=MTLSizeMake(77,77,77);*(volatile MTLSize *)g=MTLSizeMake(99,99,99);
}
@interface LogEncoder : NSObject @end
@implementation LogEncoder
- (void)setComputePipelineState:(id)p { if(quiet) return;put(1,(uintptr_t)p,0,0,0,0,0);trash(); }
- (void)setBuffer:(id)b offset:(NSUInteger)o atIndex:(NSUInteger)i { if(quiet) return;put(2,i,(uintptr_t)b,o,0,0,0);trash(); }
- (void)setBuffers:(const id *)b offsets:(const NSUInteger *)o withRange:(NSRange)r {
    if(quiet) return;
    for(NSUInteger i=0;i<r.length;i++) put(2,r.location+i,(uintptr_t)b[i],o[i],0,0,0);
    trash();
}
- (void)memoryBarrierWithScope:(NSUInteger)s { put(3,s,0,0,0,0,0); }
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)g { if(quiet) return;sizes(4,&a,&g);trash(); }
- (void)dispatchThreadgroupsWithIndirectBuffer:(id)b indirectBufferOffset:(NSUInteger)o threadsPerThreadgroup:(MTLSize)g {
    if(quiet) return;
    MTLSize a=MTLSizeMake((uintptr_t)b,o,0);sizes(6,&a,&g);trash();
}
- (void)dispatchThreads:(MTLSize)a threadsPerThreadgroup:(MTLSize)g { if(quiet) return;sizes(5,&a,&g);trash(); }
@end
static unsigned nativeCalls,cCalls;
static int useNative;
void rowsCall(id<MTLComputeCommandEncoder> enc,unsigned pos,int propose){
    if(useNative){nativeCalls++;nativeMtpRows(enc,pos,propose);}
    else {cCalls++;mtpEncodeRows(enc,pos,propose);}
}
__attribute__((destructor)) static void calls(void){ if(trace) fprintf(stderr,"row encoder calls: native %u, C %u\n",nativeCalls,cCalls); }
// Sentinels in every callee-saved register around the assembly function.
extern int rowsGuard(id,const NanoMtpRows *,unsigned,int,uint64_t *);
__asm__(".text\n.p2align 2\n.globl _rowsGuard\n_rowsGuard:\n"
    "stp x29,x30,[sp,#-176]!\nstp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x4,[sp,#160]\nmov x29,sp\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#0x5a00+\\r\n.endr\n.irp r,8,9,10,11,12,13,14,15\nmov x9,#0x6b00+\\r\nfmov d\\r,x9\n.endr\n"
    "bl _nano_mtp_rows\nmov x9,sp\ncmp x9,x29\ncset x10,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x9,#0x5a00+\\r\ncmp x\\r,x9\ncinc x10,x10,ne\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nmov x9,#0x6b00+\\r\nfmov x11,d\\r\ncmp x11,x9\ncinc x10,x10,ne\n.endr\n"
    "ldr x11,[sp,#160]\nstr x10,[x11]\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\nldp x29,x30,[sp],#176\nret\n");
static uint64_t seed=20261224;
static unsigned rnd(unsigned n){
    uint64_t z=seed+=0x9e3779b97f4a7c15ULL;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;
    return (unsigned)((z^(z>>31))>>32)%n;
}
static void config(unsigned select,unsigned traced,unsigned high){
    mtpForkSelectMode=select;mtpForkTrace=traced;mtpHighCap=high?high<=128?128:256:0;mtpHighCount=high;
}
static size_t argBytes,metaBytes;
static void clear(void){
    memset(mtpArgs,0xc3,argBytes);
    for(unsigned j=0;j<3;j++) memset(mtpIndexWords[j],0xc3,metaBytes);
}
static void timing(id enc){
    quiet=1;mtpLong=1;config(3,0,20);
    for(unsigned c=0;c<4;c++){
        unsigned pos=(unsigned[]){300,300,4100,4100}[c],rows=c%2?3:1;
        double best[2]={1e9,1e9};
        for(unsigned k=0;k<40;k++) for(unsigned v=0;v<2;v++){
            uint64_t a=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            for(unsigned i=0;i<200;i++){mtpSynced=pos-rows;if(v) nativeMtpRows(enc,pos,1);else mtpEncodeRows(enc,pos,1);}
            best[v]=MIN(best[v],(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-a)/200e3);
        }
        printf("position %u, %u rows: C %.2f us, ASM %.2f us per call on an empty encoder\n",pos,rows,best[0],best[1]);
    }
}
void rowsStart(void){ // before the first request
    const char *mode=getenv("MTP_ROWS"),*part=getenv("PART");
    useNative=mode && !strcmp(mode,"native");
    if(!part) return;
    id enc=[LogEncoder new];
    mtpMode=5;mtpBatch=1;mtpSkipTaps=mtpGather=mtpLinear=1;
    static int32_t other[CTX+1];
    int32_t *first=ids;
    for(unsigned t=0;t<=CTX;t++){ids[t]=rnd(262144);other[t]=rnd(262144);}
    if(!strcmp(part,"time")){timing(enc);exit(0);}
    unsigned id=0,parts=1,cases=0,rowsSeen=0,chunks=0,wraps=0,sparse=0,shaped=0,kinds[4]={0};
    sscanf(part,"%u/%u",&id,&parts);seed+=id*1000003ULL;
    static Msg logs[2][LOG_MAX];
    static unsigned table[YIELD_WORDS];
    require(yieldMask==3,"set NANO_YIELD=3");
    argBytes=mtpParams.b.length;metaBytes=mtpIndexParams[0].b.length;
    char *want=malloc(argBytes),*meta=malloc(3*metaBytes);
    const unsigned edge[]={1,2,3,127,128,129,1023,1024,1025,2046,2047,2048,2049,2050,3071,4096,CTX-3,CTX-2,CTX-1,CTX};
    enum { EDGES=sizeof edge/sizeof *edge };
    unsigned total=20000/parts;
    for(unsigned c=0;c<total;c++) @autoreleasepool {
        unsigned pos=c<EDGES*8?edge[c%EDGES]:1+rnd(c%3?6000:CTX),most=MIN(pos,mtpCapacity);
        unsigned rows=c%7==0?1+rnd(most):c%7==1?most:MIN(most,1+rnd(c%7==2?20:4));
        int propose=c%5!=4 && pos<=CTX-3; // mtpPropose needs three positions
        mtpLong=pos+2<=2048 && rnd(3)==0?0:1;
        unsigned kind=rnd(4);kinds[kind]++;
        config(kind==1?1+rnd(3):kind==3?rnd(4):0,kind==2,kind==3?1+rnd(256):0);
        yieldActive=c%2;shaped+=yieldActive && propose;yieldBind();
        ids=rnd(2)?other:first;
        unsigned start=pos-rows,synced[2],count[2];
        for(unsigned v=0;v<2;v++){
            memset(logs[v],0,sizeof logs[v]);
            if(v){quiet=1;mtpSynced=start;nativeMtpRows(enc,pos,propose);quiet=0;} // refreshes the table for the guard
            clear();memset(yieldWords,0xa5,YIELD_WORDS*4);
            logNow=logs[v];logCount=0;mtpSynced=start;
            if(!v) mtpEncodeRows(enc,pos,propose);
            else if(c/2%2) nativeMtpRows(enc,pos,propose);
            else { // the same call with register sentinels
                uint64_t bad=1;
                mtpRows.synced=start;
                mtpSynced=rowsGuard(enc,&mtpRows,pos,propose,&bad);
                require(!bad,"callee-saved register or stack changed");
            }
            synced[v]=mtpSynced;count[v]=logCount;logNow=NULL;
            if(!v){memcpy(table,yieldWords,sizeof table);memcpy(want,mtpArgs,argBytes);for(unsigned j=0;j<3;j++) memcpy(meta+j*metaBytes,mtpIndexWords[j],metaBytes);}
        }
        if(count[0]!=count[1] || memcmp(logs[0],logs[1],sizeof *logs)){
            unsigned k=0;
            while(!memcmp(logs[0]+k,logs[1]+k,sizeof(Msg))) k++;
            printf("case %u: rows %u..%u propose %d keys %u kind %u, message %u of %u/%u\n",c,start,pos,propose,mtpLong,kind,k,count[0],count[1]);
            for(unsigned v=0;v<2;v++) printf("  %s: %lu %lx %lx %lx %lx\n",v?"ASM":"C",logs[v][k].kind,logs[v][k].a,logs[v][k].b,logs[v][k].c,logs[v][k].d);
            require(0,"messages differ");
        }
        require(synced[0]==synced[1],"synced position differs");
        require(!memcmp(want,mtpArgs,argBytes),"draft arguments differ");
        require(!memcmp(table,yieldWords,sizeof table),"group counts differ");
        for(unsigned j=0;j<3;j++) require(!memcmp(meta+j*metaBytes,mtpIndexWords[j],metaBytes),"index words differ");
        cases++;rowsSeen+=rows;chunks+=rows>129;wraps+=start/mtpCapacity!=(pos-1)/mtpCapacity;sparse+=propose && pos>=2048;
    }
    require(chunks && wraps && sparse && shaped && kinds[0] && kinds[1] && kinds[2] && kinds[3],"weak case mix");
    yieldActive=0;yieldBind();
    // Rejected before a single message.
    logNow=logs[0];logCount=0;mtpRows.ids=first;
    struct { unsigned synced,pos,keys;int propose,want; } bad[]={{5,5,1,1,-1},{6,5,1,0,-1},{0,mtpCapacity+1,1,1,-1},{2046,2048,0,1,-2},{2047,2050,0,0,-2},
        {(unsigned)mtpParamCapacity+1,(unsigned)mtpParamCapacity+2,1,0,-3}};
    for(unsigned j=0;j<6;j++){
        mtpRows.synced=bad[j].synced;mtpRows.keys=bad[j].keys;
        require(nano_mtp_rows(enc,&mtpRows,bad[j].pos,bad[j].propose)==bad[j].want && !logCount,"invalid call accepted");
    }
    mtpRows.synced=2047;mtpRows.keys=0; // the last flush that needs no keys
    require(nano_mtp_rows(enc,&mtpRows,2049,0)==2048 && logCount,"valid flush refused");
    printf("%u cases exact (%u rows; %u over one batch, %u across the ring end, %u sparse, %u shaped; plain %u, CDF %u, traced %u, high %u)\n",
           cases,rowsSeen,chunks,wraps,sparse,shaped,kinds[0],kinds[1],kinds[2],kinds[3]);
    exit(0);
}
