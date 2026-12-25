// nano_prompt_mqa vs promptAttention() from src/metal/nano.m on a recording
// encoder made of plain objects. CPU only, no Metal device. See nano_prompt_mqa.sh.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stddef.h>
#include <sys/mman.h>
#include <unistd.h>
typedef id<MTLBuffer> Buffer;
typedef struct { Buffer b; size_t off,stride; } Ref;
_Static_assert(sizeof(Ref)==24 && offsetof(Ref,off)==8,"Ref");
extern void nano_prompt_mqa(id<MTLComputeCommandEncoder>,const Ref *,unsigned,unsigned,id<MTLComputePipelineState> const *);
static id<MTLComputePipelineState> __unsafe_unretained tileStore[5],*mqaTile=tileStore;

// Verbatim copy of the C version.
static void promptAttention(id<MTLComputeCommandEncoder> enc,const Ref *a,unsigned rows,unsigned maxTile){
    const unsigned *p=(const unsigned *)((const char *)a[3].b.contents+a[3].off);
    unsigned dense=p[1]<2048?MIN(rows,2048-p[1]):0;
    const unsigned stride[]={16896*4,0,4096*4,8,2048*4};
    for(unsigned at=0;at<rows;){
        unsigned n=at>=dense?1:MIN(maxTile,dense-at);
        if(n==3) n=2;
        unsigned count=((n==1?rows:dense)-at)/n;
        [enc setComputePipelineState:mqaTile[n]];
        for(unsigned j=0;j<5;j++)
            [enc setBuffer:a[j].b offset:a[j].off+at*stride[j] atIndex:j];
        [enc dispatchThreadgroups:MTLSizeMake(16,count,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
        at+=n*count;
    }
}

static unsigned long long cases;
static unsigned rows_,start_,tile_;
static void check(int ok,const char *msg){
    if(!ok){fprintf(stderr,"nano_prompt_mqa: %s (rows %u, context %u, tile %u)\n",msg,rows_,start_,tile_);exit(1);}
}
// Everything a callee may destroy.
#define CLOBBER() __asm__ volatile( \
    ".irp r,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17\nmov x\\r,#-1\n.endr\n" \
    ".irp r,0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31\nfmov d\\r,x1\n.endr\n" \
    :::"x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17", \
    "v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26", \
    "v27","v28","v29","v30","v31","cc")
typedef struct { uint64_t kind,a,b,c,d,e,f; } Event;
@interface Encoder : NSObject { @public Event events[4096]; unsigned n,ranged,single; } @end
@implementation Encoder
- (void)add:(Event)e { check(n<4096,"runaway encoder");events[n++]=e; }
- (void)setComputePipelineState:(id)p { [self add:(Event){.kind=1,.a=(uint64_t)p}];CLOBBER(); }
- (void)setBuffer:(id)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
    single++;[self add:(Event){.kind=2,.a=(uint64_t)b,.b=off,.c=i}];
}
- (void)setBuffers:(const id *)b offsets:(const NSUInteger *)off withRange:(NSRange)r {
    ranged++;
    for(NSUInteger i=0;i<r.length;i++) [self add:(Event){.kind=2,.a=(uint64_t)b[i],.b=off[i],.c=r.location+i}];
    CLOBBER();
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    [self add:(Event){3,g.width,g.height,g.depth,t.width,t.height,t.depth}];
    *(volatile MTLSize *)&g=MTLSizeMake(91,92,93);*(volatile MTLSize *)&t=MTLSizeMake(94,95,96);
    CLOBBER();
}
@end
@interface Memory : NSObject { @public char *base; unsigned reads; } @end
@implementation Memory
- (void *)contents { reads++;return base; }
@end

// The routine with known callee-saved registers; returns how many changed.
uint64_t mqaABI(id,const Ref *,unsigned,unsigned,id const *);
__asm__(".text\n.p2align 2\n_mqaABI:\n"
    "stp x29,x30,[sp,#-160]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "bl _nano_prompt_mqa\nmov x0,#0\nmov x2,sp\ncmp x2,x29\ncinc x0,x0,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x0,x0,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x0,x0,ne\n.endr\n"
    "mov sp,x29\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#160\nret\n");

// n bytes ending at an unreadable page.
static char *edge(size_t n){
    size_t page=(size_t)getpagesize();
    char *p=mmap(NULL,2*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    check(p!=MAP_FAILED && !mprotect(p+page,page,PROT_NONE),"mmap");
    return p+page-n;
}
static uint64_t rng=88172645463325252ULL;
static uint64_t rnd(void){ rng^=rng<<13;rng^=rng>>7;return rng^=rng<<17; }
static Encoder *want,*got;
static Memory *memory;
static Ref *refs;
static unsigned *params;
static void compare(unsigned rows,unsigned start,unsigned tile){
    Ref before[5];
    rows_=rows;start_=start;tile_=tile;
    params[0]=(unsigned)rnd();params[1]=start;
    memcpy(before,refs,sizeof before);
    want->n=got->n=got->ranged=got->single=0;
    promptAttention((id)want,refs,rows,tile);
    memory->reads=0;
    check(!mqaABI(got,refs,rows,tile,(id const *)mqaTile),"callee-saved register changed");
    check(got->n==want->n,"event count");
    check(!memcmp(got->events,want->events,got->n*sizeof(Event)),"event differs");
    check(!got->single && got->ranged==got->n/7 && got->n%7==0,"bindings are not ranged");
    check(memory->reads==(rows!=0),"params contents");
    check(!memcmp(before,refs,sizeof before) && params[1]==start,"arguments changed");
    cases++;
}
static void shuffle(int large){
    for(unsigned j=0;j<5;j++){
        if(j!=3) refs[j]=(Ref){(Buffer)(0x1000+(rnd()&0xfffffff0)),large?rnd()>>20:(rnd()&0xffff)*16,rnd()};
        else{ // the row offset carries past 4 GiB
            refs[3].stride=rnd();
            refs[3].off=large?(1ull<<32)-16*(1+(rnd()&63)):(rnd()&0xffff)*16;
            memory->base=(char *)((uintptr_t)params-refs[3].off);
        }
    }
}
int main(void){
    @autoreleasepool {
        want=[Encoder new];got=[Encoder new];memory=[Memory new];
        mqaTile=(void *)edge(5*sizeof(id));
        for(unsigned i=0;i<5;i++) mqaTile[i]=(id)(uintptr_t)(0x7000+i*16);
        refs=(Ref *)edge(5*sizeof(Ref));
        params=(unsigned *)edge(8);
        refs[3].b=(Buffer)memory;
        shuffle(0);
        // Every row count and tile, every distance to the end of the window.
        for(unsigned tile=1;tile<=4;tile++) for(unsigned rows=0;rows<=512;rows++){
            shuffle(rows&1);
            for(unsigned left=0;left<=rows+5;left++) compare(rows,2048-left,tile);
            static const unsigned far[]={0,1,2,3,1000,1535,2049,2050,4096,65535,0x7fffffff,0x80000000,0xffffffff};
            for(unsigned i=0;i<sizeof far/sizeof *far;i++) compare(rows,far[i],tile);
        }
        for(unsigned i=0;i<200000;i++){
            shuffle(i&1);
            compare((unsigned)(rnd()%(i%16?513:70000)),(unsigned)(rnd()%(i%3?2100:70000)),1+(unsigned)(rnd()&3));
        }
        printf("%llu cases, command streams identical\n",cases);
    }
    return 0;
}
