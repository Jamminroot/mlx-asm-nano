// nano_autoload_lane and its C side on small files, without Metal: plan
// coverage, exact bytes requested, EINTR, short reads, EIO, EOF, memory
// pressure, stop and resume, descriptor ownership and callee-saved registers.
// pread, mincore and close are replaced in both objects (nano_autoload.sh).
#include <assert.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "../src/gguf.h"
#define MIN(a,b) ((a)<(b)?(a):(b))
#define require(ok,why) do{ if(!(ok)){ fprintf(stderr,"%s\n",why);exit(1); } }while(0)
static gguf_file_t file,second;
ssize_t test_pread(int,void *,size_t,off_t);
int test_mincore(const void *,size_t,char *);
int test_close(int);int test_fcntl(int,int,...);
#define close test_close
#define fcntl test_fcntl
#include "nano_autoload.inc"
#undef close
#undef fcntl
#define SAY(...) do{ printf(__VA_ARGS__);putchar('\n'); }while(0)
#define OK(c) do{ if(!(c)){ fprintf(stderr,"line %d: %s\n",__LINE__,#c);exit(1); } }while(0)
enum { MB=1<<20 };
static int realFd[2],keep[2];
static size_t fileBytes[2];
static _Atomic unsigned char *seen[2];  // per 512 bytes
static atomic_uint calls,closes,probes,active,nocacheReads;
static unsigned fault,faultAt,slow,resident; // resident: percent of warm chunks
static char *contents[2];
static int shard(int fd){ return fd==keep[0]?0:fd==keep[1]?1:-1; }
ssize_t test_pread(int fd,void *to,size_t n,off_t off){
    unsigned k=atomic_fetch_add(&calls,1);
    int s=shard(fd);OK(s>=0 && n && n<=4*MB && off>=0 && (size_t)off+n<=fileBytes[s]);
    OK((char *)to>=autoload.buffer && (char *)to+n<=autoload.buffer+(size_t)AUTOLOAD_LANES*AUTOLOAD_CHUNK);
    OK(!nocacheReads);
    atomic_fetch_add(&active,1);
    if(slow) usleep(slow);
    ssize_t r;
    if(fault==1 && k%3==1){errno=EINTR;r=-1;}
    else if(fault==3 && k==faultAt){errno=EIO;r=-1;}
    else if(fault==4 && k==faultAt) r=0;
    else{
        if(fault==2 && n>1536) n=512*(1+k%(n/512));
        r=pread(realFd[s],to,n,off);OK(r==(ssize_t)n);
        for(size_t b=off/512;b<(off+n+511)/512;b++) if(seen[s][b]<255) seen[s][b]++;
    }
    atomic_fetch_sub(&active,1);
    return r;
}
static int warm(size_t chunk){ return (chunk*2654435761u>>7)%100<resident; }
static unsigned chunkOf(const void *p,int *s){
    for(unsigned j=0;j<autoload.n;j++){
        const AutoloadChunk *c=autoload.chunks+j;
        const char *a=c->map+c->off/16384*16384;
        if((const char *)p>=a && (const char *)p<c->map+c->off+c->len){ *s=c->map==contents[1];return j; }
    }
    OK(!"probe outside the plan");return 0;
}
int test_mincore(const void *p,size_t n,char *v){
    atomic_fetch_add(&probes,1);
    OK(n==16384 && !((uintptr_t)p%16384));
    if(fault==5){errno=ENOMEM;return -1;}
    int s;unsigned c=chunkOf(p,&s);
    *v=(char)(warm(c)?0x7f:0x7e); // only bit 0 counts
    return 0;
}
static atomic_uint cachingAgain;
int test_fcntl(int fd,int cmd,...){
    va_list v;va_start(v,cmd);int value=va_arg(v,int);va_end(v);
    OK(shard(fd)>=0 && !active && cmd==F_NOCACHE && !value);
    atomic_fetch_add(&cachingAgain,1);return 0;
}
int test_close(int fd){ OK(shard(fd)>=0 && !active);atomic_fetch_add(&closes,1);return close(fd); }
static int refuse(void){ return 0; }
static gguf_tensor_t tensors[2][64];
static unsigned char want[2][256*2048]; // 0 none, 1 dense, 2 up, 3 down
static void model(unsigned seed){
    srandom(seed);
    for(int s=0;s<2;s++){
        gguf_file_t *g=s?&second:&file;
        memset(g,0,sizeof *g);memset(want[s],0,sizeof want[s]);
        g->data_offset=4096+512*(random()%8);g->tensors=tensors[s];g->n_tensors=20+random()%30;
        size_t at=0;
        for(unsigned k=0;k<g->n_tensors;k++){
            gguf_tensor_t *t=tensors[s]+k;memset(t,0,sizeof *t);
            static char name[2][64][48];
            int kind=random()%5<3?1:random()%2?2:3;
            snprintf(name[s][k],48,"blk.%u.%s.weight",k,kind==1?"attn_q":kind==2?"ffn_up_exps":"ffn_down_exps");
            *(const char **)&t->name=name[s][k];
            size_t units=(kind==3?40:1)+random()%(k%7==0?9000:300); // of 512 or 544 bytes
            size_t bytes;
            if(kind>1){ t->ggml_type=39;t->dims[0]=1024;t->dims[1]=units;bytes=units*544; }
            else if(random()%4==0){ t->ggml_type=0;t->dims[0]=128*units;bytes=units*512; }
            else{ t->ggml_type=30;t->dims[0]=256;t->dims[1]=units;bytes=units*512; }
            t->ndims=2;t->offset=at;
            for(size_t b=(g->data_offset+at)/512;b<(g->data_offset+at+bytes+511)/512;b++) if(want[s][b]<kind || want[s][b]==0) want[s][b]=kind;
            at+=(bytes+4095)/4096*4096;
            if(random()%6==0) at+=65536; // a gap is not read
        }
        size_t total=g->data_offset+at;OK(total<sizeof want[s]*512);
        fileBytes[s]=total;g->mmap_size=total;
        char path[]="/tmp/nano-autoload-XXXXXX";
        realFd[s]=mkstemp(path);OK(realFd[s]>=0 && !unlink(path) && !ftruncate(realFd[s],total));
        contents[s]=mmap(NULL,total,PROT_READ,MAP_PRIVATE,realFd[s],0);OK(contents[s]!=MAP_FAILED);
        *(void **)&g->mmap_base=contents[s];
        keep[s]=dup(realFd[s]);
        free((void *)seen[s]);seen[s]=calloc(total/512+2,1);
    }
    calls=closes=probes=cachingAgain=0;fault=slow=resident=0;
}
static void done(void){
    for(int s=0;s<2;s++){ munmap(contents[s],fileBytes[s]);close(realFd[s]); }
    dispatch_release(autoload.running);
}
static void start(void){
    setenv("NANO_AUTOLOAD","1",1);
    autoloadStart(keep);OK(autoload.fd==keep && autoload.n);
}
static void finish(void){
    autoloadPause();
    unsigned before=calls;usleep(300);OK(before==calls && !active); // nothing in flight
    nocacheReads=1;usleep(100);nocacheReads=0;
    OK(autoloadResume()==1);
    dispatch_group_wait(autoload.running,DISPATCH_TIME_FOREVER);
    OK(closes==2 && cachingAgain==2 && keep[0]==-1 && keep[1]==-1 && !autoload.fd && !autoload.buffer);
}
extern int laneGuard(void *);
__asm__(".text\n.p2align 2\n.globl _laneGuard\n_laneGuard:\n"
    "stp x29,x30,[sp,#-160]!\nstp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\nstp d8,d9,[sp,#96]\nmov x29,sp\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#0x5a00+\\r\n.endr\nfmov d8,x20\nmov x1,#3\nbl _nano_autoload_lane\nmov x9,sp\ncmp x9,x29\ncset w0,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x9,#0x5a00+\\r\ncmp x\\r,x9\ncinc w0,w0,ne\n.endr\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\nldp d8,d9,[sp,#96]\nldp x29,x30,[sp],#160\nret\n");
int main(void){
    unsigned stops=0,partial=0;
    for(unsigned c=0;c<240;c++){
        model(c+1);
        fault=c%8==1?1:c%8==2?2:c%8==3?3:c%8==4?4:c%8==5?5:0;faultAt=c%5;
        resident=c%8==6?100:c%8==7?50:0;slow=c%3==0?200:0;
        start();
        if(c%3==0) usleep(c%2?300:900);
        unsigned n=autoload.n,at;
        size_t total=0;for(unsigned j=0;j<n;j++) total+=autoload.chunks[j].len;
        for(unsigned j=0;j<n;j++){ AutoloadChunk k=autoload.chunks[j];int s=k.map==contents[1];OK(k.len<=4*MB && k.off+k.len<=fileBytes[s]); }
        autoloadPause();at=autoload.next;stops+=at && at<n;autoloadResume();
        dispatch_group_wait(autoload.running,DISPATCH_TIME_FOREVER);
        OK(closes==2 && cachingAgain==2 && keep[0]==-1 && keep[1]==-1 && !autoload.fd && !autoload.buffer);
        if(fault==3 || fault==4){
            OK(calls<=faultAt || autoload.failed==1);partial+=autoload.failed==1;
        }else{
            OK(!autoload.failed && autoload.next==n && autoload.read+autoload.warm==total);
            if(resident==100) OK(!calls && !autoload.read && probes==4*n);
            for(int s=0;s<2;s++) for(size_t b=0;b<fileBytes[s]/512;b++){
                int kind=want[s][b];
                if(kind==3) OK(!seen[s][b]);
                else if(kind && !resident) OK(seen[s][b]>=1 && seen[s][b]<=2+(fault==2)*3);
            }
        }
        done();
    }
    OK(stops && partial>20);
    // Off, or nothing kept: no call, no thread, descriptors stay the caller's.
    model(7);unsetenv("NANO_AUTOLOAD");memset(&autoload,0,sizeof autoload);autoloadStart(keep);autoloadPause();OK(!autoloadResume() && !calls && !closes);
    setenv("NANO_AUTOLOAD","1",1);int none[2]={-1,-1};autoloadStart(none);OK(!autoloadResume());
    // One lane by hand: saved registers, and memory pressure on chunk 0.
    for(int refused=0;refused<2;refused++){
        model(8+refused);memset(&autoload,0,sizeof autoload);start();autoloadPause();
        autoload.next=autoload.stop=autoload.failed=0;autoload.read=autoload.warm=0;calls=probes=0;
        if(refused) autoload.room=refuse;
        else{ autoload.stop=1;OK(laneGuard(&autoload)==0 && !autoload.next && !calls && !probes);autoload.stop=0; }
        OK(laneGuard(&autoload)==0);
        if(refused) OK(autoload.failed==2 && !autoload.read && !calls);
        else OK(!autoload.failed && autoload.next==autoload.n && autoload.read);
        finish();done();
    }
    SAY("autoload: 240 models exact, %u stopped midway and resumed, %u read errors, warm models read nothing",stops,partial);
    return 0;
}
