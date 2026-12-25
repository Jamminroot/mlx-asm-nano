// NANO_AUTOLOAD=1, on top of NANO_DIRECT_DOWN=1: bring the cache-cold dense
// and up-expert ranges of the two target shards into the page cache with
// parallel pread() before the GPU faults them in one page at a time.
// The descriptors are the ones nano_gguf_keep mapped the files from; nothing
// is opened by name. Reading starts before build(), stops while packSparse
// streams the down experts with F_NOCACHE, then goes on until done.
// Memory: AUTOLOAD_LANES buffers of 4 MiB; otherwise clean page cache only,
// and nothing more once the system reports memory pressure. Resident chunks
// cost four mincore() calls. Any error ends the reading: the mapping still
// serves every byte. Include before packSparse.
#include <sys/mman.h>
#include <sys/sysctl.h>
enum { AUTOLOAD_LANES=8, AUTOLOAD_CHUNK=4<<20 };
typedef struct { const char *map;size_t off,len;int fd;unsigned pad; } AutoloadChunk;
typedef struct {
    AutoloadChunk *chunks;
    unsigned n,next,stop,failed;    // failed: 1 read, 2 memory pressure
    size_t read,warm;
    char *buffer;
    int (*room)(void);
    dispatch_group_t running;
    int *fd;
    uint64_t start;
} Autoload;
_Static_assert(sizeof(AutoloadChunk)==32 && offsetof(AutoloadChunk,fd)==24 && offsetof(Autoload,next)==12 &&
               offsetof(Autoload,failed)==20 && offsetof(Autoload,read)==24 && offsetof(Autoload,buffer)==40 &&
               offsetof(Autoload,room)==48 && AUTOLOAD_CHUNK==1<<22,"autoload ABI");
extern void nano_autoload_lane(void *,size_t);
static Autoload autoload;
static int autoloadRoom(void){
    int level=0;size_t n=sizeof level;
    return !sysctlbyname("kern.memorystatus_vm_pressure_level",&level,&n,NULL,0) &&
           n==sizeof level && level==1;
}
// Tensors of one kind in file order; neighbours within a page are one range.
static unsigned autoloadPlan(AutoloadChunk *out,unsigned room,const gguf_file_t *const files[2],const int *fd){
    unsigned count=0;
    for(int up=0;up<2;up++) for(int i=0;i<2;i++){
        size_t begin=0,end=0;
        const gguf_file_t *g=files[i];
        for(size_t k=0;k<=g->n_tensors;k++){
            size_t off=0,len=0;
            if(k<g->n_tensors){
                const gguf_tensor_t *t=g->tensors+k;
                if(strstr(t->name,"ffn_down_exps") || !!strstr(t->name,"ffn_up_exps")!=up) continue;
                len=1;
                for(unsigned d=0;d<4;d++) len*=t->dims[d]?t->dims[d]:1;
                len=t->ggml_type==39?len/32*17:len*(t->ggml_type==0?4:2); // MXFP4, FP32, BF16
                off=g->data_offset+t->offset;
                if(off>g->mmap_size || len>g->mmap_size-off) continue;
                if(end && off>=end && off-end<16384){ end=off+len;continue; }
            }
            for(size_t at=begin;at<end;at+=AUTOLOAD_CHUNK){
                if(count==room) return 0;
                out[count++]=(AutoloadChunk){g->mmap_base,at,MIN(end-at,(size_t)AUTOLOAD_CHUNK),fd[i],0};
            }
            begin=off;end=off+len;
        }
    }
    return count;
}
static void autoloadFinish(void){
    Autoload *a=&autoload;
    if(!a->fd) return;
    fprintf(stderr,"autoload: %.2f GB read, %.2f GB resident, %u/%u chunks, %.0f ms%s\n",a->read/1e9,a->warm/1e9,
            MIN(a->next,a->n),a->n,(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-a->start)/1e6,
            a->failed==1?", read error":a->failed==2?", memory pressure":"");
    for(int i=0;i<2;i++){ close(a->fd[i]);a->fd[i]=-1; }
    munmap(a->buffer,(size_t)AUTOLOAD_LANES*AUTOLOAD_CHUNK);
    free(a->chunks);
    a->fd=NULL;a->chunks=NULL;a->buffer=NULL;
}
static void autoloadRun(void *last){
    dispatch_apply_f(AUTOLOAD_LANES,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&autoload,nano_autoload_lane);
    if(last) autoloadFinish(); // Nobody else needs the descriptors any more.
}
static void autoloadSubmit(int last){
    dispatch_group_async_f(autoload.running,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
                           last?&autoload:NULL,autoloadRun);
}
// fd: the two kept descriptors, still caching.
static void autoloadStart(int *fd){
    const char *on=getenv("NANO_AUTOLOAD");
    if(!on || !strcmp(on,"0")) return;
    require(!strcmp(on,"1"),"invalid NANO_AUTOLOAD (0..1)");
    if(fd[0]<0 || fd[1]<0){ fputs("autoload: needs NANO_DIRECT_DOWN on the native worker\n",stderr);return; }
    const gguf_file_t *files[]={&file,&second};
    unsigned room=(unsigned)((file.mmap_size+second.mmap_size)/AUTOLOAD_CHUNK+2*(file.n_tensors+second.n_tensors)+4);
    Autoload a={.chunks=malloc(room*sizeof(AutoloadChunk)),.room=autoloadRoom,.fd=fd,.start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)};
    void *p=mmap(NULL,(size_t)AUTOLOAD_LANES*AUTOLOAD_CHUNK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    a.running=dispatch_group_create();
    if(!a.chunks || p==MAP_FAILED || !a.running || !(a.n=autoloadPlan(a.chunks,room,files,fd))){
        free(a.chunks);if(p!=MAP_FAILED) munmap(p,(size_t)AUTOLOAD_LANES*AUTOLOAD_CHUNK);
        if(a.running) dispatch_release(a.running);
        fputs("autoload: unavailable, using the mapping\n",stderr);
        return;
    }
    a.buffer=p;
    autoload=a;
    autoloadSubmit(0);
}
// Returns with no read in flight. The caller may then change the descriptors.
static void autoloadPause(void){
    if(!autoload.fd) return;
    __atomic_store_n(&autoload.stop,1,__ATOMIC_RELEASE);
    dispatch_group_wait(autoload.running,DISPATCH_TIME_FOREVER);
}
// Takes over both descriptors and closes them; 0: they are the caller's.
static int autoloadResume(void){
    if(!autoload.fd) return 0;
    for(int i=0;i<2;i++) if(fcntl(autoload.fd[i],F_NOCACHE,0)) autoload.failed=1;
    __atomic_store_n(&autoload.stop,0,__ATOMIC_RELEASE);
    autoloadSubmit(1);
    return 1;
}
