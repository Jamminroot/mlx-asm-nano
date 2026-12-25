// nano_gguf_parse vs src/gguf.c, CPU only. See nano_gguf_asm.sh.
// strict() below decides independently which code each input must get. Whenever
// the parser accepts, src/gguf.c must accept too and produce the same contents.
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "nano_gguf_asm.h"
// src/gguf.c unchanged, but reading the current test input instead of a path.
static uint8_t *input;
static size_t inputSize;
static int fakeStat(int fd,struct stat *s){ (void)fd;memset(s,0,sizeof *s);s->st_size=(off_t)inputSize;return 0; }
#define open(p,...) ((void)(p),99)
#define close(fd) ((void)(fd))
#define fstat fakeStat
#define mmap(a,n,...) ((void)(n),(void *)input)
#define munmap(p,n) ((void)(p),(void)(n))
#define fprintf(...) ((void)0)
#include "../src/gguf.c"
#undef open
#undef close
#undef fstat
#undef mmap
#undef munmap
#undef fprintf

#define AT(T,f,n) _Static_assert(offsetof(T,f)==n,#f)
AT(gguf_file_t,mmap_size,8);AT(gguf_file_t,data_offset,16);AT(gguf_file_t,arch,24);AT(gguf_file_t,n_layers,56);
AT(gguf_file_t,n_embd,60);AT(gguf_file_t,n_ff,64);AT(gguf_file_t,n_heads,68);AT(gguf_file_t,n_kv_heads,72);
AT(gguf_file_t,head_dim,76);AT(gguf_file_t,context_len,80);AT(gguf_file_t,rope_theta,84);AT(gguf_file_t,rms_eps,88);
AT(gguf_file_t,vocab_size,92);AT(gguf_file_t,token_ptrs,96);AT(gguf_file_t,token_lens,104);AT(gguf_file_t,token_types,112);
AT(gguf_file_t,n_merges,120);AT(gguf_file_t,merge_ptrs,128);AT(gguf_file_t,merge_lens,136);AT(gguf_file_t,bos_id,144);
AT(gguf_file_t,eos_id,148);AT(gguf_file_t,tok_pre,152);AT(gguf_file_t,n_tensors,184);AT(gguf_file_t,tensors,192);
AT(gguf_tensor_t,ndims,8);AT(gguf_tensor_t,dims,16);AT(gguf_tensor_t,ggml_type,48);AT(gguf_tensor_t,offset,56);
_Static_assert(sizeof(gguf_file_t)==200 && sizeof(gguf_tensor_t)==64,"layout");

// The parser is assembled to call these. Allocation number failAt fails.
static unsigned allocations,failAt;
void *testMalloc(size_t n){ return ++allocations==failAt?NULL:malloc(n); }
void *testCalloc(size_t n,size_t size){ return ++allocations==failAt?NULL:calloc(n,size); }

static const char *what="";
static void require(int ok,const char *msg){
    if(!ok){fprintf(stderr,"nano_gguf_asm: %s: %s (%zu bytes)\n",what,msg,inputSize);abort();}
}
// Calls the parser with known callee-saved registers and counts changed ones.
int parseABI(gguf_file_t *g,const void *base,size_t size,uint64_t *changed);
__asm__(".text\n.p2align 2\n_parseABI:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x3,[sp,#160]\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "bl _nano_gguf_parse\nmov x1,#0\nmov x2,sp\ncmp x2,x29\ncinc x1,x1,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x1,x1,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x1,x1,ne\n.endr\n"
    "mov sp,x29\nldr x3,[sp,#160]\nstr x1,[x3]\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");

typedef struct { const uint8_t *p; size_t n; int err; } Cursor;
static uint64_t take(Cursor *c,unsigned size){
    uint64_t v=0;
    if(c->err) return 0;
    if(c->n<size){c->err=NANO_GGUF_SHORT;return 0;}
    memcpy(&v,c->p,size);c->p+=size;c->n-=size;
    return v;
}
static const char *text(Cursor *c,uint64_t *len){
    *len=take(c,8);
    if(!c->err && *len>c->n) c->err=NANO_GGUF_SHORT;
    if(!c->err && *len>UINT32_MAX) c->err=NANO_GGUF_COUNT;
    if(c->err) return NULL;
    const char *s=(const char *)c->p;
    c->p+=*len;c->n-=*len;
    return s;
}
static const unsigned sizes[]={1,1,2,2,4,4,4,1,8,12,8,8,8};
static void value(Cursor *c,uint32_t type,int depth){
    uint64_t n;
    if(c->err) return;
    if(type>12){c->err=NANO_GGUF_TYPE;return;}
    if(type==8){text(c,&n);return;}
    if(type!=9){take(c,sizes[type]);return;}
    if(depth>=8){c->err=NANO_GGUF_DEPTH;return;}
    type=(uint32_t)take(c,4);n=take(c,8);
    if(c->err) return;
    if(type>12){c->err=NANO_GGUF_TYPE;return;}
    if(n>c->n/sizes[type]){c->err=NANO_GGUF_COUNT;return;}
    while(n-- && !c->err) value(c,type,depth+1);
}
static int strict(const uint8_t *base,size_t size){
    Cursor c={base,size,0};
    if(size<24) return NANO_GGUF_SHORT;
    if(memcmp(base,"GGUF",4)) return NANO_GGUF_MAGIC;
    take(&c,4);
    uint32_t version=(uint32_t)take(&c,4);
    if(version!=2 && version!=3) return NANO_GGUF_VERSION;
    uint64_t tensors=take(&c,8),items=take(&c,8),align=32,vocab=0,types=0,len,far=0;
    unsigned seen=0;
    while(items-- && !c.err){
        const char *key=text(&c,&len);
        uint32_t type=(uint32_t)take(&c,4);
        if(c.err) break;
        #define IS(s) (len==sizeof s-1 && !memcmp(key,s,sizeof s-1))
        int table=type!=9?0:IS("tokenizer.ggml.tokens")?1:IS("tokenizer.ggml.merges")?2:IS("tokenizer.ggml.token_type")?4:0;
        if(table){
            uint32_t element=(uint32_t)take(&c,4);
            if(!c.err && element!=(table==4?5:8)) c.err=NANO_GGUF_TYPE;
            uint64_t n=take(&c,8);
            if(!c.err && (seen&table)) c.err=NANO_GGUF_REPEAT;
            if(!c.err && (n>c.n/sizes[element] || (table!=4 && n>UINT32_MAX))) c.err=NANO_GGUF_COUNT;
            if(c.err) break;
            seen|=table;
            if(table==1) vocab=n;
            if(table==4) types=n;
            while(n-- && !c.err) value(&c,element,1);
        }else if(type==4 && IS("general.alignment")){
            align=take(&c,4);
            if(!c.err && (!align || (align&(align-1)))) c.err=NANO_GGUF_ALIGN;
        }else value(&c,type,0);
    }
    if(!c.err && (seen&4) && types!=vocab) c.err=NANO_GGUF_TOKENS;
    if(!c.err && tensors>c.n/24) c.err=NANO_GGUF_COUNT;
    for(uint64_t i=0;i<tensors && !c.err;i++){
        text(&c,&len);
        uint32_t nd=(uint32_t)take(&c,4);
        if(!c.err && nd>4) c.err=NANO_GGUF_NDIMS;
        while(nd-- && !c.err) take(&c,8);
        take(&c,4);
        uint64_t offset=take(&c,8);
        if(offset>far) far=offset;
    }
    if(c.err) return c.err;
    uint64_t data=((size_t)(c.p-base)+align-1)/align*align;
    return tensors && (data>size || far>size-data)?NANO_GGUF_RANGE:0;
}

static void same(const gguf_file_t *a,const gguf_file_t *b){
    gguf_file_t x=*a,y=*b;
    x.token_ptrs=y.token_ptrs=x.merge_ptrs=y.merge_ptrs=NULL;x.token_lens=y.token_lens=x.merge_lens=y.merge_lens=NULL;
    x.token_types=y.token_types=NULL;x.tensors=y.tensors=NULL;
    require(!memcmp(&x,&y,sizeof x),"scalar fields differ");
    #define TABLE(p,n) require(!a->p==!b->p && (!a->p || !memcmp(a->p,b->p,(size_t)(n)*sizeof *a->p)),#p " differs")
    TABLE(token_ptrs,a->vocab_size);TABLE(token_lens,a->vocab_size);TABLE(token_types,a->vocab_size);
    TABLE(merge_ptrs,a->n_merges);TABLE(merge_lens,a->n_merges);
    for(uint64_t i=0;i<a->n_tensors;i++){
        gguf_tensor_t s=a->tensors[i],t=b->tensors[i];
        require(!strcmp(s.name,t.name),"tensor name differs");
        s.name=t.name=NULL;
        require(!memcmp(&s,&t,sizeof s),"tensor differs");
    }
}
static unsigned long cases,accepted,codes[16];
static int check(uint8_t *base,size_t size){
    gguf_file_t g,ref;
    uint64_t changed;
    input=base;inputSize=size;
    memset(&g,0xa5,sizeof g); // stale contents must not matter
    int expected=strict(base,size),got=parseABI(&g,base,size,&changed);
    if(got!=expected) fprintf(stderr,"code %d, expected %d\n",got,expected);
    require(got==expected,"wrong result code");
    require(!changed,"callee-saved register changed");
    cases++;codes[-got]++;
    if(!got){
        accepted++;
        require(!gguf_open(&ref,"input"),"accepted, but src/gguf.c rejects");
        same(&g,&ref);
        gguf_close(&ref);
    }
    gguf_close(&g);
    return got;
}
// Input copies end at an unreadable page and start right after another one.
static uint8_t *arena;
static size_t arenaSize;
static uint8_t *guarded(const void *data,size_t size){
    size_t page=(size_t)getpagesize(),need=(size+page-1)/page*page;
    if(need>arenaSize){
        if(arena) munmap(arena-page,arenaSize+2*page);
        arenaSize=need;
        arena=mmap(NULL,need+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0);
        require(arena!=MAP_FAILED,"mmap");
        arena+=page;
        require(!mprotect(arena,need,PROT_READ|PROT_WRITE),"mprotect");
    }
    uint8_t *p=arena+arenaSize-size;
    memmove(p,data,size);
    return p;
}

static uint64_t rng=0x9e3779b97f4a7c15ULL;
static uint32_t rnd(uint32_t n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (uint32_t)(rng>>32)%n; }
static uint8_t out[1<<16];
static size_t len;
static size_t fields[4096]; // offsets of lengths, counts and types, for mutation
static unsigned nfields;
static void put(const void *p,size_t n){ require(len+n<=sizeof out,"generator");memcpy(out+len,p,n);len+=n; }
static void word(uint64_t v,unsigned size){ if(nfields<4096) fields[nfields++]=len;put(&v,size); }
static void str(const char *s){ word(strlen(s),8);put(s,strlen(s)); }
static void noise(unsigned max){
    char s[80];unsigned n=rnd(max);
    for(unsigned i=0;i<n;i++) s[i]=(char)(33+rnd(90));
    s[n]=0;str(s);
}
static void payload(unsigned type,int depth){
    if(type==8) noise(40);
    else if(type!=9){uint64_t v=rng;put(&v,sizes[type]);}
    else{
        unsigned e=rnd(depth<3?13:8),n=rnd(5);
        word(e,4);word(n,8);
        while(n--) payload(e,depth+1);
    }
}
static void generate(void){
    static const char *words[]={"x.block_count","x.embedding_length","x.feed_forward_length","x.attention.head_count",
        "x.attention.head_count_kv","x.attention.key_length","x.context_length","tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.bos_token_id",".block_count","block_count","tokenizer.ggml.bos_token_idx","x.tokenizer.ggml.eos_token_id"};
    len=0;nfields=0;
    unsigned items=rnd(28),tensors=rnd(7),tables=0,vocab=rnd(12);
    put("GGUF",4);word(2+rnd(2),4);word(tensors,8);word(0,8);
    unsigned count=0;
    for(unsigned i=0;i<items;i++){
        unsigned k=rnd(12);
        if(k<4){str(words[rnd(13)]);unsigned t=rnd(5)?4:rnd(13);word(t,4);if(t==4)word(rnd(3)?rnd(5000):0,4);else payload(t,0);}
        else if(k==4){str(rnd(2)?"x.rope.freq_base":"x.attention.layer_norm_rms_epsilon");unsigned t=rnd(5)?6:rnd(13);word(t,4);payload(t,0);}
        else if(k==5){str(rnd(2)?"general.architecture":"tokenizer.ggml.pre");word(8,4);noise(60);}
        else if(k==6){str("general.alignment");word(4,4);word(1u<<rnd(8),4);}
        else if(k<9){
            unsigned t=1u<<rnd(3);
            if(tables&t) continue;
            tables|=t;
            str(t==1?"tokenizer.ggml.tokens":t==2?"tokenizer.ggml.merges":"tokenizer.ggml.token_type");
            word(9,4);word(t==4?5:8,4);
            unsigned n=t==2?rnd(12):vocab;
            word(n,8);
            while(n--) payload(t==4?5:8,1);
        }else{noise(30);unsigned t=rnd(13);word(t,4);payload(t,0);}
        count++;
    }
    if((tables&5)==4){ // token types need tokens
        str("tokenizer.ggml.tokens");word(9,4);word(8,4);word(vocab,8);
        for(unsigned i=0;i<vocab;i++) noise(20);
        count++;
    }
    memcpy(out+16,&count,4);
    for(unsigned i=0;i<tensors;i++){
        noise(50);unsigned nd=rnd(5);word(nd,4);
        while(nd--) word(rnd(4096),8);
        word(rnd(40),4);word(rnd(256),8);
    }
    size_t tail=512+rnd(64);
    require(len+tail<=sizeof out,"generator");
    memset(out+len,0xee,tail);len+=tail;
}
static double now(void){ return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6; }
static int order(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }

static void shard(const char *path,unsigned cuts){
    what=path;
    int fd=open(path,O_RDONLY);
    struct stat st;
    require(fd>=0 && !fstat(fd,&st),"cannot open");
    size_t size=(size_t)st.st_size;
    uint8_t *map=mmap(NULL,size,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,0);
    close(fd);
    require(map!=MAP_FAILED,"mmap");
    require(!check(map,size),"real file rejected");
    gguf_file_t g;
    require(!nano_gguf_parse(&g,map,size),"parse");
    printf("%s\n  identical: %llu tensors, %u tokens, %u merges, data at %zu\n",strrchr(path,'/')?strrchr(path,'/')+1:path,
           (unsigned long long)g.n_tensors,g.vocab_size,g.n_merges,g.data_offset);
    size_t head=g.data_offset;
    gguf_close(&g);
    double t[2][21];
    input=map;inputSize=size;
    for(int r=0;r<21;r++) for(int k=0;k<2;k++){
        int c=(r^k)&1;
        double s=now();
        int bad=c?gguf_open(&g,"input"):nano_gguf_parse(&g,map,size);
        t[c][r]=now()-s;
        require(!bad,"timing");
        gguf_close(&g);
    }
    for(int c=0;c<2;c++) qsort(t[c],21,sizeof(double),order);
    printf("  warm median of 21: asm %.3f ms, C %.3f ms\n",t[0][10],t[1][10]);
    // Header cut short. All positions if there are at most cuts of them.
    unsigned long start=cases,loose=0,tried=0;
    int all=head<=cuts;
    size_t n=all?head:cuts;
    for(size_t i=0;i<n;i++){
        size_t at=all?i:i<cuts/2?head-1-i*7:((size_t)rnd(UINT32_MAX)<<16|rnd(65536))%head;
        uint8_t *p=guarded(map,at);
        require(check(p,at)!=0,"cut header accepted");
        tried++;
        loose+=!gguf_open(&g,"input");
        gguf_close(&g);
    }
    if(tried) printf("  %lu cut headers: all rejected; src/gguf.c accepts %lu\n",cases-start,loose);
    munmap(map,size);
}
int main(int argc,char **argv){
    unsigned files=argc>1?(unsigned)atoi(argv[1]):2000,cuts=argc>2?(unsigned)atoi(argv[2]):60000;
    static uint8_t save[sizeof out];
    static const uint64_t odd[]={0,1,2,3,4,5,7,8,9,12,13,31,33,0x7fffffff,0x80000000,0xffffffff,0x100000000,
        0x1fffffffffffffff,0x2000000000000000,0x7fffffffffffffff,0x8000000000000000,0xfffffffffffffff0,0xffffffffffffffff};
    for(unsigned f=0;f<files;f++){
        what="generated";
        generate();
        require(!check(guarded(out,len),len),"valid file rejected");
        what="cut";
        if(f%10==0) for(size_t n=0;n<len;n++) check(guarded(out,n),n);
        what="damaged";
        memcpy(save,out,len);
        for(unsigned i=0;i<200;i++){
            for(unsigned k=1+rnd(2);k--;){
                if(rnd(3)){
                    uint64_t v=odd[rnd(sizeof odd/sizeof *odd)];
                    memcpy(out+fields[rnd(nfields)],&v,rnd(2)?4:8);
                }else out[rnd((uint32_t)len)]^=(uint8_t)(1u<<rnd(8));
            }
            check(guarded(out,len),len);
            memcpy(out,save,len);
        }
    }
    what="nesting";
    for(unsigned depth=1;depth<12;depth++) for(unsigned t=0;t<14;t++){
        len=0;nfields=0;put("GGUF",4);word(3,4);word(0,8);word(1,8);str("a");word(9,4);
        for(unsigned i=1;i<depth;i++){word(9,4);word(1,8);}
        word(t,4);word(0,8);
        int got=check(guarded(out,len),len);
        require(got==(depth>8?NANO_GGUF_DEPTH:t>12?NANO_GGUF_TYPE:0),"nesting limit");
    }
    what="repeat";
    for(unsigned k=0;k<3;k++){
        len=0;nfields=0;put("GGUF",4);word(3,4);word(0,8);word(2,8);
        for(unsigned i=0;i<2;i++){
            str(k==0?"tokenizer.ggml.tokens":k==1?"tokenizer.ggml.merges":"tokenizer.ggml.token_type");
            word(9,4);word(k==2?5:8,4);word(0,8);
        }
        require(check(guarded(out,len),len)==NANO_GGUF_REPEAT,"repeated table");
    }
    what="allocation";
    unsigned refused=0;
    for(unsigned f=0;f<200;f++){
        generate();
        uint8_t *p=guarded(out,len);
        gguf_file_t g;
        for(unsigned i=1,total=1;i<=total;i++){
            uint64_t changed;
            allocations=0;failAt=0;input=p;inputSize=len;
            require(!parseABI(&g,p,len,&changed),"valid file");
            total=allocations;gguf_close(&g);
            if(!total) break;
            allocations=0;failAt=i;
            require(parseABI(&g,p,len,&changed)==NANO_GGUF_MEMORY && !changed && allocations==i,"failed allocation");
            gguf_close(&g);refused++;
        }
    }
    failAt=0;
    printf("failed allocations: %u reported and released\n",refused);
    printf("generated, cut and damaged: %lu cases, %lu accepted and equal to src/gguf.c\n  codes:",cases,accepted);
    for(unsigned i=1;i<=12;i++) printf(" %d:%lu",-(int)i,codes[i]);
    puts("");
    for(int i=3;i<argc;i++) shard(argv[i],cuts);
    return 0;
}
