// tek_init vs tekInit() from src/metal/nano_tekken.inc, unchanged, on a real
// GGUF vocabulary and damaged copies of it. CPU only. See nano_tekinit.sh.
#include <fcntl.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "../src/gguf.h"
static jmp_buf jump;
static const char *failure;
#define require(ok,msg) do{ if(!(ok)){failure=msg;longjmp(jump,1);} }while(0)
#define TEK_INIT_REFERENCE
#include "../src/metal/nano_tekken.inc"
#undef require
typedef struct { unsigned lo,hi,kind; } TekRange;
static const TekRange ranges[]={
#include "../src/metal/tekken_classes.inc"
};
#define RANGES (unsigned)(sizeof ranges/sizeof *ranges)
_Static_assert(offsetof(TekTable,offset)==8 && offsetof(TekTable,slots)==16 && offsetof(TekTable,first)==24 &&
    offsetof(TekTable,split)==32 && sizeof(TekTable)==40,"TekTable");
_Static_assert(offsetof(gguf_file_t,vocab_size)==92 && offsetof(gguf_file_t,token_ptrs)==96 &&
    offsetof(gguf_file_t,token_lens)==104 && offsetof(gguf_file_t,token_types)==112 && offsetof(gguf_file_t,n_merges)==120 &&
    offsetof(gguf_file_t,merge_ptrs)==128 && offsetof(gguf_file_t,merge_lens)==136 && offsetof(gguf_file_t,bos_id)==144,"gguf_file_t");
static const char *messages[]={"","unexpected Tekken vocabulary","empty Tekken byte","invalid Tekken byte alphabet",
    "invalid Tekken byte map","Tekken allocation","Tekken token type","Tekken control size","Tekken token encoding",
    "Tekken token size","Tekken merge separator","Tekken merge order","Tekken table length"};
extern int tek_init(TekTable *,uint8_t *,const gguf_file_t *,const TekRange *,unsigned);

static const char *what="";
static void check(int ok,const char *msg){ if(!ok){fprintf(stderr,"nano_tekinit: %s: %s\n",what,msg);exit(1);} }
// The routine is assembled to call these.
static unsigned allocations,failAt;
static int live;
void *testMalloc(size_t n){ if(++allocations==failAt) return NULL;live++;return malloc(n); }
void *testCalloc(size_t n,size_t size){ if(++allocations==failAt) return NULL;live++;return calloc(n,size); }
void testFree(void *p){ live-=p!=NULL;free(p); }

// tek_init with known callee-saved registers; *changed counts altered ones.
int initABI(TekTable *,uint8_t *,const gguf_file_t *,const TekRange *,unsigned,uint64_t *changed);
__asm__(".text\n.p2align 2\n_initABI:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x5,[sp,#160]\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "bl _tek_init\nmov x1,#0\nmov x2,sp\ncmp x2,x29\ncinc x1,x1,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x1,x1,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x1,x1,ne\n.endr\n"
    "mov sp,x29\nldr x3,[sp,#160]\nstr x1,[x3]\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");

static void release(TekTable *t){ free(t->raw);free(t->offset);free(t->slots);free(t->first);free(t->split);memset(t,0,sizeof *t); }
static int reference(const gguf_file_t *g){ // 0, or minus the index of the failed check
    memset(&tek,0,sizeof tek);
    if(!setjmp(jump)){tekInit(g);return 0;}
    for(int i=1;i<13;i++) if(!strcmp(failure,messages[i])) return -i;
    check(0,failure);
    return 0;
}
static uint8_t classes[0x110000+64];
static unsigned codes[13];
static int compare(const gguf_file_t *g){
    TekTable t;
    uint64_t changed;
    memset(&t,0xa5,sizeof t);memset(classes,0xa5,sizeof classes);
    int before=live,got=initABI(&t,classes,g,ranges,RANGES,&changed),want=reference(g);
    if(got!=want) fprintf(stderr,"code %d, C gives %d (%s)\n",got,want,want?failure:"accepted");
    check(got==want,"wrong result");
    check(!changed,"callee-saved register changed");
    check(!memcmp(classes,tekClass,sizeof tekClass),"classes differ");
    for(unsigned i=0;i<64;i++) check(classes[0x110000+i]==0xa5,"write past classes");
    if(got){
        check(live==before,"tables leaked");
        check(!t.raw && !t.offset && !t.slots && !t.first && !t.split,"table not cleared");
    }else{
        check(!memcmp(t.raw,tek.raw,2140770),"raw differs");
        check(!memcmp(t.offset,tek.offset,262145*4),"offset differs");
        check(!memcmp(t.slots,tek.slots,(1<<19)*4),"slots differ");
        check(!memcmp(t.first,tek.first,262145*4),"first differs");
        check(!memcmp(t.split,tek.split,532391*2),"split differs");
        live-=5;
    }
    release(&t);release(&tek);
    codes[-got]++;
    return got;
}
static uint64_t rng=88172645463325252ULL;
static uint32_t rnd(uint32_t n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (uint32_t)(rng>>32)%n; }
// Changed strings end at an unreadable page.
static char *edge(const char *s,unsigned n){
    static char *page[4];
    static unsigned next;
    size_t size=(size_t)getpagesize();
    char **p=&page[next++%4];
    if(!*p){
        *p=mmap(NULL,3*size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        check(*p!=MAP_FAILED && !mprotect(*p+2*size,size,PROT_NONE),"mmap");
    }
    char *dst=*p+2*size-n;
    memcpy(dst,s,n);
    return dst;
}
static double now(void){ return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6; }
static int order(const void *a,const void *b){ double x=*(const double *)a,y=*(const double *)b;return (x>y)-(x<y); }

#define SWAP(a,b) do{ __typeof__(a) t_=(a);(a)=(b);(b)=t_; }while(0)
#define EXPECT(code,change,undo) do{ what=#change;change;check(compare(g)==(code),"unexpected code");undo; }while(0)
static void directed(gguf_file_t *g){
    char text[2100];
    memset(text,'a',sizeof text);
    #define TOKEN(code,id,s,n) do{ const char *p_=g->token_ptrs[id];unsigned l_=g->token_lens[id]; \
        what="token " #id " = " #s;g->token_ptrs[id]=edge(s,n);g->token_lens[id]=n; \
        check(compare(g)==(code),"unexpected code");g->token_ptrs[id]=p_;g->token_lens[id]=l_; }while(0)
    EXPECT(-1,g->vocab_size--,g->vocab_size++);
    EXPECT(-1,g->n_merges++,g->n_merges--);
    EXPECT(-1,g->bos_id=2,g->bos_id=1);
    int32_t *types=g->token_types;
    EXPECT(-1,g->token_types=NULL,g->token_types=types);
    TOKEN(-2,1000,"",0);TOKEN(-2,1255,"",0);
    TOKEN(-3,1000,"\xc4",1);TOKEN(-3,1005,"\xe2\x82\xac",3);TOKEN(-3,1005,"\xc4\x41",2);TOKEN(-3,1005,"\x80\x80",2);
    TOKEN(-4,1010,"ab",2);TOKEN(-4,1010,"\xdf\xbf",2);TOKEN(-4,1010,"a",1);
    EXPECT(-6,g->token_types[0]=1,g->token_types[0]=3);
    EXPECT(-6,g->token_types[999]=1,g->token_types[999]=3);
    EXPECT(-6,g->token_types[1000]=3,g->token_types[1000]=1);
    EXPECT(-6,g->token_types[262143]=4,g->token_types[262143]=1);
    TOKEN(-7,999,text,1025);TOKEN(-8,999,text,1024);TOKEN(-12,999,"",0);
    TOKEN(-3,5000,"a\xc4",2);TOKEN(-8,5000,"a b",3);TOKEN(-8,5000,"\xdf\xbf",2);
    TOKEN(-9,5000,"",0);TOKEN(-9,5000,text,1025);TOKEN(-11,5000,text,1024);
    TOKEN(-8,262143,text,2000); // the table is full before the length check
    // Merges: no space, space at either end, wrong side, group order.
    #define MERGE(code,rank,s) do{ const char *p_=g->merge_ptrs[rank];unsigned l_=g->merge_lens[rank],n_=sizeof s-1; \
        what="merge " #rank " = " #s;g->merge_ptrs[rank]=edge(s,n_);g->merge_lens[rank]=n_; \
        check(compare(g)==(code),"unexpected code");g->merge_ptrs[rank]=p_;g->merge_lens[rank]=l_; }while(0)
    unsigned n=g->token_lens[1256];
    check(n==4 && g->merge_lens[0]==5,"first merged token"); // two spelled spaces
    MERGE(-10,0,"abcde");MERGE(-10,0," abcd");MERGE(-10,0,"abcd ");MERGE(-11,0,"a bcd");MERGE(-11,0,"a b");
    MERGE(-11,532390,"a b");
    // A space in the byte alphabet: the first space must still separate.
    TOKEN(-8,1032," ",1);
}
// Respell two tokens, with their merges, so that both hash to the last slot:
// the second must continue at slot 0.
static void wrapped(gguf_file_t *g){
    static char text[2][64],merges[2][64][65];
    struct { const char **p,*old; } undo[130];
    unsigned found=0,undos=0,rank=g->n_merges;
    what="hash wrap";
    for(unsigned id=g->vocab_size;id-->1256 && found<2;){
        unsigned len=g->token_lens[id],first=rank,plain=len>=6 && len<64;
        const char *s=g->token_ptrs[id];
        for(unsigned i=0;i<len;i++) plain&=s[i]>32 && s[i]<127;
        while(first && g->merge_lens[first-1]==len+1){ // this token's merges
            const char *m=g->merge_ptrs[first-1],*sep=memchr(m,' ',len+1);
            size_t left=(size_t)(sep-m);
            if(memcmp(m,s,left) || memcmp(sep+1,s+left,len-left)) break;
            first--;
        }
        if(plain && rank-first<=64){
            char *x=text[found];
            memcpy(x,s,len);
            unsigned k=0;
            do for(unsigned i=0,v=k;i<6;i++,v/=26) x[i]=(char)('a'+v%26);
            while(tek_lookup(NULL,(uint8_t *)x,len,0)!=0x7ffff && ++k<308915776);
            check(k<308915776,"no string found");
            undo[undos].p=&g->token_ptrs[id];undo[undos++].old=s;g->token_ptrs[id]=x;
            for(unsigned j=first;j<rank;j++){
                char *m=merges[found][j-first];
                size_t left=(size_t)((const char *)memchr(g->merge_ptrs[j],' ',len+1)-g->merge_ptrs[j]);
                memcpy(m,x,left);m[left]=' ';memcpy(m+left+1,x+left,len-left);
                undo[undos].p=&g->merge_ptrs[j];undo[undos++].old=g->merge_ptrs[j];g->merge_ptrs[j]=m;
            }
            found++;
        }
        rank=first;
    }
    check(found==2 && !compare(g),"rejected");
    while(undos--) *undo[undos].p=undo[undos].old;
}
static void damaged(gguf_file_t *g,unsigned count,uint64_t seed){
    rng^=seed*0x9e3779b97f4a7c15ULL;
    for(unsigned f=0;f<count;f++){
        unsigned kind=rnd(8),id=rnd(3)?1000+rnd(261144):rnd(1300),other=1000+rnd(261144),rank=rnd(532391),n;
        char s[1200];
        switch(kind){
        case 0: case 1: // one changed byte in a token or merge
        case 2: case 3:{
            int merge=kind&1;
            const char **p=merge?&g->merge_ptrs[rank]:&g->token_ptrs[id];
            uint32_t *l=merge?&g->merge_lens[rank]:&g->token_lens[id];
            const char *old=*p;unsigned len=*l;
            n=len;memcpy(s,old,n);
            if(kind<2) s[rnd(n)]=(char)(rnd(3)?33+rnd(94):rnd(256));
            else if(rnd(2)) s[n++]=(char)(33+rnd(94));
            else n--;
            what=merge?"damaged merge":"damaged token";
            *p=edge(s,n);*l=n;compare(g);*p=old;*l=len;
            break;}
        case 4: // neighbours: often the same token's splits, still valid
            if(rank==532390) rank--;
            what="swapped merges";
            SWAP(g->merge_ptrs[rank],g->merge_ptrs[rank+1]);SWAP(g->merge_lens[rank],g->merge_lens[rank+1]);
            compare(g);
            SWAP(g->merge_ptrs[rank],g->merge_ptrs[rank+1]);SWAP(g->merge_lens[rank],g->merge_lens[rank+1]);
            break;
        case 5:
            what="swapped tokens";
            SWAP(g->token_ptrs[id],g->token_ptrs[other]);SWAP(g->token_lens[id],g->token_lens[other]);
            compare(g);
            SWAP(g->token_ptrs[id],g->token_ptrs[other]);SWAP(g->token_lens[id],g->token_lens[other]);
            break;
        case 6:{
            unsigned a=1000+rnd(256),b=1000+rnd(256); // another valid byte map
            what="swapped bytes";
            SWAP(g->token_ptrs[a],g->token_ptrs[b]);SWAP(g->token_lens[a],g->token_lens[b]);
            compare(g);
            SWAP(g->token_ptrs[a],g->token_ptrs[b]);SWAP(g->token_lens[a],g->token_lens[b]);
            break;}
        default:{
            unsigned a=rnd(1000),b=rnd(1000);
            what="swapped control tokens";
            SWAP(g->token_ptrs[a],g->token_ptrs[b]);SWAP(g->token_lens[a],g->token_lens[b]);
            compare(g);
            SWAP(g->token_ptrs[a],g->token_ptrs[b]);SWAP(g->token_lens[a],g->token_lens[b]);
        }}
    }
}
int main(int argc,char **argv){
    check(argc==5,"usage: test gguf basic|random count seed");
    gguf_file_t g;
    what=argv[1];
    check(!gguf_open(&g,argv[1]),"cannot read");
    check(!compare(&g),"vocabulary rejected");
    if(!strcmp(argv[2],"basic")){
        printf("%s: all tables identical\n",strrchr(argv[1],'/')?strrchr(argv[1],'/')+1:argv[1]);
        directed(&g);
        wrapped(&g);
        what="allocation";
        for(unsigned i=1;i<=5;i++){
            TekTable t;uint64_t changed;
            int before=live;
            allocations=0;failAt=i;
            check(initABI(&t,classes,&g,ranges,RANGES,&changed)==-5 && !changed && live==before && !t.raw && !t.split,"failed allocation");
        }
        failAt=0;
        puts("directed errors, hash wrap and 5 failed allocations: ok");
        double ms[2][31];
        for(int r=0;r<31;r++) for(int k=0;k<2;k++){
            int c=(r^k)&1;
            TekTable t;
            double s=now();
            if(c) tekInit(&g);
            else check(!tek_init(&t,classes,&g,ranges,RANGES),"timing");
            ms[c][r]=now()-s;
            release(c?&tek:&t);
        }
        for(int c=0;c<2;c++) qsort(ms[c],31,sizeof(double),order);
        printf("median of 31: asm %.2f ms, C %.2f ms\n",ms[0][15],ms[1][15]);
    }else damaged(&g,(unsigned)atoi(argv[3]),(uint64_t)atoi(argv[4]));
    printf("%s seed %s codes",argv[2],argv[4]);
    for(int i=0;i<13;i++) printf(" %d:%u",-i,codes[i]);
    puts("");
    gguf_close(&g);
    return 0;
}
