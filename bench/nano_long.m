// tek_long (ARM64) against the C tekLong and the shared tokenizer, with every
// buffer between inaccessible pages. Reads GGUF metadata only.
// clang -O3 -Wall -Wextra -framework Foundation bench/nano_long.m \
//     src/tokenizer.c src/aarch64/nano_{gguf,gguf_parse,tekken,long,tekinit,memory}.S -o /tmp/nano-long
// /tmp/nano-long FIRST_SHARD.gguf CODE.txt RUSSIAN.txt
#import <Foundation/Foundation.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <math.h>
#include <unistd.h>
#include "../src/gguf.h"
#include "../src/tokenizer.h"
static void require(int ok,const char *msg){ if(!ok){ fprintf(stderr,"FAIL %s\n",msg);exit(1); } }
#define TEK_LONG_REFERENCE
#include "../src/metal/nano_tekken.inc"
extern unsigned tek_long(const TekTable *,const uint8_t *,unsigned,int32_t *,unsigned,TekNode *,uint64_t *);
enum { MAX=65536 };
static gguf_file_t g;
static ai_tokenizer_t ref;
typedef struct { uint8_t *base;size_t room; } Region;
static Region region(size_t n){
    size_t page=getpagesize(),room=(n+page-1)/page*page;
    uint8_t *p=mmap(NULL,room+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANON,-1,0);
    require(p!=MAP_FAILED && !mprotect(p+page,room,PROT_READ|PROT_WRITE),"guarded mapping");
    return (Region){p+page,room};
}
// Flush with the page after (end=1) or before the buffer (end=0).
static void *place(Region r,size_t n,int end){
    require(n<=r.room,"region size");
    return end?r.base+r.room-n:r.base;
}
static Region text,nodes,heap,ids;
static int32_t want[MAX],other[MAX];
static unsigned runs;
static unsigned check(const uint8_t *s,unsigned n){
    unsigned k=tekLong(s,n,want,MAX);
    unsigned r=(unsigned)ai_tokenizer_encode_chunk(&ref,(const char *)s,n,other,MAX);
    require(k && k==r && !memcmp(want,other,4*k),"C reference");
    for(int end=0;end<2;end++){
        uint8_t *in=place(text,n,end);
        TekNode *a=place(nodes,n*sizeof(TekNode),end);
        uint64_t *h=place(heap,n*24ul,end);
        memmove(in,s,n);
        const unsigned caps[]={k,k+1,k-1,k/2,0};
        for(unsigned c=0;c<(k<4096?5:3);c++){
            // Scratch starts with garbage; the output has room for cap only.
            memset(a,0xa5,n*sizeof(TekNode));memset(h,0x5a,n*24ul);
            int32_t *out=place(ids,caps[c]*4ul,end);
            unsigned got=tek_long(&tek,in,n,out,caps[c],a,h);
            if(got!=(caps[c]>=k?k:0) || (got && memcmp(out,want,4*k))){
                fprintf(stderr,"FAIL n %u cap %u expected %u got %u\n",n,caps[c],k,got);exit(1);
            }
            runs++;
        }
    }
    return k;
}
static double now(void){ return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }
static unsigned scratchLong(const uint8_t *s,unsigned n,int32_t *out,unsigned cap){
    TekNode *a=malloc(sizeof(*a)*n);
    uint64_t *h=malloc(sizeof(*h)*3*n);
    require(a && h,"allocation");
    unsigned k=tek_long(&tek,s,n,out,cap,a,h);
    free(a);free(h);
    return k;
}
// Same allocation on both sides. Alternate the order, report medians.
static int ascending(const void *a,const void *b){
    double x=*(double *)a,y=*(double *)b;return (x>y)-(x<y);
}
static void timing(const char *name,const uint8_t *s,const unsigned *len,unsigned count){
    double t[2][21];
    unsigned bytes=0,made=0;
    for(unsigned j=0;j<count;j++) bytes+=len[j];
    unsigned reps=1+200000/bytes;
    for(unsigned i=0;i<21;i++) for(unsigned o=0;o<2;o++){
        unsigned side=(i+o)&1;
        double start=now();
        for(unsigned r=0;r<reps;r++){
            const uint8_t *p=s;made=0;
            for(unsigned j=0;j<count;p+=len[j++])
                made+=side?scratchLong(p,len[j],want,MAX):tekLong(p,len[j],want,MAX);
        }
        t[side][i]=(now()-start)/reps;
    }
    for(unsigned j=0;j<2;j++) qsort(t[j],21,sizeof(double),ascending);
    printf("%-34s %6u x %6u B %6u IDs  C %8.1f  ASM %8.1f us  x%.2f\n",name,count,bytes/count,made,
           t[0][10],t[1][10],t[0][10]/t[1][10]);
}
static void slices(const char *name,const uint8_t *s,unsigned n,unsigned size){
    static unsigned len[MAX];
    unsigned count=MIN(n/size,64u);
    if(!count) return;
    for(unsigned j=0;j<count;j++) len[j]=size;
    timing(name,s,len,count);
}
// Spans that really reach the heap path: over 32 bytes, not a single token.
static void spans(const char *name,const uint8_t *s,unsigned n){
    unsigned *off=malloc(4*(n+1ul)),*ends=malloc(4*(n+1ul)),*len=malloc(4*(n+1ul));
    uint8_t *cls=malloc(n+1ul),*pack=malloc(n);
    require(off && ends && len && cls && pack,"allocation");
    tek_classes(s,n,tekClass,cls,off);
    unsigned total=tek_split(cls,ends),count=0,used=0;
    for(unsigned j=0,start=0;j<total;j++){
        unsigned end=off[ends[j]],m=end-start;
        if(m>32 && !tek_lookup(&tek,s+start,m,0)){
            check(s+start,m);
            memcpy(pack+used,s+start,m);used+=m;len[count++]=m;
        }
        start=end;
    }
    printf("%s: %u bytes, %u spans, %u (%u bytes) take the heap path\n",name,n,total,count,used);
    if(count) timing("  those spans",pack,len,count);
    // The complete encoder over the same text puts these times in proportion.
    int32_t *out=malloc(4*(n+1ul));
    require(out!=NULL,"allocation");
    double best=1e30;
    unsigned k=0;
    for(unsigned i=0;i<9;i++){ double t=now();k=tekEncode(s,n,out,n+1);best=fmin(best,now()-t); }
    printf("  whole text with tekEncode: %u IDs, %.0f us\n",k,best);
    free(out);
    free(off);free(ends);free(len);free(cls);free(pack);
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==4 && !gguf_open(&g,argv[1]),"usage: nano-long FIRST_SHARD.gguf CODE.txt RUSSIAN.txt");
        require(!ai_tokenizer_init(&ref,&g),"reference tokenizer");
        ref.ignore_merges=0;
        tekInit(&g);
        text=region(MAX);nodes=region(MAX*sizeof(TekNode));heap=region(MAX*24ul);ids=region(MAX*4+4);
        NSData *file[2];
        for(int j=0;j<2;j++){
            file[j]=[NSData dataWithContentsOfFile:@(argv[2+j])];
            require(file[j].length>=MAX && file[j].length<UINT32_MAX,"text needs 64 KiB");
        }
        static uint8_t s[MAX];
        uint32_t seed=1;
#define RND ((seed=seed*1664525+1013904223)>>8)
        for(unsigned id=1000;id<g.vocab_size;id++) check(tek.raw+tek.offset[id],tek.offset[id+1]-tek.offset[id]);
        // Every short length and alphabets that maximize ties and stale keys.
        const char *alphabets[]={" ","ab","a \n","=-","0123456789","etaoin shrdlu","\xd0\xbe\xd0\xb0\xd0\xbd"};
        for(unsigned n=1;n<=600;n++) for(unsigned a=0;a<8;a++){
            unsigned m=a<7?(unsigned)strlen(alphabets[a]):256;
            for(unsigned j=0;j<n;j++) s[j]=a<7?alphabets[a][RND%m]:RND;
            check(s,n);
        }
        for(int f=0;f<2;f++) for(unsigned t=0;t<3000;t++){
            unsigned n=1+RND%(t%10?300:5000);
            check((const uint8_t *)file[f].bytes+RND%(file[f].length-n),n);
        }
        for(unsigned a=0;a<8;a++) for(unsigned n=MAX-1;n<=MAX;n++){
            unsigned m=a<7?(unsigned)strlen(alphabets[a]):256;
            for(unsigned j=0;j<n;j++) s[j]=a<7?alphabets[a][RND%m]:RND;
            check(s,n);
        }
        for(int f=0;f<2;f++) check(file[f].bytes,MAX);
        TekNode a;uint64_t h[3];int32_t out;
        require(!tek_long(&tek,s,0,&out,1,&a,h),"empty span");
        printf("IDs, caps and guard pages exact: %u tek_long runs\n",runs);

        spans("code",file[0].bytes,(unsigned)file[0].length);
        spans("Russian",file[1].bytes,(unsigned)file[1].length);
        const unsigned sizes[]={48,128,512,4096,65536};
        for(unsigned j=0;j<5;j++){
            slices("code as one span",file[0].bytes,(unsigned)file[0].length,sizes[j]);
            slices("Russian as one span",file[1].bytes,(unsigned)file[1].length,sizes[j]);
            memset(s,' ',MAX);slices("spaces",s,MAX,sizes[j]);
            for(unsigned i=0;i<MAX;i++) s[i]="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/"[RND%64];
            slices("random base64",s,MAX,sizes[j]);
        }
    }
    return 0;
}
