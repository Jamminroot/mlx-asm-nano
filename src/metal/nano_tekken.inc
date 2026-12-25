// Nano's pinned Tekken vocabulary. Decode the GPT byte alphabet once;
// ordinary text never probes the 1000 control IDs, even for literal tags.
typedef struct {
    uint8_t *raw;
    uint32_t *offset,*slots,*first;
    uint16_t *split;
} TekTable;
static TekTable tek;
extern char *tek_frame(const TekTable *,unsigned,char *);
extern char *tek_frames(const TekTable *,const int32_t *,char *,unsigned,unsigned);
static uint8_t tekClass[0x110000];
extern unsigned tek_classes(const uint8_t *,unsigned,const uint8_t *,uint8_t *,unsigned *);
extern unsigned tek_split(const uint8_t *,unsigned *);
extern unsigned tek_lookup(const TekTable *,const uint8_t *,unsigned,unsigned);
extern unsigned tek_small(const TekTable *,const uint8_t *,unsigned,int32_t *,unsigned);

#ifdef TEK_INIT_REFERENCE
static unsigned tekCode(const uint8_t *s,unsigned len,unsigned *i){
    unsigned c=s[(*i)++];
    if(c<128) return c;
    require(*i<len && (c&224)==192 && (s[*i]&192)==128,"invalid Tekken byte alphabet");
    return ((c&31)<<6)|(s[(*i)++]&63);
}
static void tekInit(const gguf_file_t *g){
    static const struct { unsigned lo,hi,kind; } ranges[]={
#include "tekken_classes.inc"
    };
    memset(tekClass,8,sizeof tekClass);
    memset(&tekClass['A'],0,26);memset(&tekClass['a'],1,26);memset(&tekClass['0'],4,10);
    memset(tekClass+9,5,5);
    tekClass[' ']=6;tekClass['\r']=tekClass['\n']=7;tekClass['/']=9;
    for(unsigned j=0;j<sizeof ranges/sizeof ranges[0];j++)
        memset(tekClass+ranges[j].lo,ranges[j].kind,ranges[j].hi-ranges[j].lo+1);

    const unsigned n=g->vocab_size;
    require(n==262144 && g->n_merges==532391 && g->token_types && g->bos_id==1,"unexpected Tekken vocabulary");
    int inverse[512];
    for(unsigned j=0;j<512;j++) inverse[j]=-1;
    for(unsigned j=0;j<256;j++){
        unsigned at=0,len=g->token_lens[1000+j];
        require(len>0,"empty Tekken byte");
        unsigned cp=tekCode((const uint8_t *)g->token_ptrs[1000+j],len,&at);
        require(at==len && cp<512 && inverse[cp]<0,"invalid Tekken byte map");
        inverse[cp]=j;
    }
    tek.raw=malloc(2140770);
    tek.offset=malloc((n+1)*4);
    tek.slots=calloc(1<<19,4);
    tek.first=calloc(n+1,4);
    tek.split=malloc(g->n_merges*2);
    require(tek.raw && tek.offset && tek.slots && tek.first && tek.split,"Tekken allocation");
    unsigned used=0,rank=0;
    for(unsigned id=0;id<n;id++){
        const uint8_t *src=(const uint8_t *)g->token_ptrs[id];
        unsigned len=g->token_lens[id],start=used;
        tek.offset[id]=start;
        require(g->token_types[id]==(id<1000?3:1),"Tekken token type");
        if(id<1000){
            require(len<=1024 && len<=2140770-used,"Tekken control size");
            memcpy(tek.raw+used,src,len);used+=len;
            continue;
        }
        for(unsigned i=0;i<len;){
            unsigned cp=tekCode(src,len,&i);
            require(cp<512 && inverse[cp]>=0 && used<2140770,"Tekken token encoding");
            tek.raw[used++]=inverse[cp];
        }
        require(used>start && used-start<=1024,"Tekken token size");
        unsigned slot=tek_lookup(NULL,tek.raw+start,used-start,0);
        while(tek.slots[slot]) slot=(slot+1)&0x7ffff;
        tek.slots[slot]=id;
        // Each token's possible splits form a consecutive GGUF rank range.
        // Their order is NOT left-to-right. Keep the exact split sequence.
        tek.first[id]=rank;
        if(id<1256) continue;
        while(rank<g->n_merges && g->merge_lens[rank]==len+1){
            const char *m=g->merge_ptrs[rank],*sep=memchr(m,' ',len+1);
            require(sep && sep>m && sep<m+len,"Tekken merge separator");
            unsigned left=(unsigned)(sep-m);
            if(memcmp(m,src,left) || memcmp(sep+1,src+left,len-left)) break;
            unsigned bytes=0;
            for(unsigned j=0;j<left;j++) bytes+=(src[j]&192)!=128;
            tek.split[rank++]=bytes;
        }
        require(rank>tek.first[id],"Tekken merge order");
    }
    tek.offset[n]=used;tek.first[n]=rank;
    require(rank==g->n_merges && used==2140770,"Tekken table length");
}
#else
typedef struct { unsigned lo,hi,kind; } TekRange;
_Static_assert(offsetof(TekTable,offset)==8 && offsetof(TekTable,slots)==16 && offsetof(TekTable,first)==24 &&
               offsetof(TekTable,split)==32 && sizeof(TekTable)==40,"ASM Tekken ABI");
_Static_assert(offsetof(gguf_file_t,vocab_size)==92 && offsetof(gguf_file_t,token_ptrs)==96 &&
               offsetof(gguf_file_t,token_lens)==104 && offsetof(gguf_file_t,token_types)==112 &&
               offsetof(gguf_file_t,n_merges)==120 && offsetof(gguf_file_t,merge_ptrs)==128 &&
               offsetof(gguf_file_t,merge_lens)==136 && offsetof(gguf_file_t,bos_id)==144,"ASM Tekken GGUF ABI");
extern int tek_init(TekTable *,uint8_t *,const gguf_file_t *,const TekRange *,unsigned);
static void tekInit(const gguf_file_t *g){
    static const TekRange ranges[]={
#include "tekken_classes.inc"
    };
    static const char *errors[]={"","unexpected Tekken vocabulary","empty Tekken byte","invalid Tekken byte alphabet",
        "invalid Tekken byte map","Tekken allocation","Tekken token type","Tekken control size","Tekken token encoding",
        "Tekken token size","Tekken merge separator","Tekken merge order","Tekken table length"};
    unsigned code=-tek_init(&tek,tekClass,g,ranges,sizeof ranges/sizeof *ranges);
    if(code) require(0,code<sizeof errors/sizeof *errors?errors[code]:"Tekken initialization");
}
#endif

// Long spans (e.g. indentation and minified source) use a lazy min-heap.
// Entries sort by (rank, original position); stale pairs are ignored.
typedef struct { unsigned prev,next,rank; } TekNode;
#ifdef TEK_LONG_REFERENCE
static void tekPair(TekNode *nodes,unsigned i,unsigned n,const uint8_t *s,uint64_t *heap,unsigned *count){
    unsigned r=nodes[i].next;
    unsigned rank=r<n?tek_lookup(&tek,s+i,nodes[r].next-i,r-i):UINT32_MAX;
    nodes[i].rank=rank;
    if(rank==UINT32_MAX) return;
    uint64_t key=((uint64_t)rank<<32)|i;
    unsigned j=++*count;
    while(j>1 && key<heap[j/2]){heap[j]=heap[j/2];j/=2;}
    heap[j]=key;
}
static unsigned tekLong(const uint8_t *s,unsigned n,int32_t *out,unsigned cap){
    TekNode *nodes=malloc(sizeof(*nodes)*n);
    uint64_t *heap=malloc(sizeof(*heap)*3*n);
    require(nodes && heap,"Tekken BPE allocation");
    unsigned count=0,written=0;
    for(unsigned i=n;i--;){
        nodes[i]=(TekNode){i-1,i+1,UINT32_MAX};
        tekPair(nodes,i,n,s,heap,&count);
    }
    while(count){
        uint64_t key=heap[1],tail=heap[count--];
        unsigned j=1;
        while(j<=count/2){
            unsigned child=j*2;
            if(child<count && heap[child+1]<heap[child]) child++;
            if(heap[child]>=tail) break;
            heap[j]=heap[child];j=child;
        }
        heap[j]=tail;
        unsigned i=(unsigned)key;
        if(nodes[i].rank!=key>>32) continue;
        unsigned right=nodes[i].next,next=nodes[right].next;
        nodes[right].rank=UINT32_MAX;nodes[i].next=next;
        if(next<n) nodes[next].prev=i;
        if(i) tekPair(nodes,nodes[i].prev,n,s,heap,&count);
        tekPair(nodes,i,n,s,heap,&count);
    }
    for(unsigned j=0;j<n;j=nodes[j].next){
        unsigned id=tek_lookup(&tek,s+j,nodes[j].next-j,0);
        if(!id || written==cap){written=0;break;}
        out[written++]=id;
    }
    free(nodes);free(heap);
    return written;
}
static unsigned tekEncode(const uint8_t *s,unsigned len,int32_t *out,unsigned cap){
    if(!len || !cap || len>cap*1024u) return 0;
    unsigned stack[1024];
    size_t need=((size_t)len+1)*2+(len+4)/4;
    unsigned *offset=need<=1024?stack:malloc(need*4);
    require(offset!=NULL,"Tekken scratch");
    unsigned *ends=offset+len+1;
    uint8_t *classes=(uint8_t *)(ends+len+1);
    tek_classes(s,len,tekClass,classes,offset);
    unsigned chunks=tek_split(classes,ends),start=0,written=0;
    for(unsigned j=0;j<chunks;j++){
        unsigned end=offset[ends[j]],n=end-start;
        const uint8_t *bytes=s+start;
        if(written==cap){written=0;break;}
        unsigned id=n==1?1000+*bytes:tek_lookup(&tek,bytes,n,0);
        if(id) out[written++]=id;
        else{
            unsigned size=n<=32?tek_small(&tek,bytes,n,out+written,cap-written):
                                tekLong(bytes,n,out+written,cap-written);
            if(!size){written=0;break;}
            written+=size;
        }
        start=end;
    }
    if(offset!=stack) free(offset);
    return written;
}
#else
extern unsigned tek_heap_span(const TekTable *,const uint8_t *,unsigned,int32_t *,unsigned);
extern unsigned tek_encode(const TekTable *,const uint8_t *,unsigned,int32_t *,unsigned,const uint8_t *);
#define tekLong(s,n,out,cap) tek_heap_span(&tek,s,n,out,cap)
#define tekEncode(s,n,out,cap) tek_encode(&tek,s,n,out,cap,tekClass)
#endif
