// nano_parts vs encode() semantics written in C over the C reference tokenizer
// (nano_tekken.inc), on the real vocabulary. CPU only. See nano_parts.sh.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include "../src/gguf.h"
static void check(int ok,const char *msg){ if(!ok){fprintf(stderr,"nano_parts: %s\n",msg);exit(1);} }
#define require check
#define TEK_INIT_REFERENCE
#define TEK_LONG_REFERENCE
#include "../src/metal/nano_tekken.inc"
#undef require
#define CTX 65536
extern unsigned nano_parts(const TekTable *,const uint8_t *,const uint8_t *,size_t,int32_t *,unsigned);
extern unsigned tek_encode(const TekTable *,const uint8_t *,unsigned,int32_t *,unsigned,const uint8_t *);

// nano_parts.S and nano_long.S are assembled to call these.
static int stub,failMalloc;
static unsigned calls;
unsigned testEncode(const TekTable *t,const uint8_t *s,unsigned n,int32_t *out,unsigned cap,const uint8_t *lut){
    calls++;
    if(stub) return 1;
    check(t==&tek && lut==tekClass,"tek_encode arguments");
    return tek_encode(t,s,n,out,cap,lut);
}
void *testMalloc(size_t n){ return failMalloc?NULL:malloc(n); }

// nano_parts with known callee-saved registers; *changed counts altered ones.
unsigned partsABI(const TekTable *,const uint8_t *,const uint8_t *,size_t,int32_t *,unsigned,uint64_t *changed);
__asm__(".text\n.p2align 2\n_partsABI:\n"
    "stp x29,x30,[sp,#-176]!\nmov x29,sp\n"
    "stp x19,x20,[sp,#16]\nstp x21,x22,[sp,#32]\nstp x23,x24,[sp,#48]\nstp x25,x26,[sp,#64]\nstp x27,x28,[sp,#80]\n"
    "stp d8,d9,[sp,#96]\nstp d10,d11,[sp,#112]\nstp d12,d13,[sp,#128]\nstp d14,d15,[sp,#144]\nstr x6,[sp,#160]\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x\\r,#(\\r*257)\n.endr\n"
    ".irp r,8,9,10,11,12,13,14,15\nfmov d\\r,x19\n.endr\n"
    "bl _nano_parts\nmov x1,#0\nmov x2,sp\ncmp x2,x29\ncinc x1,x1,ne\n"
    ".irp r,19,20,21,22,23,24,25,26,27,28\nmov x2,#(\\r*257)\ncmp x\\r,x2\ncinc x1,x1,ne\n.endr\n"
    "mov x4,#(19*257)\n.irp r,8,9,10,11,12,13,14,15\nfmov x2,d\\r\ncmp x2,x4\ncinc x1,x1,ne\n.endr\n"
    "mov sp,x29\nldr x3,[sp,#160]\nstr x1,[x3]\n"
    "ldp x19,x20,[sp,#16]\nldp x21,x22,[sp,#32]\nldp x23,x24,[sp,#48]\nldp x25,x26,[sp,#64]\nldp x27,x28,[sp,#80]\n"
    "ldp d8,d9,[sp,#96]\nldp d10,d11,[sp,#112]\nldp d12,d13,[sp,#128]\nldp d14,d15,[sp,#144]\n"
    "ldp x29,x30,[sp],#176\nret\n");

// Validity by construction: decode loosely, encode again, compare.
static unsigned put(uint32_t c,uint8_t *d){
    if(c<0x80){d[0]=c;return 1;}
    if(c<0x800){d[0]=0xc0|c>>6;d[1]=0x80|(c&63);return 2;}
    if(c<0x10000){d[0]=0xe0|c>>12;d[1]=0x80|(c>>6&63);d[2]=0x80|(c&63);return 3;}
    d[0]=0xf0|c>>18;d[1]=0x80|(c>>12&63);d[2]=0x80|(c>>6&63);d[3]=0x80|(c&63);return 4;
}
static int valid(const uint8_t *s,size_t n){
    while(n){
        unsigned len=*s<0x80?1:*s<0xe0?2:*s<0xf0?3:4;
        uint32_t c=len==1?*s:*s&(0x7f>>len);
        uint8_t again[4];
        if(len>n) return 0;
        for(unsigned i=1;i<len;i++) c=c<<6|(s[i]&63);
        if(c>0x10ffff || (c>=0xd800 && c<0xe000) || put(c,again)!=len || memcmp(s,again,len)) return 0;
        s+=len;n-=len;
    }
    return 1;
}
static unsigned reference(const uint8_t *s,size_t bytes,int32_t *ids,unsigned cap){
    size_t at=0;
    unsigned n=1;
    if(!cap) return 0;
    ids[0]=1;
    while(at<bytes){
        uint32_t head;
        if(n>=cap || bytes-at<4) return 0;
        memcpy(&head,s+at,4);at+=4;
        if(head>>31){
            if((head&=0x7fffffff)>=262144) return 0;
            ids[n++]=(int32_t)head;
            continue;
        }
        if(!head) continue;
        if(head>bytes-at || !valid(s+at,head)) return 0;
        unsigned added=tekEncode(s+at,head,ids+n,cap-n-1);
        if(!added) return 0;
        n+=added;at+=head;
    }
    return n;
}

// Both buffers lie between unreadable pages, against either one.
#define ROOM (4u<<20)
static uint8_t *area(void){
    size_t page=(size_t)getpagesize();
    uint8_t *p=mmap(NULL,ROOM+2*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    check(p!=MAP_FAILED && !mprotect(p,page,PROT_NONE) && !mprotect(p+page+ROOM,page,PROT_NONE),"mmap");
    return p+page;
}
static uint8_t *srcArea,*idArea;
static int32_t want[CTX+2];
static unsigned accepted,rejected;
static unsigned compare(const uint8_t *s,size_t n,unsigned cap){
    check(n<=ROOM && cap<=CTX+1,"test buffer");
    unsigned expect=reference(s,n,want,cap);
    for(int low=0;low<2;low++){
        uint8_t *src=low?srcArea:srcArea+ROOM-n;
        int32_t *ids=low?(int32_t *)idArea:(int32_t *)(idArea+ROOM)-cap;
        uint64_t changed;
        memcpy(src,s,n);
        if(low) ids[cap]=0x5a5a5a5a;
        unsigned got=partsABI(&tek,tekClass,src,n,ids,cap,&changed);
        if(got!=expect) fprintf(stderr,"%u ids, C gives %u (%zu bytes, capacity %u)\n",got,expect,n,cap);
        check(got==expect,"wrong result");
        check(!changed,"callee-saved register changed");
        check(!got || !memcmp(ids,want,got*4),"ids differ");
        check(!memcmp(src,s,n),"source changed");
        if(low) check(ids[cap]==0x5a5a5a5a,"write past capacity");
    }
    if(expect) accepted++; else rejected++;
    return expect;
}

static uint64_t rng;
static uint32_t rnd(uint32_t n){ rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return (uint32_t)(rng>>32)%n; }
static uint8_t buffer[ROOM],damaged[ROOM];
static size_t used;
static void word(uint32_t v){ memcpy(buffer+used,&v,4);used+=4; }
static void text(const void *s,size_t n){ word((uint32_t)n);memcpy(buffer+used,s,n);used+=n; }
static size_t randomText(uint8_t *d,unsigned chars){
    static const char *words[]={" return","    ","Привет"," мир","ё","\r\n","2026","</s>","[INST]","中文","🌋\u200d","e\u0301","\n\n","(x)","ABCd"};
    static const uint32_t edge[]={0,0x7f,0x80,0x7ff,0x800,0xd7ff,0xe000,0xfeff,0xfffe,0xffff,0x10000,0x10ffff};
    size_t n=0;
    unsigned kind=rnd(6);
    while(chars--) switch(kind==5?rnd(5):kind){
        case 0: d[n++]=(uint8_t)(32+rnd(95));break;
        case 1: n+=put(0x410+rnd(64),d+n);break;
        case 2: { const char *w=words[rnd(sizeof words/sizeof *words)];size_t k=strlen(w);memcpy(d+n,w,k);n+=k;break; }
        case 3: { uint32_t c=rnd(0x110000);if(c>=0xd800 && c<0xe000) c=0;n+=put(c,d+n);break; }
        default: n+=put(edge[rnd(12)],d+n);
    }
    return n;
}
static void randomCase(void){
    static uint8_t s[16384];
    used=0;
    for(unsigned parts=rnd(8);parts--;) switch(rnd(5)){
        case 0: case 1: word(0x80000000u|rnd(262144));break;
        case 2: if(!rnd(3)) word(0);break;
        default: { size_t n=randomText(s,1+rnd(rnd(8)?40:600));text(s,n); }
    }
    unsigned n=compare(buffer,used,CTX);
    check(n>0,"valid case rejected");
    for(unsigned d=0;d<3;d++) compare(buffer,used,n+d);  // around the exact size
    compare(buffer,used,n-1);
    compare(buffer,used,rnd(n+1));
    for(unsigned k=0;k<6 && used;k++){
        size_t size=used;
        memcpy(damaged,buffer,used);
        switch(rnd(4)){
            case 0: size=rnd((uint32_t)used);break;
            case 1: damaged[rnd((uint32_t)used)]^=1<<rnd(8);break;
            case 2: damaged[rnd((uint32_t)used)]=(uint8_t)rnd(256);break;
            default: { uint32_t i=rnd((uint32_t)used);memmove(damaged+i,damaged+i+1,used-i-1);size--; }
        }
        compare(damaged,size,CTX);
    }
}

#define BYTES(cap,expect,...) do{ const uint8_t b_[]={__VA_ARGS__};check(compare(b_,sizeof b_,cap)==(expect),"directed: " #__VA_ARGS__); }while(0)
static void directed(void){
    int32_t none=0;
    check(nano_parts(&tek,tekClass,NULL,0,&none,1)==1 && none==1,"empty prompt");
    check(nano_parts(&tek,tekClass,NULL,0,NULL,0)==0,"no capacity");
    for(unsigned n=1;n<4;n++){ const uint8_t z[3]={0};check(!compare(z,n,8),"short header"); }
    BYTES(8,2,0,0,0,128);BYTES(8,2,255,255,3,128);BYTES(8,0,0,0,4,128);BYTES(8,0,255,255,255,255);BYTES(8,0,0,0,0,192);
    BYTES(2,2,5,0,0,128);BYTES(1,0,5,0,0,128);                     // ids may fill the buffer
    BYTES(3,2,1,0,0,0,'a');BYTES(2,0,1,0,0,0,'a');                 // text leaves one free
    BYTES(8,2,1,0,0,0,0);                                          // embedded NUL
    BYTES(8,1,0,0,0,0,0,0,0,0);BYTES(1,0,0,0,0,0);BYTES(2,0,5,0,0,128,0,0,0,0);
    BYTES(8,0,2,0,0,0,'a');BYTES(8,0,255,255,255,127,'a');BYTES(8,0,1,0,0,0,'a','b');
    BYTES(8,0,1,0,0,0,0xd0,1,0,0,0,0x90);                          // a character cannot span records
    // Every id.
    for(uint32_t from=0;from<262144;from+=32768){
        used=0;
        for(uint32_t i=0;i<32768;i++) word(0x80000000u|(from+i));
        check(compare(buffer,used,CTX)==32769,"explicit ids");
    }
    // Every length and position of a bad byte around the vector loop.
    static uint8_t s[80];
    for(unsigned n=1;n<=80;n++) for(unsigned at=0;at<=n;at++){
        memset(s,'a',sizeof s);
        if(at<n) s[at]=0xff;
        used=0;word(0x80000007u);text(s,n);
        check(!compare(buffer,used,CTX)==(at<n),"vector boundary");
        if(at+1<n){ s[at]=0xd0;s[at+1]=0x96;used=0;text(s,n);check(compare(buffer,used,CTX)>0,"vector boundary"); }
    }
    // Text and heap spans past the static scratch of tek_encode, then its malloc failing.
    static uint8_t big[300000];
    for(unsigned kind=0;kind<3;kind++) for(unsigned n=65535;n<=(kind?65537:300000u);n+=kind?1:234465/3){
        for(unsigned i=0;i<n;i++) big[i]=kind==0?"word 12\n"[i&7]:kind==1?' ':(uint8_t)('a'+i%7);
        used=0;word(0x80000003u);text(big,n);word(0x80000004u);
        unsigned got=compare(buffer,used,CTX);
        if(kind) check(got>0,"long text");
        if(n>65536){
            failMalloc=1;
            check(!nano_parts(&tek,tekClass,buffer,used,(int32_t *)idArea,CTX),"failed malloc accepted");
            failMalloc=0;
        }
    }
}
// The validator alone, tek_encode replaced: all 1-3 byte strings, all 4-byte
// strings with lead F0-FF, all other 4-byte leads with edge values.
static unsigned long long exhaustive(unsigned part,unsigned parts){
    static const uint8_t edges[]={0,0x41,0x7f,0x80,0x8f,0x90,0x9f,0xa0,0xbf,0xc0,0xc2,0xdf,0xe0,0xed,0xf0,0xf4,0xff};
    unsigned long long count=0;
    int32_t ids[4];
    stub=1;
    #define TRY(len) do{ memcpy(p,&(uint32_t){len},4);unsigned before=calls,got=nano_parts(&tek,tekClass,p,4+len,ids,4); \
        int ok=valid(p+4,len);check(got==(ok?2u:0u) && calls-before==(unsigned)ok,"UTF-8 validation");count++; }while(0)
    for(unsigned a=part;a<256;a+=parts){
        uint8_t *p=srcArea+ROOM-5;
        p[4]=a;TRY(1);
        for(unsigned b=0;b<256;b++){
            p=srcArea+ROOM-6;p[4]=a;p[5]=b;TRY(2);
            for(unsigned c=0;c<256;c++){
                p=srcArea+ROOM-7;p[4]=a;p[5]=b;p[6]=c;TRY(3);
                p=srcArea+ROOM-8;p[4]=a;p[5]=b;p[6]=c;
                for(unsigned d=0;d<(a>=0xf0?256:sizeof edges);d++){p[7]=a>=0xf0?d:edges[d];TRY(4);}
            }
        }
    }
    stub=0;
    return count;
}
static double now(void){ return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-3; }
static void timing(const char *path){
    static int32_t ids[CTX];
    static uint8_t s[100000];
    FILE *f=fopen(path,"rb");
    check(f!=NULL,"timing text");
    size_t n=fread(s,1,sizeof s,f);
    fclose(f);
    while(n && !valid(s,n)) n--;
    used=0;text(s,n);
    double best[2]={1e9,1e9};
    for(int r=0;r<40;r++) for(int k=0;k<2;k++){
        double t=now();
        stub=k;
        unsigned got=nano_parts(&tek,tekClass,buffer,used,ids,CTX);
        t=now()-t;
        stub=0;
        check(got>1,"timing text rejected");
        if(t<best[k]) best[k]=t;
    }
    printf("%s: %zu bytes, %.0f us, of which checks %.1f us\n",strrchr(path,'/')+1,n,best[0],best[1]);
}
int main(int argc,char **argv){
    static gguf_file_t g;
    check(argc>=4 && !gguf_open(&g,argv[1]),"usage: test model mode argument [argument]");
    srcArea=area();idArea=area();
    tekInit(&g);
    if(!strcmp(argv[2],"utf8") && argc==5)
        printf("utf8 part %s: %llu strings agree\n",argv[3],exhaustive((unsigned)atoi(argv[3]),(unsigned)atoi(argv[4])));
    else if(!strcmp(argv[2],"random") && argc==5){
        unsigned seed=(unsigned)atoi(argv[3]),n=(unsigned)atoi(argv[4]);
        rng=88172645463325252ULL*(2*seed+1);
        if(seed==1) directed();
        while(n--) randomCase();
        printf("random seed %u: %u accepted, %u rejected, all agree\n",seed,accepted,rejected);
    }else if(!strcmp(argv[2],"time")) for(int i=3;i<argc;i++) timing(argv[i]);
    else{ // "ids": requests {u32 bytes, payload} from a file, one line of ids each
        FILE *f=fopen(argv[3],"rb");
        uint32_t n;
        static int32_t ids[CTX];
        check(f!=NULL,"request file");
        while(fread(&n,4,1,f)==1){
            check(n<=sizeof buffer && fread(buffer,1,n,f)==n,"request file");
            n=nano_parts(&tek,tekClass,buffer,n,ids,CTX);
            for(unsigned i=0;i<n;i++) printf("%s%d",i?" ":"",ids[i]);
            puts("");
        }
        fclose(f);
    }
    return 0;
}
