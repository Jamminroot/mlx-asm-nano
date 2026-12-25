// Exhaustive check of Nano's Tekken tables against the GGUF strings, the
// shared tokenizer and NSData. Only metadata pages of the mapping are read.
// clang -O3 -Wall -Wextra -framework Foundation bench/nano_tekken.m \
//     src/tokenizer.c src/aarch64/nano_{gguf,gguf_parse,tekken,long,tekinit,memory}.S -o /tmp/nano-tekken
// /tmp/nano-tekken FIRST_SHARD.gguf
#import <Foundation/Foundation.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <time.h>
#include "../src/gguf.h"
#include "../src/tokenizer.h"
static void require(int ok,const char *msg){ if(!ok){ fprintf(stderr,"FAIL %s\n",msg);exit(1); } }
#include "../src/metal/nano_tekken.inc"
static void checkMark(void){
    uint8_t classes[]={3,0,0,255};
    unsigned ends[3];
    require(tek_split(classes,ends)==2 && ends[0]==1 && ends[1]==3,"mark before uppercase");
}
extern void tek_base64(const uint8_t *,unsigned,char *);
// Isolate frame construction from pipe scheduling. Cover each ID once per pass.
static void timeFrames(void){
    char b64[1369],line[1394];
    uint64_t times[2][9],sizes[2]={};
    for(unsigned pass=0;pass<9;pass++) for(unsigned i=0;i<2;i++){
        unsigned mode=(pass+i)&1;
        uint64_t start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW),bytes=0;
        for(unsigned id=0;id<262144;id++){
            if(mode) bytes+=tek_frame(&tek,id,line)-line;
            else{
                unsigned at=tek.offset[id];
                tek_base64(tek.raw+at,tek.offset[id+1]-at,b64);
                bytes+=snprintf(line,sizeof line,"{\"id\":%u,\"bytes\":\"%s\"}\n",id,b64);
            }
        }
        uint64_t elapsed=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-start;
        sizes[mode]+=bytes;
        unsigned k=pass;
        while(k && times[mode][k-1]>elapsed){ times[mode][k]=times[mode][k-1];k--; }
        times[mode][k]=elapsed;
    }
    require(sizes[0]==sizes[1],"frame aggregate length");
    printf("frame median ns/ID (snprintf vs ARM64, no I/O): %.2f -> %.2f\n",
           times[0][4]/262144.,times[1][4]/262144.);
}

static gguf_file_t g;
static ai_tokenizer_t ref;
static uint8_t *edge;           // first byte of an inaccessible page
static void fail(const char *what,unsigned id,unsigned want,unsigned got){
    fprintf(stderr,"FAIL %s at %u: expected %u, got %u\n",what,id,want,got);exit(1);
}
// Inputs end right before the guard page, so any over-read faults.
static uint8_t *guarded(const void *s,unsigned n){ return memcpy(edge-n,s,n); }
static void base64(const uint8_t *s,unsigned n,unsigned id){
    char out[1500];
    NSData *want=[[NSData dataWithBytesNoCopy:(void *)s length:n freeWhenDone:NO] base64EncodedDataWithOptions:0];
    unsigned len=(unsigned)want.length;
    memset(out,'#',sizeof out);
    tek_base64(guarded(s,n),n,out);
    if(len!=(n+2)/3*4 || memcmp(out,want.bytes,len) || out[len]) fail("base64",id,len,(unsigned)strnlen(out,sizeof out));
    for(unsigned j=len+1;j<sizeof out;j++) if(out[j]!='#') fail("base64 overrun",id,len+1,j);
}
// Bytes of one side of a merge, decoded here from the byte alphabet.
static unsigned side(const char *s,unsigned len,uint8_t *out){
    unsigned n=0;
    for(unsigned i=0;i<len;){
        unsigned c=(uint8_t)s[i++];
        if(c>=128){ require((c&224)==192 && i<len,"merge alphabet");c=((c&31)<<6)|((uint8_t)s[i++]&63); }
        require(c<512 && ref.cp_to_byte[c]>=0 && n<1024,"merge byte");
        out[n++]=ref.cp_to_byte[c];
    }
    return n;
}
// Class table against the ICU of this OS, then the splitter against the
// original regular expression: every class string up to six scalars.
static NSRegularExpression *splitter;
static unsigned splits(const uint32_t *cp,unsigned n){
    uint8_t s[1024],cls[257];
    uint16_t u[512];
    unsigned len=0,units=0,at[513],off[257],ends[257];
    for(unsigned i=0;i<n;i++){
        unsigned c=cp[i];
        at[units]=i;
        if(c<0x80) s[len++]=c;
        else if(c<0x800){ s[len++]=192|c>>6;s[len++]=128|(c&63); }
        else if(c<0x10000){ s[len++]=224|c>>12;s[len++]=128|(c>>6&63);s[len++]=128|(c&63); }
        else{ s[len++]=240|c>>18;s[len++]=128|(c>>12&63);s[len++]=128|(c>>6&63);s[len++]=128|(c&63); }
        if(c<0x10000) u[units++]=c;
        else{ u[units++]=0xd7c0+(c>>10);at[units]=i;u[units++]=0xdc00|(c&1023); }
    }
    at[units]=n;
    if(tek_classes(s,len,tekClass,cls,off)!=n || off[n]!=len) fail("scalar count",n,n,0);
    unsigned count=tek_split(cls,ends);
    NSString *text=[[NSString alloc] initWithCharactersNoCopy:u length:units freeWhenDone:NO];
    const unsigned *last=ends,*scalar=at;
    __block unsigned k=0,bad=0;
    NSUInteger __block pos=0;
    [splitter enumerateMatchesInString:text options:0 range:NSMakeRange(0,units)
        usingBlock:^(NSTextCheckingResult *m,NSMatchingFlags flags,BOOL *stop){
            (void)flags;
            if(m.range.location!=pos || k>=count || last[k]!=scalar[NSMaxRange(m.range)]){ bad=1;*stop=YES;return; }
            pos=NSMaxRange(m.range);k++;
        }];
    [text release];
    if(bad || pos!=units || k!=count){
        fprintf(stderr,"FAIL split of");
        for(unsigned i=0;i<n;i++) fprintf(stderr," U+%04X",cp[i]);
        fprintf(stderr,"\n");exit(1);
    }
    return count;
}
static void checkSplits(void){
    static uint8_t want[0x110000];
    memset(want,8,sizeof want);
    const char *sets[]={"\\p{L}","\\p{M}","\\p{N}","\\s"};
    const uint8_t kinds[]={2,3,4,5};
    for(unsigned j=0;j<4;j++) @autoreleasepool {
        NSRegularExpression *re=[NSRegularExpression regularExpressionWithPattern:@(sets[j]) options:0 error:NULL];
        for(unsigned c=0;c<0x110000;c++) @autoreleasepool {
            if(c>=0xd800 && c<0xe000) continue;
            uint16_t u[2]={c,0};unsigned n=1;
            if(c>=0x10000){ u[0]=0xd7c0+(c>>10);u[1]=0xdc00|(c&1023);n=2; }
            NSString *t=[[NSString alloc] initWithCharactersNoCopy:u length:n freeWhenDone:NO];
            if([re numberOfMatchesInString:t options:NSMatchingAnchored range:NSMakeRange(0,n)]) want[c]=kinds[j];
            [t release];
        }
    }
    for(unsigned c='A';c<='Z';c++){ want[c]=0;want[c+32]=1; }
    want[' ']=6;want['\r']=want['\n']=7;want['/']=9;
    for(unsigned c=0;c<0x110000;c++) if((c<0xd800 || c>=0xe000) && want[c]!=tekClass[c]) fail("class",c,want[c],tekClass[c]);
    puts("classes: 1112064/1112064 scalars equal to this system's ICU");

    static uint32_t members[10][0x110000];
    static unsigned size[10];
    for(unsigned c=1;c<0x110000;c++) if(c<0xd800 || c>=0xe000) members[tekClass[c]][size[tekClass[c]]++]=c;
    splitter=[[NSRegularExpression alloc] initWithPattern:
        @"[^\\r\\n\\p{L}\\p{N}]?(?:(?=[\\p{L}\\p{M}])[^a-z])*(?:(?=[\\p{L}\\p{M}])[^A-Z])+|"
        @"[^\\r\\n\\p{L}\\p{N}]?(?:(?=[\\p{L}\\p{M}])[^a-z])+(?:(?=[\\p{L}\\p{M}])[^A-Z])*|"
        @"\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        options:0 error:NULL];
    require(splitter!=nil,"reference pattern");
    // A digit string picks classes, a hash picks their members.
    dispatch_apply(100,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^(size_t part){
        uint32_t seed=(uint32_t)part*2654435761u+1,cp[256];
        for(unsigned n=1;n<=6;n++){
            unsigned total=1;
            for(unsigned j=0;j<n;j++) total*=10;
            for(unsigned v=(unsigned)part;v<total;v+=100) @autoreleasepool {
                for(unsigned j=0,x=v;j<n;j++,x/=10){
                    seed=seed*1664525+1013904223;
                    cp[j]=members[x%10][(seed>>8)%size[x%10]];
                }
                splits(cp,n);
            }
        }
        for(unsigned t=0;t<2000;t++) @autoreleasepool {
            unsigned n=7+(seed=seed*1664525+1013904223)%250,few=2+(seed>>16)%9;
            for(unsigned j=0;j<n;j++){
                seed=seed*1664525+1013904223;
                unsigned k=(seed>>24)%few;
                k=(k*3+t)%10;
                cp[j]=members[k][(seed>>4)%size[k]];
            }
            splits(cp,n);
        }
    });
    puts("split: 1111110 class strings of 1..6 scalars and 200000 random ones up to 256 equal to the regex");
}
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==2 && !gguf_open(&g,argv[1]),"usage: nano-tekken FIRST_SHARD.gguf");
        require(!strcmp(g.tok_pre,"tekken-num3") && g.vocab_size==262144 && g.n_merges==532391,"unexpected GGUF");
        require(!ai_tokenizer_init(&ref,&g),"reference tokenizer");
        tekInit(&g);
        checkMark();
        timeFrames();
        size_t page=getpagesize();
        uint8_t *map=mmap(NULL,2*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        require(map!=MAP_FAILED && !mprotect(map+page,page,PROT_NONE),"guard page");
        edge=map+page;

        checkSplits();
        for(unsigned n=0;n<=8;n++) for(unsigned mask=0;mask<(1u<<n);mask++){
            int32_t ids[8];
            char expected[8*1393],*end=expected;
            for(unsigned j=0;j<n;j++){
                ids[j]=(mask>>j)&1?2:(int32_t)(j*37449);
                if(ids[j]!=2) end=tek_frame(&tek,ids[j],end);
            }
            char *dst=(char *)edge-(end-expected);
            require(tek_frames(&tek,ids,dst,n,2)==(char *)edge &&
                    !memcmp(dst,expected,end-expected),"batched wire IDs and EOS");
        }
        // 1. Decoding and base64 of every ID; hash lookup of every string.
        unsigned bytes=0,longest=0,aliases=0,shadowed=0,invalid=0;
        ref.ignore_merges=1;
        for(unsigned id=0;id<g.vocab_size;id++) @autoreleasepool {
            char want[4096];
            unsigned n=(unsigned)ai_tokenizer_decode_piece(&ref,id,want,sizeof want);
            const uint8_t *got=tek.raw+tek.offset[id];
            unsigned len=tek.offset[id+1]-tek.offset[id];
            if(n!=len) fail("decode length",id,n,len);
            if(memcmp(want,got,n)) fail("decode bytes",id,0,1);
            base64(got,len,id);
            char line[1394],b64[1369];
            tek_base64(got,len,b64);
            int bytesExpected=snprintf(line,sizeof line,"{\"id\":%u,\"bytes\":\"%s\"}\n",id,b64);
            require(bytesExpected>0 && bytesExpected<=1393,"frame size");
            char *dst=(char *)edge-bytesExpected;
            require(tek_frame(&tek,id,dst)==(char *)edge && !memcmp(dst,line,bytesExpected),"wire bytes");
            bytes+=n;if(n>longest) longest=n;
            invalid+=[[[NSString alloc] initWithBytes:got length:n encoding:NSUTF8StringEncoding] autorelease]==nil;
            unsigned found=n?tek_lookup(&tek,guarded(got,n),n,0):0;
            if(id<1000){
                // Literal control text must never produce a control ID.
                if(found){
                    unsigned m=(unsigned)ai_tokenizer_decode_piece(&ref,found,want,sizeof want);
                    if(found<1000 || m!=n || memcmp(want,got,n)) fail("control lookup",id,0,found);
                    shadowed++;
                }
                continue;
            }
            int32_t out[1024];
            unsigned count=(unsigned)ai_tokenizer_encode_chunk(&ref,want,n,out,1024);
            if(count!=1 || (unsigned)out[0]!=found) fail("whole token lookup",id,count==1?out[0]:0,found);
            aliases+=found!=id;
        }
        printf("decode: 262144/262144 IDs exact, %u bytes, longest %u, %u not UTF-8 alone\n",bytes,longest,invalid);
        printf("base64: 262144/262144 equal to NSData\n");
        printf("lookup: 261144/261144 equal to the reference, %u duplicate strings, %u equal to a control\n",aliases,shadowed);

        // 2. Each GGUF merge, then each split of each token that is NOT one.
        uint32_t *expected=malloc(4*(size_t)bytes);
        require(expected!=NULL,"allocation");
        memset(expected,255,4*(size_t)bytes);
        for(unsigned rank=0;rank<g.n_merges;rank++){
            const char *m=g.merge_ptrs[rank],*sep=memchr(m,' ',g.merge_lens[rank]);
            require(sep!=NULL,"merge separator");
            uint8_t s[2048];
            unsigned left=side(m,(unsigned)(sep-m),s);
            unsigned n=left+side(sep+1,(unsigned)(m+g.merge_lens[rank]-sep-1),s+left);
            require(left && n>left && n<=1024,"merge size");
            unsigned got=tek_lookup(&tek,guarded(s,n),n,left);
            if(got!=rank) fail("merge rank",rank,rank,got);
            unsigned id=tek_lookup(&tek,s,n,0);
            require(id>=1256,"merge result is not a token");
            uint32_t *slot=expected+tek.offset[id]+left;
            if(*slot!=UINT32_MAX) fail("repeated merge",rank,*slot,rank);
            *slot=rank;
        }
        unsigned misses=0;
        for(unsigned id=1000;id<g.vocab_size;id++){
            unsigned at=tek.offset[id],n=tek.offset[id+1]-at;
            if(tek_lookup(&tek,tek.raw+at,n,0)!=id) continue;
            for(unsigned left=1;left<n;left++){
                unsigned got=tek_lookup(&tek,tek.raw+at,n,left);
                if(got!=expected[at+left]) fail("split rank",id,expected[at+left],got);
                misses+=got==UINT32_MAX;
            }
        }
        printf("merges: 532391/532391 ranks exact, %u other splits rejected\n",misses);

        // 3. Pure BPE on every token string, bypassing the whole-word hit.
        ref.ignore_merges=0;
        unsigned small=0,large=0,rebuilt=0;
        for(unsigned id=1256;id<g.vocab_size;id++){
            unsigned at=tek.offset[id],n=tek.offset[id+1]-at;
            int32_t want[1025],got[1025];
            unsigned count=(unsigned)ai_tokenizer_encode_chunk(&ref,(const char *)tek.raw+at,n,want,1024);
            const uint8_t *s=guarded(tek.raw+at,n);
            for(unsigned mode=n>32;mode<2;mode++){
                got[count]=-7;
                unsigned k=mode?tekLong(s,n,got,1024):tek_small(&tek,s,n,got,1024);
                if(k!=count || memcmp(want,got,4*count)) fail(mode?"heap BPE":"small BPE",id,count,k);
                if(got[count]!=-7) fail("BPE overrun",id,count,count+1);
                *(mode?&large:&small)+=1;
            }
            rebuilt+=count==1 && (unsigned)want[0]==id;
        }
        printf("BPE: %u small, %u heap runs equal to the reference; %u/%u tokens merge back to themselves\n",
               small,large,rebuilt,g.vocab_size-1256);

        // 4. Base64 beyond the vocabulary: one and two bytes, then lengths.
        uint8_t s[1024];
        for(unsigned j=0;j<65536;j++) @autoreleasepool { s[0]=j>>8;s[1]=j;base64(s,2,j);if(j<256) base64(s+1,1,j); }
        uint32_t seed=1;
        for(unsigned n=0;n<=1024;n++) @autoreleasepool {
            for(unsigned j=0;j<n;j++) s[j]=(seed=seed*1664525+1013904223)>>24;
            base64(s,n,n);
        }
        puts("base64: all 1 and 2 byte inputs and lengths 0..1024 exact");
        int32_t one[4];
        require(tekEncode((const uint8_t *)"A",1,one,4)==1 && one[0]==1000+'A',"byte token");
    }
    return 0;
}
