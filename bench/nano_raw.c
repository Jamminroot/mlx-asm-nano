// clang -O2 bench/nano_raw.c src/aarch64/nano_wire.S -o build/nano-raw
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct { uint8_t *bytes; uint32_t *offsets; } Table;
extern uint8_t *nano_raw_frames(const Table *,const int32_t *,uint8_t *,unsigned,unsigned);

static uint8_t *guard(void){
    size_t page=getpagesize();
    assert(page>=8*1032);
    uint8_t *p=mmap(NULL,2*page,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    assert(p!=MAP_FAILED && !mprotect(p+page,page,PROT_NONE));
    return p+page;
}
int main(void){
    uint8_t *src=guard(),*dst=guard(),ref[8*1032];
    uint32_t offsets[9];
    int32_t ids[]={7,0,1,2,3,4,5,6};
    for(unsigned i=1;i<=8192;i++) src[-(int)i]=(i*119)^(i>>4);
    for(unsigned len=0;len<=1024;len++){
        Table table={src-8*len,offsets};
        for(unsigned i=0;i<=8;i++) offsets[i]=len*i;
        for(unsigned eos=0;eos<=8;eos++){
            unsigned n=0;
            for(unsigned k=0;k<=8;k++){
                uint8_t *out=dst-n;
                out[-1]=0x5a;
                assert(nano_raw_frames(&table,ids,out,k,eos)==dst);
                assert(out[-1]==0x5a && !memcmp(out,ref,n));
                if(k==8 || ids[k]==(int)eos) continue;
                memcpy(ref+n,ids+k,4);
                memcpy(ref+n+4,&len,4);
                memcpy(ref+n+8,table.bytes+offsets[ids[k]],len);
                n+=8+len;
            }
        }
    }
    puts("83025 raw batches exact, lengths 0..1024, EOS and guard pages");
}
