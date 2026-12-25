#ifndef NANO_GGUF_ASM_H
#define NANO_GGUF_ASM_H
#include "../src/gguf.h"
// Fill *g from a mapped file, like the part of gguf_open() after mmap. Zero or
// one of the codes below. Any previous contents of *g are discarded. g then owns
// the mapping and the malloc'ed tables, so gguf_close(g) releases both, also
// after an error. Nothing is read outside [base,base+size).
int nano_gguf_parse(gguf_file_t *g,const void *base,size_t size);
enum {
    NANO_GGUF_MAGIC=-1, NANO_GGUF_VERSION=-2,
    NANO_GGUF_SHORT=-3,     // a value runs past the end of the file
    NANO_GGUF_TYPE=-4,      // unknown value or element type
    NANO_GGUF_COUNT=-5,     // more elements than bytes left, or a 4 GiB string
    NANO_GGUF_NDIMS=-6, NANO_GGUF_ALIGN=-7,
    NANO_GGUF_DEPTH=-8,     // arrays nested deeper than 8
    NANO_GGUF_REPEAT=-9,    // second tokens, merges or token_type array
    NANO_GGUF_TOKENS=-10,   // token_type and tokens differ in length
    NANO_GGUF_RANGE=-11,    // tensor data starts past the end of the file
    NANO_GGUF_MEMORY=-12
};
#endif
