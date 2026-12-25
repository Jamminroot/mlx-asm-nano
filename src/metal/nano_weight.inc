// GGUF lookup and Metal mapping ABI for nano_weight.S.

typedef struct {
    void  *base;
    size_t len;
    size_t delta;
    size_t bytes;
} NanoWeightMap;

_Static_assert(sizeof(gguf_tensor_t) == 64 &&
               offsetof(gguf_tensor_t, ndims) == 8 &&
               offsetof(gguf_tensor_t, dims) == 16 &&
               offsetof(gguf_tensor_t, ggml_type) == 48 &&
               offsetof(gguf_tensor_t, offset) == 56 &&
               offsetof(gguf_file_t, mmap_base) == 0 &&
               offsetof(gguf_file_t, mmap_size) == 8 &&
               offsetof(gguf_file_t, data_offset) == 16 &&
               sizeof(NanoWeightMap) == 32 &&
               sizeof(Ref) == 24 &&
               MTLResourceStorageModeShared == 0,
               "ASM nano_weight ABI mismatch");

extern int nano_lookup(const gguf_file_t *first, const gguf_file_t *second,
                       const char *name, int layer,
                       const gguf_tensor_t **tensor_out, const gguf_file_t **owner_out);
extern int nano_weight_plan(const gguf_file_t *first, const gguf_file_t *second,
                            const char *name, int layer, unsigned type,
                            const size_t shape[3], size_t page, NanoWeightMap *out);
extern int nano_weight(id<MTLDevice> gpu, const gguf_file_t *first,
                       const gguf_file_t *second, const char *name, int layer,
                       unsigned type, const size_t shape[3], Ref *out);

static const gguf_tensor_t *lookup(const char *name, gguf_file_t **owner) {
    const gguf_tensor_t *t = NULL;
    const gguf_file_t *g = NULL;
    int rc = nano_lookup(&file, &second, name, layer, &t, &g);
    require(rc >= 0, "tensor name overflow");
    if (owner) *owner = (gguf_file_t *)g;
    return t;
}

#define find(name) lookup(name, NULL)

static Ref weight(const char *name, unsigned type, size_t k, size_t n, size_t e) {
    const size_t shape[3] = {k, n, e};
    Ref r = {nil, 0, 0};
    int rc = nano_weight(gpu, &file, &second, name, layer, type, shape, &r);
    require(rc != -1, "tensor name overflow");
    require(rc != -6, "Metal GGUF mapping failed");
    require(rc == 0, name);
    return r;
}
