// Direct method calls for repeated compute encoder messages. Resolve once per
// encoder: an object's class, a KVO subclass or a method swizzled between
// encoders can then never leave a stale pointer. Any doubt keeps objc_msgSend.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#import <objc/runtime.h>
typedef id<MTLComputeCommandEncoder> Encoder;
typedef struct {
    void (*pipeline)(id,SEL,id<MTLComputePipelineState>);
    void (*buffer)(id,SEL,id<MTLBuffer>,NSUInteger,NSUInteger);
    void (*buffers)(id,SEL,const id<MTLBuffer> *,const NSUInteger *,NSRange);
    void (*bytes)(id,SEL,const void *,NSUInteger,NSUInteger);
    void (*groups)(id,SEL,MTLSize,MTLSize);
    void (*barrier)(id,SEL,MTLBarrierScope);
    unsigned direct; // bit per slot in the order above; 0 bits use objc_msgSend
} NanoImp;
static inline const char *nanoImpType(const char *t){ while(*t && strchr("rnNoORVA",*t)) t++;return t; }
// Same argument count, kinds and sizes as the public protocol declares.
static int nanoImpABI(const char *have,const char *expect){
    if(!have || !expect) return 0;
    @try {
        NSMethodSignature *a=[NSMethodSignature signatureWithObjCTypes:have];
        NSMethodSignature *b=[NSMethodSignature signatureWithObjCTypes:expect];
        if(!a || !b || a.numberOfArguments!=b.numberOfArguments ||
           *nanoImpType(a.methodReturnType)!=*nanoImpType(b.methodReturnType)) return 0;
        for(NSUInteger i=0;i<a.numberOfArguments;i++){
            const char *x=nanoImpType([a getArgumentTypeAtIndex:i]),*y=nanoImpType([b getArgumentTypeAtIndex:i]);
            NSUInteger sx,sy,ax,ay;
            NSGetSizeAndAlignment(x,&sx,&ax);NSGetSizeAndAlignment(y,&sy,&ay);
            if(*x!=*y || sx!=sy || ax!=ay) return 0;
        }
        return 1;
    } @catch(NSException *e) { return 0; }
}
static IMP nanoImpFind(Class cls,SEL sel,int validate){
    // No Method means resolution or forwarding would run: leave it to the runtime.
    Method m=class_getInstanceMethod(cls,sel);
    if(!m) return NULL;
    if(validate){
        struct objc_method_description d=protocol_getMethodDescription(@protocol(MTLComputeCommandEncoder),sel,YES,YES);
        if(!d.name) d=protocol_getMethodDescription(@protocol(MTLComputeCommandEncoder),sel,NO,YES);
        if(!nanoImpABI(method_getTypeEncoding(m),d.types)) return NULL;
    }
    IMP imp=method_getImplementation(m);
    return imp==(IMP)_objc_msgForward?NULL:imp;
}
// The ABI check is slow and depends only on the class, so remember its verdict
// per class; the pointers themselves are read again for every encoder.
static NanoImp nanoImpResolve(Encoder enc){
    static __thread struct { Class cls; unsigned good; } seen[4];
    static __thread unsigned next;
    const SEL sel[]={@selector(setComputePipelineState:),@selector(setBuffer:offset:atIndex:),
        @selector(setBuffers:offsets:withRange:),@selector(setBytes:length:atIndex:),
        @selector(dispatchThreadgroups:threadsPerThreadgroup:),@selector(memoryBarrierWithScope:)};
    NanoImp r={};
    Class cls=object_getClass(enc);
    if(!cls) return r;
    unsigned good=0,known=0;
    for(unsigned i=0;i<4;i++) if(seen[i].cls==cls){good=seen[i].good;known=1;}
    IMP imp[6];
    for(unsigned i=0;i<6;i++){
        imp[i]=!known || (good>>i&1)?nanoImpFind(cls,sel[i],!known):NULL;
        if(imp[i]) r.direct|=1u<<i;
    }
    if(!known){seen[next].cls=cls;seen[next].good=r.direct;next=(next+1)%4;}
    r.pipeline=(void *)imp[0];r.buffer=(void *)imp[1];r.buffers=(void *)imp[2];
    r.bytes=(void *)imp[3];r.groups=(void *)imp[4];r.barrier=(void *)imp[5];
    return r;
}
#define NANO_IMP(slot,call,...) if(__builtin_expect(f->slot!=NULL,1)) f->slot(e,__VA_ARGS__);else call
static inline void impPipeline(const NanoImp *f,Encoder e,id<MTLComputePipelineState> p){
    NANO_IMP(pipeline,[e setComputePipelineState:p],@selector(setComputePipelineState:),p);
}
static inline void impBuffer(const NanoImp *f,Encoder e,id<MTLBuffer> b,NSUInteger offset,NSUInteger index){
    NANO_IMP(buffer,[e setBuffer:b offset:offset atIndex:index],@selector(setBuffer:offset:atIndex:),b,offset,index);
}
static inline void impBuffers(const NanoImp *f,Encoder e,const id<MTLBuffer> *b,const NSUInteger *offsets,NSRange range){
    NANO_IMP(buffers,[e setBuffers:b offsets:offsets withRange:range],@selector(setBuffers:offsets:withRange:),b,offsets,range);
}
static inline void impBytes(const NanoImp *f,Encoder e,const void *b,NSUInteger length,NSUInteger index){
    NANO_IMP(bytes,[e setBytes:b length:length atIndex:index],@selector(setBytes:length:atIndex:),b,length,index);
}
static inline void impGroups(const NanoImp *f,Encoder e,MTLSize groups,MTLSize size){
    NANO_IMP(groups,[e dispatchThreadgroups:groups threadsPerThreadgroup:size],
             @selector(dispatchThreadgroups:threadsPerThreadgroup:),groups,size);
}
static inline void impBarrier(const NanoImp *f,Encoder e,MTLBarrierScope scope){
    NANO_IMP(barrier,[e memoryBarrierWithScope:scope],@selector(memoryBarrierWithScope:),scope);
}
#undef NANO_IMP
