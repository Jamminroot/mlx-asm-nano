// selectOptDown on the worker's real graphs and a fake Metal device, CPU only:
// steps, layer spans and all 32 schedules for every mode, and the way back to
// mode 0. Runs in the patched copy, see nano_opt_down.sh.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
#include <sys/mman.h>
@interface FakeObject : NSObject { @public NSUInteger length;void *contents; } @end
@implementation FakeObject // device, library, function, pipeline and buffer
- (id)add:(NSUInteger)n contents:(void *)p { FakeObject *b=[FakeObject new];b->length=n;b->contents=p;return b; }
- (id)newBufferWithLength:(NSUInteger)n options:(NSUInteger)o {
    (void)o;void *p=mmap(NULL,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
    require(p!=MAP_FAILED,"mmap");return [self add:n contents:p];
}
- (id)newBufferWithBytes:(const void *)p length:(NSUInteger)n options:(NSUInteger)o { (void)o;return [self add:n contents:(void *)p]; }
- (id)newBufferWithBytesNoCopy:(void *)p length:(NSUInteger)n options:(NSUInteger)o deallocator:(id)d { (void)o;(void)d;return [self add:n contents:p]; }
- (id)newLibraryWithSource:(NSString *)s options:(id)o error:(NSError **)e { (void)s;(void)o;(void)e;return [self retain]; }
- (id)newFunctionWithName:(NSString *)name { (void)name;return [FakeObject new]; }
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(NSUInteger)o reflection:(void *)r error:(NSError **)e {
    (void)o;(void)r;(void)e;return [(id)d.computeFunction retain];
}
- (NSUInteger)functionType { return MTLFunctionTypeKernel; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)length { return length; }
- (void *)contents { return contents; }
@end


static int same(const Step *a,const Step *b){
    return a->pipeline==b->pipeline && a->threads==b->threads && a->group==b->group && a->n==b->n && a->grid==b->grid &&
        a->skipShort==b->skipShort && !memcmp(a->args,b->args,a->n*sizeof(Ref));
}
static Graph old[2],oldPlan[32][2];
static LayerSpan oldSpans[2][40];
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==4,"usage: test shard1 shard2 label");
        openNano(argv);
        gpu=(id)[FakeObject new];
        compile(0);
        dualSpan=getenv("NANO_DOWN2")!=NULL;
        if(getenv("NANO_BYTE_UP")) byteUp=atoi(getenv("NANO_BYTE_UP"));
        draftPath=getenv("NANO_DFLASH");
        treeEnabled=draftPath && getenv("NANO_TREE");
        build();
        const unsigned graphs=draftPath?2:1;
        Graph *g[]={&single,&verify};
        for(schedule=0;schedule<32;schedule++){ // the unpatched startup
            if(!schedule) continue;
            for(unsigned v=0;v<graphs;v++){ planDecode(g[v],v);oldPlan[schedule][v]=scheduled[v]; }
        }
        old[0]=single;old[1]=verify;memcpy(oldSpans,spans,sizeof spans);
        static Graph copies[2];copies[0]=copyBlock;copies[1]=shortBlock;
        unsigned plans=0,removed=0;
        for(unsigned round=0;round<2;round++) for(unsigned mode=round?4:0;mode<=OPT_DOWN_MODES;mode=round?mode-1:mode+1){
            for(schedule=0;schedule<32;schedule++){
                selectOptDown(mode);
                for(unsigned v=0;v<graphs;v++){
                    const Graph *n=g[v],*o=&old[v];
                    const unsigned drop=mode==0?0:mode==1?1:2,group=mode==1?128:4096>>mode;
                    require(n->n+drop*28==o->n,"step count");
                    unsigned at=0,found=0;
                    for(unsigned i=0;i<o->n;i++){
                        const Step *s=o->steps+i;
                        if(!mode || s->pipeline!=pipelines[@"sp_masks"]){ require(same(s,n->steps+at),"step changed");at++;continue; }
                        const Step *f=n->steps+at,*d=s+1,*join=s+2;
                        found++;
                        require(f->pipeline==pipelines[mode==1?@"sp_opt_span":@"sp_opt_tile"] && f->n==6 && f->group==group && f->grid==ONE,"fused step");
                        require(f->threads==(mode==1?d->threads:(v?40:10)*3*group),"fused threads");
                        const Ref want[]={d->args[0],d->args[1],s->args[0],d->args[4],d->args[5],mode==1?join->args[0]:join->args[1]};
                        require(!memcmp(want,f->args,sizeof want),"fused bindings");
                        if(mode==1) require(same(join,f+1),"join changed");
                        at+=mode==1?2:1;i+=2;
                    }
                    require(at==n->n && (!mode || found==28),"projections");
                    removed+=drop*28;
                    for(unsigned l=0;l<40;l++){
                        const LayerSpan *a=&oldSpans[v][l],*b=&spans[v][l];
                        require(a->rec==b->rec && a->moe==b->moe && same(o->steps+a->qkv,n->steps+b->qkv),"qkv span");
                        if(a->moe) require(same(o->steps+a->route,n->steps+b->route) && same(o->steps+a->shared,n->steps+b->shared) &&
                                           same(o->steps+a->finish,n->steps+b->finish) && b->finish-b->shared==a->finish-a->shared &&
                                           a->shared-a->route-drop==b->shared-b->route && a->finish-a->qkv-drop==b->finish-b->qkv,"expert spans");
                    }
                    if(!schedule) continue;
                    plans++;
                    require(scheduled[v].n==n->n,"plan length");
                    if(!mode) require(!memcmp(scheduled[v].steps,oldPlan[schedule][v].steps,o->n*sizeof(Step)),"mode 0 differs from the original plan");
                    // Same steps before and after planning, experts in order, and
                    // the fused projection in a wave of its own chain.
                    unsigned expert=0;
                    for(unsigned l=0;l<40;l++) if(spans[v][l].moe) for(unsigned i=spans[v][l].route+3;i<spans[v][l].shared;i++){
                        const Step *s=n->steps+i;
                        unsigned from=spans[v][l].qkv,to=spans[v][l].finish,hit=0;
                        static unsigned last,wave;
                        if(i==spans[v][l].route+3) last=0;
                        wave=0;
                        for(unsigned j=from;j<to;j++){
                            const Step *p=scheduled[v].steps+j;
                            if(!p->threads) continue;
                            wave+=!p->parallel;
                            if(p->args[p->n-1].b==s->args[s->n-1].b && p->threads==s->threads && p->args[0].b==s->args[0].b && p->pipeline==s->pipeline){
                                hit++;require(wave>last || i==spans[v][l].route+3,"dependent experts share a wave");last=wave;
                            }
                        }
                        require(hit==1 || (schedule&PAIR_UP),"expert step lost");expert+=hit;
                    }
                    require(expert,"no experts");
                }
                require(!memcmp(&copies[0],&copyBlock,sizeof(Graph)) && !memcmp(&copies[1],&shortBlock,sizeof(Graph)),"prompt graphs changed");
            }
            if(round && !mode) break;
        }
        printf("%-6s steps %u/%u: %u plans, %u dispatches removed\n",argv[3],old[0].n,old[1].n,plans,removed);
    }
    return 0;
}
