// initOptDense on the worker's real graphs and a fake Metal device, CPU only:
// each mode must change exactly the packed dense steps, and their packers in
// mode 3. Also lists the matrices for nano_opt_dense_cpu. See the script.
#define main nano_worker_main
#include "../src/metal/nano.m"
#undef main
#include "fake.h"
static int same(const Step *a,const Step *b){
    return a->pipeline==b->pipeline && a->threads==b->threads && a->group==b->group && a->n==b->n && a->grid==b->grid &&
        a->skipShort==b->skipShort && a->parallel==b->parallel && !memcmp(a->args,b->args,a->n*sizeof(Ref));
}
static Graph old[5],plan[2];
static int is(const Step *s,NSString *name){ return s->pipeline==pipelines[name]; }
int main(int argc,char **argv){
    @autoreleasepool {
        require(argc==4,"usage: test shard1 shard2 list");
        openNano(argv);
        gpu=(id)[FakeObject new];queue=(id)gpu;
        compile(0);
        dualSpan=getenv("NANO_DOWN2")!=NULL;
        if(getenv("NANO_BYTE_UP")) byteUp=atoi(getenv("NANO_BYTE_UP"));
        draftPath=getenv("NANO_DFLASH");treeEnabled=draftPath && getenv("NANO_TREE");
        build();
        const unsigned mode=atoi(getenv("NANO_OPT_DENSE")),graphs=draftPath?2:1;
        Graph *g[]={&single,&verify,&packGraph,&copyBlock,&shortBlock};
        for(unsigned i=0;i<5;i++) old[i]=*g[i];
        schedule=23;
        for(unsigned v=0;v<graphs;v++){ planDecode(g[v],v);plan[v]=scheduled[v]; }
        initOptDense();
        for(unsigned v=0;v<graphs;v++) planDecode(g[v],v);
        unsigned tiles=0,escapes=0,packs=0;
        FILE *list=fopen(argv[3],"w");require(list!=NULL,"list");
#ifdef NANO_OPT_DENSE_COMPARE
        for(unsigned pass=0;pass<4;pass++){ // switching must be reversible
            const unsigned now=(unsigned[]){1,2,0,2}[pass];
            selectOptDense(now);
#else
        {
            const unsigned now=mode;
#endif
            tiles=escapes=0;
            for(unsigned v=0;v<2*graphs;v++){
                const Graph *n=v<graphs?g[v]:&scheduled[v-graphs],*o=v<graphs?&old[v]:&plan[v-graphs];
                const unsigned ver=v%graphs;
                require(n->n==o->n,"step count");
                for(unsigned i=0;i<o->n;i++){
                    const Step *a=o->steps+i,*b=n->steps+i;
                    // Fused gates leave disabled steps behind in the plans.
                    if(!a->threads){ require(!b->threads,"disabled step revived");continue; }
                    int tile=is(a,ver?@"packed_verify":@"packed_mv"),esc=is(a,ver?@"esc12_verify":@"esc12_mv");
                    if(!now || (!tile && !esc)){ require(same(a,b),"unrelated step changed");if(!tile && !esc) continue; }
                    const unsigned *cfg=a->args[0].b.contents;
                    if(now){
                        NSString *name=[NSString stringWithFormat:@"od_%@%@_%@",tile?@"tile":@"esc",
                            now==1?@"2":now==2?@"4":@"q",ver?@"verify":@"mv"];
                        const unsigned rows=now==1?2:4;
                        require(is(b,name) && b->threads*rows==cfg[1]*32 && b->group==(now==1?64:32) && b->n==7 && b->grid==a->grid &&
                                b->parallel==a->parallel && b->skipShort==a->skipShort && !memcmp(a->args,b->args,7*sizeof(Ref)),"dense step");
                        require(b->threads/b->group*4==cfg[1],"four rows per threadgroup");
                    }
                    if(tile) tiles++;else escapes++;
                    if(!v && list){
                        const char *p=(const char *)a->args[1].b.contents+a->args[1].off;
                        int first=p>=(char *)file.mmap_base && p<(char *)file.mmap_base+file.mmap_size;
                        const gguf_file_t *f=first?&file:&second;
                        fprintf(list,"%s %llu %u %u\n",argv[first?1:2],(unsigned long long)(p-(char *)f->mmap_base),cfg[0],cfg[1]);
                    }
                }
            }
            if(list) fclose(list);
            list=NULL;
        }
        require(old[2].n==packGraph.n,"pack count");
        for(unsigned i=0;i<packGraph.n;i++){
            const Step *a=old[2].steps+i,*b=packGraph.steps+i;
            if(same(a,b)) continue;
            packs++;
            int esc=is(a,@"esc12_pack");const Ref *s=a->args+(esc?1:0);
            require(mode==3 && (esc || is(a,@"pack_bf")) && is(b,esc?@"od_pack_escq":@"od_pack_tileq") && b->n==5 &&
                    b->threads==a->threads && b->group==a->group && !memcmp(b->args+1,s,4*sizeof(Ref)),"pack step");
            const unsigned *cfg=b->args[0].b.contents;
            require(cfg[0]*cfg[1]/4==b->threads && b->args[2].off==0,"pack dimensions (gate planes?)");
        }
        require(packs==(mode==3?(tiles+escapes)/(2*graphs):0),"packers");
        require(!memcmp(&old[3],&copyBlock,sizeof(Graph)) && !memcmp(&old[4],&shortBlock,sizeof(Graph)),"prompt graphs changed");
        printf("mode %u, %u graphs: %u tile and %u escape matrices each, %u packers changed\n",mode,2*graphs,tiles/(2*graphs),escapes/(2*graphs),packs);
    }
}
