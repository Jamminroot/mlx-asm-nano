// NANO_PREPARE=1: encode the verifier of the next tree cycle, with the draw
// and commit after it, while the GPU runs the current one (nano_tree.S). Only
// the MTP proposal needs the accepted position and is encoded in time.
// Tokens, positions and tree are read from buffers at execution. Encoding
// depends on the end of the context in two ways: the index is used above 2048
// rows, and index_score gets a group per four rows. The bound is the largest
// possible end; rows past a position's own end return at once.
// NANO_PREPARE_AB=1: ABBA BAAB per request.
typedef struct { void *command; unsigned bound,on,used,made; } NanoTreeNext;
extern NanoTreeNext nano_tree_next;
_Static_assert(offsetof(NanoTreeNext,bound)==8 && offsetof(NanoTreeNext,used)==16 &&
               sizeof(NanoTreeNext)==24,"prepared tree ABI");
static void prepareSelect(void){
    static int mode=-1,both;
    static unsigned trial;
    NanoTreeNext *n=&nano_tree_next;
    if(mode<0){
        const char *s=getenv("NANO_PREPARE");
        mode=s && strcmp(s,"0");
        require(!mode || !strcmp(s,"1"),"invalid NANO_PREPARE (0|1)");
        both=getenv("NANO_PREPARE_AB")!=NULL;
        if(mode) fprintf(stderr,"prepare: on%s\n",both?", ABBA BAAB":"");
    }
    if(!mode) return;
    if(trial) fprintf(stderr,"prepare mode %u made %u used %u\n",n->on,n->made,n->used);
    n->made=n->used=0;
    unsigned i=trial++;
    n->on=!both || !i || (0x96u>>((i-1)&7)&1);
}
