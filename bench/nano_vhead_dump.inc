// Diagnostic build only (nano_vhead.sh dump): save what the four-row output
// head really sees. One record per STEP verified cycles: hidden[4][3072],
// cut[8] = {norm, threshold} x 4, {temperature, log min_p}, kept logits x 4.
// Called by nano_tree_run after every command of the cycle has completed.
void vhead_dump(void);
void vhead_dump(void){
    static FILE *f;
    static unsigned cycle;
    const char *path=getenv("NANO_VHEAD_DUMP");
    if(!path || !screenActive || cycle++%8) return;
    if(!f) require((f=fopen(path,"wb"))!=NULL,"vhead dump");
    Ref cut=screen4.steps[screen4.n-2].args[0];
    unsigned kept[4]={};
    const unsigned *z=logits.b.contents;
    for(unsigned t=0;t<4;t++) for(unsigned i=0;i<262144;i++) kept[t]+=z[t*262144+i]!=0xff800000u;
    require(fwrite((char *)hidden.b.contents+hidden.off,4,4*3072,f)==4*3072 && fwrite(cut.b.contents,4,8,f)==8 &&
            fwrite(margin.b.contents,4,2,f)==2 && fwrite(kept,4,4,f)==4 && !fflush(f),"vhead dump");
}
