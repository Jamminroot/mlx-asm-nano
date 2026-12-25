// Per-request switch and counters of NANO_YIELD, called by nano_serve.S and
// by the Objective-C request loop. Include after the row and host contexts.
#ifdef NANO_NATIVE_MTP
static void fast43Select(unsigned);
#endif
void yieldSelect(unsigned rows){
    (void)rows;
    longSelect();
#ifdef NANO_NATIVE_MTP
    prepareSelect();
    fast43Select(rows);
#endif
    // Only the batched 957 loop encodes these shapes; NAS1 always runs it.
    int fork=mtpMode==5;
#ifdef NANO_NATIVE_MTP
    require(!yieldMask || fork,"NANO_YIELD needs MTP 957");
#endif
    require(!yieldMask || !fork || (mtpBatch && !mtpAudit.b),"NANO_YIELD needs batched sync without audit");
    yieldActive=yieldMask && fork;
    if(yieldAB && yieldMask){
        unsigned n=yieldTrial++;
        yieldActive=fork && (!n || (0x96u>>((n-1)&7)&1)); // the warm request compiles nothing, but runs all kernels
    }
    // Without the new shapes this is outcome 2 of the original fork.
    static unsigned plain=2;
    yieldOutcome=!yieldLog?NULL:yieldActive?yieldWords+9:&plain;
    memset(nano_yield_counts,0,sizeof nano_yield_counts);
#ifdef NANO_NATIVE_MTP
    yieldBind();
#endif
}
void yieldReport(void){
    if(!yieldLog) return;
    static const char *const names[]={"lost2","wide","fork","kept","deep","lost3"};
    unsigned rounds=0,tokens=0;
    for(unsigned j=0;j<6;j++) for(unsigned n=0;n<5;n++){rounds+=nano_yield_counts[j][n];tokens+=n*nano_yield_counts[j][n];}
    fprintf(stderr,"yield mode %u rounds %u accepted %u",yieldActive?yieldMask:0,rounds,tokens);
    for(unsigned j=0;j<6;j++) fprintf(stderr," %s %u/%u/%u/%u",names[j],nano_yield_counts[j][1],nano_yield_counts[j][2],
                                      nano_yield_counts[j][3],nano_yield_counts[j][4]);
    fputc('\n',stderr);
}
