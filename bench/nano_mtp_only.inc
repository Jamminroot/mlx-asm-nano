// NANO_MTP_ONLY=1 (NANO_MTP_BENCH build, NANO_MTP_AB=1): online MTP without
// the DFlash2 checkpoint. Target, verifier, tree and MTP graphs are unchanged.
// draftPath stays non-null because it also enables the multi-row graphs.
static int mtpOnly;
static void initMtpOnly(void){
    if(!getenv("NANO_MTP_ONLY")) return;
    require(getenv("NANO_MTP_AB") && getenv("NANO_MTP_PATH") && getenv("NANO_TREE"),"NANO_MTP_ONLY needs NANO_MTP_AB, NANO_MTP_PATH and NANO_TREE");
    require(!getenv("NANO_PROBE") && !getenv("NANO_PREFETCH"),"NANO_MTP_ONLY excludes NANO_PROBE and NANO_PREFETCH");
    mtpOnly=1;
    // Empty path: compile the draft/tree shaders and keep the 4 GiB reserve.
    setenv("NANO_DFLASH","",1);
    static const char *const unused[]={"NANO_SHORT_HEAD","NANO_BODY8","NANO_MLP8","NANO_DF_FUSE","NANO_CHECK_FUSE","NANO_CTX8"};
    for(unsigned i=0;i<sizeof unused/sizeof *unused;i++) unsetenv(unused[i]);
}
// contextGraph and draftGraph stay empty. The tap ring keeps its real size and
// identity: target steps bind it, and the MTP gather replaces the commit step
// found by comparing with this buffer. It costs address space, not pages, when
// taps are skipped (bit 128). Only expandTree binds the other four, and only
// encodeProposals runs it, which proposalGraph() refuses here.
static void buildMtpOnlyDraft(void){
    taps=buf(BATCH*15360/2);
    proposals=buf(4);selector=buf(4);predBook=buf(4);succBook=buf(4);
}
