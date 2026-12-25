// Metal counterpart of the dense block-40 Core ML probe. No full worker.
#define main nano_main
#include "../src/metal/nano.m"
#undef main
static int puCmp(const void *a,const void *b){
    double x=*(const double *)a,y=*(const double *)b;
    return (x>y)-(x<y);
}
int main(int argc,char **argv){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        require(gpu && argc==2 && !gguf_open(&file,argv[1]),"Preview GGUF");
        compile(1);
        queue=[gpu newCommandQueue];
        params=buf(2*BATCH+2);
        ((unsigned *)params.b.contents)[2*BATCH]=1;
        layer=40;
        static Graph g;
        Ref a=buf(6144),base=buf(3072),x=buf(3072),r=buf(3072),out=buf(3072);
        Ref q=buf(4096),k=buf(256),v=buf(256),latent=buf(768),res=buf(3072);
        Ref extra=buf(3072),ff=buf(4096),prob=buf(512),zero=buf(3072);
        for(unsigned i=0;i<6144;i++) ((float *)a.b.contents)[i]=checkValue();
#define PU_MV(key,src,dst,h,n) mtpMV(&g,weight(key,30,h,n,1),src,dst,h,n)
#define PU(name,n,t,...) push(&g,@#name,n,t,(Ref[]){__VA_ARGS__},sizeof((Ref[]){__VA_ARGS__})/sizeof(Ref))
        PU_MV("nextn.eh_proj",a,base,6144,3072);
        PU(mtp_norm,256,256,base,W("attn_norm",3072),x);
        PU_MV("attn_q",x,q,3072,4096);
        PU_MV("attn_k",x,k,3072,256);
        PU_MV("attn_v",x,v,3072,256);
        PU(mtp_norm,256,256,base,W("ffn_pre_exp_norm",3072),r);
        PU(router,512*32,128,weight("ffn_gate_inp",0,3072,512,1),r,prob);
        PU_MV("ffn_latent_down",r,latent,3072,768);
        // Stand-ins for attention and routed output, for timings only.
        PU_MV("attn_output",q,out,4096,3072);
        PU(mtp_add,3072,256,base,out,zero,res);
        PU(mtp_norm,256,256,res,W("ffn_norm",3072),x);
        PU_MV("ffn_latent_up",latent,extra,768,3072);
        PU_MV("ffn_up_shexp",x,ff,3072,4096);
        PU(activate,4096,256,ff);
        PU_MV("ffn_down_shexp",ff,out,4096,3072);
        PU(mtp_add,3072,256,res,out,extra,base);
        PU(mtp_norm,256,256,base,W("nextn.shared_head_norm",3072),x);
        double us[201],wall[201];
        for(int i=-30;i<201;i++) @autoreleasepool {
            double begin=NSProcessInfo.processInfo.systemUptime;
            id<MTLCommandBuffer> cmd=encodeGraph(&g,g.n,0,1,0);
            [cmd commit];[cmd waitUntilCompleted];
            require(cmd.status==MTLCommandBufferStatusCompleted,"Metal failure");
            if(i>=0){
                wall[i]=(NSProcessInfo.processInfo.systemUptime-begin)*1e6;
                us[i]=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6;
            }
        }
        double norm=0;
        for(unsigned i=0;i<3072;i++){
            float f=((float *)x.b.contents)[i];
            norm+=f*f;
        }
        require(norm>0 && isfinite(norm),"bad output");
        qsort(us,201,sizeof(double),puCmp);
        qsort(wall,201,sizeof(double),puCmp);
        printf("dense MTP GPU p50/p95 %.1f/%.1f us; wall %.1f/%.1f us\n",us[100],us[190],wall[100],wall[190]);
    }
}
