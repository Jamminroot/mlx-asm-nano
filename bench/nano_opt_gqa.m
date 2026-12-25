// Build with $(make -s nano-asm-sources) from repo root. Synthetic inputs.
#define NANO_GQA_COMPARE
#define main workerMain
#include "../src/metal/nano.m"
#undef main
int main(void){
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        queue=[gpu newCommandQueue];
        compile(1);
        id<MTLComputePipelineState> ps[]={pipelineFor(@"df_attn"),pipelineFor(@"df_gqa3")};
        Ref q=buf(16*1536),kv=buf((8192+16)*1024),out[]={buf(16*1536),buf(16*1536)};
        uint32_t seed=3837;
        for(Buffer b in @[q.b,kv.b]){
            uint16_t *v=b.contents;
            for(size_t i=0;i<b.length/2;i++){
                seed=seed*1664525+1013904223;
                v[i]=((seed>>16)&0x807f)|((121+seed%8)<<7);
            }
        }
        unsigned lengths[]={0,1,127,513,2047,4095,4096,4097,6143,8191};
        for(unsigned t=0;t<sizeof(lengths)/sizeof(*lengths);t++) for(unsigned last=0;last<2;last++){
            unsigned rows=last?4:16,p[]={0,lengths[t]},cfg[]={0,last?4:0};
            double us[2]={};
            for(unsigned run=0;run<12;run++){
                unsigned m=run%4==1||run%4==2;
                id<MTLCommandBuffer> cmd=[queue commandBuffer];
                id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
                [enc setComputePipelineState:ps[m]];
                [enc setBuffer:q.b offset:0 atIndex:0];
                [enc setBuffer:kv.b offset:0 atIndex:1];
                [enc setBuffer:out[m].b offset:0 atIndex:2];
                [enc setBytes:p length:sizeof(p) atIndex:3];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(m?8:24,rows,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];checkCompleted(cmd);
                if(run>=4) us[m]+=(cmd.GPUEndTime-cmd.GPUStartTime)*250000;
            }
            require(!memcmp(out[0].b.contents,out[1].b.contents,rows*3072*2),"GQA output mismatch");
            printf("%u positions, %u queries: %.1f vs %.1f us exact\n",p[1],rows,us[0],us[1]);
        }
    }
    return 0;
}
