// CPU execution of nano_vhead8.metal on the emulator and the matmul2d model of
// nano_vhead_cpu.cpp: INT8 codes, integer products, rejection bound in FP64.
// argv: seed [gguf offset of output.weight]
#include "model.h"
#include "kernels.h"
#undef constexpr
#undef dot
enum { K=3072,N=256 };
static float value(ushort b){ return as_type<float>((uint)b<<16); }
int main(int argc,char **argv){
    stacks=(char *)mmap(NULL,1024*STACK,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
    rng^=(argc>1?atoi(argv[1]):1)*0x9e3779b97f4a7c15ULL;
    auto unit=[]{ return ((int)rnd(1<<20)-(1<<19))*0x1p-19f; };
    std::vector<ushort> w(N*K);
    int fd=argc>3?open(argv[2],O_RDONLY):-1;
    for(uint r=0;r<N;r++){
        if(argc>3){ CHECK(pread(fd,&w[r*K],K*2,strtoull(argv[3],0,10)+(size_t)rnd(262144)*K*2)==K*2,"read");continue; }
        for(uint k=0;k<K;k++){
            float a=.02f*(unit()+unit()+unit());
            switch(r%8){ case 1: if(k%509==3) a*=40;break;case 2: a=0;break;case 3: a=k&1?-.07f:.07f;break;case 4: a=-.07f;break;case 5: a*=0x1p-40f;break;case 6: if(k!=r) a=0;break; }
            w[r*K+k]=as_type<uint>(a)>>16;
        }
    }
    std::vector<schar> q(N*K+1,99),digits(8*K+1,99);std::vector<float2> bounds(N);std::vector<float> x(4*K),scale(5,-7),z((size_t)4*262144);
    auto none=[]{};double worst=0,wide=0;unsigned long long count=0;
    for(order=0;order<4;order+=3){
        dispatch(N*32,128,none,[&](const Ctx &a){ vhead8_pack((const bfloat4 *)w.data(),(char4 *)q.data(),bounds.data(),a.pos,a.l); });
        CHECK(q[N*K]==99,"codes overrun");
        for(uint r=0;r<N;r++){
            double n=0,d=0;float s=bounds[r].x;
            for(uint k=0;k<K;k++){ float v=value(w[r*K+k]);CHECK(q[r*K+k]==(int)rintf(v/s) && q[r*K+k]>=-127,"row %u weight %u",r,k);n+=(double)v*v;d+=pow(v-(double)s*q[r*K+k],2); }
            n=sqrt(n);d=sqrt(d);
            CHECK(bounds[r].y>=d+.00171*(n+d)+.0005*n,"row %u: bound %g, error %g",r,bounds[r].y,d);
            if(n && (argc>3 || r%8==0)) wide=fmax(wide,bounds[r].y/n);
        }
        for(int kind=0;kind<6;kind++){
            for(uint t=0;t<4;t++) for(uint k=0;k<K;k++){
                float v=value(w[(t*41+kind)%N*K+k]);
                x[t*K+k]=kind==0?unit():kind==1?(v>0?3.f:-3.f):kind==2?(k==77+t?500.f:unit()):kind==3?0:kind==4?v*20+unit()*.2f:unit()*0x1p30f;
            }
            dispatch(128,128,none,[&](const Ctx &a){ vhead8_quant((const float4 *)x.data(),(char4 *)digits.data(),scale.data(),a.pos,a.l); });
            CHECK(digits[8*K]==99 && scale[4]==-7,"quant overrun");
            std::fill(z.begin(),z.end(),-7);shuffleMul=(uint[]){1,37,101,255}[rnd(4)];
            dispatch(N,32,none,[&](const Ctx &a){ vhead8_four(q.data(),bounds.data(),digits.data(),scale.data(),z.data(),a.group,a.l); });
            for(uint t=0;t<4;t++){
                double n=0;for(uint k=0;k<K;k++) n+=(double)x[t*K+k]*x[t*K+k];n=sqrt(n);
                for(uint r=0;r<262144;r++){
                    float got=z[(size_t)t*262144+r];
                    if(r>=N){ CHECK(got==-7,"stray write");continue; }
                    double s=0;long hi=0,lo=0;
                    for(uint k=0;k<K;k++){ s+=(double)value(w[r*K+k])*x[t*K+k];hi+=q[r*K+k]*digits[t*K+k];lo+=q[r*K+k]*digits[(t+4)*K+k]; }
                    CHECK(got==((float)hi*128.f+(float)lo)*(bounds[r].x*scale[t]),"kind %d input %u row %u: matrix score",kind,t,r);
                    CHECK(fabs(got-s)<=n*bounds[r].y,"kind %d input %u row %u: %g vs %g, bound %g",kind,t,r,got,s,n*bounds[r].y);
                    if(n*bounds[r].y>0) worst=fmax(worst,fabs(got-s)/(n*bounds[r].y));
                    count++;
                }
            }
        }
    }
    printf("%s seed %s: %llu scores within the bound (closest %.3f), widest ordinary bound %.4f of |w|\n",argc>3?"real rows,":"synthetic,",argv[1],count,worst,wide);
}
