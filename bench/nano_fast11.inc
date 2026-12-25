// CPU packer for col12_mv/col12_verify. src: n rows of k BF16 values.
// lo k*n bytes, hi k*n/2 bytes, base k*n/128 bytes, col k bytes.
// Returns the number of 128-weight tiles left in BF16.
static unsigned col12Pack(const uint16_t *src,unsigned k,unsigned n,uint8_t *lo,uint16_t *hi,uint8_t *base,uint8_t *col){
    require(k%256==0 && k && n,"col12 shape");
    unsigned tiles=k/128,fallback=0;
    double *mean=calloc(k,sizeof *mean);
    int *offset=calloc(k,sizeof *offset),*start=malloc((size_t)n*tiles*sizeof *start);
    int (*hist)[1024]=malloc(k*sizeof *hist);
    require(mean && offset && start && hist,"col12 memory");
#define EXPONENT(i,j) ((src[(size_t)(i)*k+(j)]>>7)&255)
    // Column means after removing row means, then move each column's window
    // of 16 exponents to cover the most rows given the current tile starts.
    for(unsigned pass=0;pass<3;pass++){
        double *next=calloc(k,sizeof *next);
        require(next!=NULL,"col12 memory");
        for(unsigned i=0;i<n;i++){
            double row=0;
            for(unsigned j=0;j<k;j++) row+=EXPONENT(i,j)-mean[j];
            row/=k;
            for(unsigned j=0;j<k;j++) next[j]+=(EXPONENT(i,j)-row)/n;
        }
        free(mean);mean=next;
    }
    for(unsigned j=0;j<k;j++) offset[j]=(int)lrint(mean[j]);
    for(unsigned pass=0;pass<4;pass++){
        memset(hist,0,k*sizeof *hist);
        for(unsigned i=0;i<n;i++) for(unsigned t=0;t<tiles;t++){
            int h[1024]={},sum=0,peak=-1,best=0;
            for(unsigned j=t*128;j<t*128+128;j++) h[EXPONENT(i,j)-offset[j]+512]++;
            for(int v=0;v<1024;v++){
                sum+=h[v];if(v>15) sum-=h[v-16];
                if(sum>=peak){peak=sum;best=v-15;}
            }
            best-=512;
            for(unsigned j=t*128;j<t*128+128;j++) hist[j][EXPONENT(i,j)-best+512]++;
        }
        for(unsigned j=0;j<k;j++){
            int sum=0,peak=-1,best=0;
            for(int v=0;v<1024;v++){
                sum+=hist[j][v];if(v>15) sum-=hist[j][v-16];
                if(sum>peak){peak=sum;best=v-15;}
            }
            offset[j]=best-512;
        }
    }
    unsigned char used[256]={};
    for(unsigned i=0;i<n;i++) for(unsigned t=0;t<tiles;t++){
        int low=9999,high=-9999;
        for(unsigned j=t*128;j<t*128+128;j++){
            int e=EXPONENT(i,j)-offset[j];
            low=MIN(low,e);high=MAX(high,e);
        }
        int raw=high-low>15;
        start[(size_t)i*tiles+t]=raw?INT_MAX:low;fallback+=raw;
        if(!raw) used[low&255]=1;
    }
    // Shift bases modulo 256 so that no packed tile lands on the 255 marker.
    unsigned hole=0;
    while(hole<256 && used[hole]) hole++;
    require(hole<256,"col12 needs a free base code");
    int shift=255-(int)hole;
    for(unsigned j=0;j<k;j++) col[j]=(uint8_t)(offset[j]-shift);
    for(unsigned i=0;i<n;i++) for(unsigned t=0;t<tiles;t++){
        size_t tile=(size_t)i*tiles+t;
        int low=start[tile],raw=low==INT_MAX;
        base[tile]=raw?255:(uint8_t)(low+shift);
        for(unsigned j=0;j<128;j+=4){
            unsigned codes=0;
            for(unsigned u=0;u<4;u++){
                size_t at=tile*128+j+u;
                unsigned v=src[at],e=(v>>7)&255,code=raw?0:e-offset[t*128+j+u]-low;
                lo[at]=(v&127)|((v>>8)&128);codes|=code<<(4*u);
                require(raw || (code<16 && ((base[tile]+col[t*128+j+u]+code)&255)==e),"col12 round trip");
            }
            hi[(tile*128+j)/4]=codes;
        }
    }
#undef EXPONENT
    free(mean);free(offset);free(start);free(hist);
    return fallback;
}
// Packer for esc12*: same lo plane as col12Pack; e=col[j]+code, codes 0..14,
// 15 marks an escape. No tile bases. Returns the number of ushort4 groups
// that read BF16.
static unsigned esc12Pack(const uint16_t *src,unsigned k,unsigned n,uint16_t *hi,uint8_t *col){
    unsigned (*hist)[256]=calloc(k,sizeof *hist),escapes=0;
    require(hist!=NULL && k%4==0,"esc12 memory");
    for(unsigned i=0;i<n;i++) for(unsigned j=0;j<k;j++) hist[j][(src[(size_t)i*k+j]>>7)&255]++;
    for(unsigned j=0;j<k;j++){
        unsigned sum=0,peak=0,best=0;
        for(unsigned e=0;e<256;e++){
            sum+=hist[j][e];if(e>14) sum-=hist[j][e-15];
            if(e>=14 && sum>peak){peak=sum;best=e-14;}
        }
        col[j]=best;
    }
    for(unsigned i=0;i<n;i++) for(unsigned j=0;j<k;j+=4){
        unsigned codes=0,miss=0;
        for(unsigned u=0;u<4;u++){
            unsigned code=((src[(size_t)i*k+j+u]>>7)&255)-col[j+u];
            if(code>14){code=15;miss=1;}
            codes|=code<<(4*u);
        }
        hi[((size_t)i*k+j)/4]=codes;escapes+=miss;
    }
    free(hist);
    return escapes;
}
