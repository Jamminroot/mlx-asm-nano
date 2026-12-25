// One lane owns both halves of an MX block. Rows have 24 or 128 blocks.
template<int NB, int NR, bool paired=false>
inline void nano_experts(device const block_mxfp4 *w, device const float4 *x,
                         device float *out, ushort lane, bool activate,
                         device const float4 *x2=nullptr,device float *out2=nullptr) {
    float sums[NR] = {},other[NR]={};
    for (uint b = lane; b < NB; b += 32) {
        FOR_UNROLL (int row = 0; row < NR; ++row) {
            device const block_mxfp4 &blk = w[row * NB + b];
            float partial = 0,second=0;
            FOR_UNROLL (int j = 0; j < 4; ++j) {
                // MXFP4 has byte alignment, including when the row starts aligned.
                device const uchar *p = blk.qs + j * 4;
                uint bits = as_type<uint>(uchar4(p[0], p[1], p[2], p[3]));
                partial += dot(x[b * 8 + j], e2m1_lo4(bits)) +
                           dot(x[b * 8 + j + 4], e2m1_hi4(bits));
                if(paired) second+=dot(x2[b*8+j],e2m1_lo4(bits))+dot(x2[b*8+j+4],e2m1_hi4(bits));
            }
            sums[row] += partial * (e8m0_to_fp32(blk.e) * 16384.0f);
            if(paired) other[row]+=second*(e8m0_to_fp32(blk.e)*16384.f);
        }
    }
    FOR_UNROLL (int row = 0; row < NR; ++row) {
        float v = simd_sum(sums[row]);
        if(paired){
            float v2=simd_sum(other[row]);
            if(!lane){
                v2=max(0.f,tanh(v2*.0625f)*16.f);
                out2[row]=v2*v2;
            }
        }
        if (lane == 0) {
            if (activate) {
                v = max(0.0f, tanh(v * 0.0625f) * 16.0f);
                v *= v;
            }
            out[row] = v;
        }
    }
}
