// Calibrated DFlash2 tree expansion (tree_expand replacement) for Nano.
// Append after src/metal/nano_draft.metal. Leaves target RNG (ctl[4..11]) and
// target sampler (tree_sample / tree_accept / nano_commit_ids) untouched.
//
// ctl[31] selects mode:
//   0: baseline tree_expand behavior (uncalibrated softmax(s))
//   1: Tail-OOB calibrated score (works at T=0 and T>0, no u conditioning)
//   2: Tail-OOB + Shifted-CDF + 0.50 prior mix (recommended; auto-falls back
//      to mode 1 at T<=0; 0/16 losses on NORM+RAW traces)
//   3: Tail-OOB + Shifted-CDF + 0.35 prior mix (more aggressive CDF weight)
kernel void tree_expand_opt(BR z, BR h, BR pred, BR succ, device const uint *top,
                            device uint2 *p, device uint *ctl,
#ifdef NANO_LEX_COMPARE
                            device const uint *lex,
#endif
                            LANE) {
    uint token[4] = {p[0].x}, dep[4] = {}, anc[4] = {}, start = p[0].y;
    float frontier[3] = {}, mass = 0.f;
    uint mode = ctl[31];
    float temp = as_type<float>(ctl[2]);
    float invT = temp > 0.f ? (1.f / max(temp, 0.25f)) : 1.f;
    float beta = 0.90f * invT;

    for (uint node = 1; node < 4; node++) {
        uint last = node - 1, t = dep[last], localID = top[t * 32 + l];
        uint id = localID;
#ifdef NANO_LEX_COMPARE
        id = lex[localID];
#endif
        float z0 = float(z[(t + 1) * 65536 + localID]);
        float s = z0;
        for (uint u = 0; u < 256; u++)
            s += float(h[(t + 1) * 256 + u]) * float(pred[token[last] * 256 + u]) * float(succ[id * 256 + u]);
#ifdef NANO_FRONTIER
        p[32 + last * 32 + l] = uint2(as_type<uint>(z0), as_type<uint>(s));
#endif
        if (mode == 0) {
            s -= simd_max(s);
            frontier[last] = mass + s - log(simd_sum(exp(s)));
        } else {
            // Depth-aware selector blend: depth 0 already saw the real anchor token
            // in DFlash2; depths 1..2 rely more heavily on the bilinear selector.
            float sc = z0 + (t == 0 ? 0.60f : 0.85f) * (s - z0);
            float smax = simd_max(sc);
            float smin = simd_min(sc);
            float ex = exp(beta * (sc - smax));
            // Tail integral proxy for the 262,112 tokens outside top-32.
            float oob_tail = 120.f * exp(beta * (smin - smax));
            float Z = simd_sum(ex) + oob_tail + 0.02f;
            float w = ex / Z;

            if (mode >= 2 && temp > 0.f) {
                // Ascending token-ID CDF interval + low-ID out-of-pool shift.
                float a = 0.f;
                FOR_UNROLL(ushort j = 0; j < 32; j++) {
                    uint key = simd_shuffle(id, j);
                    float v = simd_shuffle(w, j);
                    if (key < id) a += v;
                }
                a += 0.5f * (oob_tail / Z) * sqrt(float(id) * (1.f / 65536.f));
                float mid = clamp(a + 0.5f * w, 0.f, 1.f);
                float c = 0.45f + 0.10f * float(t);
                float slope = 1.702f * rsqrt(0.0009f + c * c * mid * (1.f - mid));
                uint draw = min(ctl[0] + t, 7u);
                float u_draw = as_type<float>(ctl[4 + draw]);
                float x1 = clamp((a - u_draw) * slope, -40.f, 40.f);
                float x2 = clamp((a + w - u_draw) * slope, -40.f, 40.f);
                float cdf_p = 1.f / (1.f + exp(x1)) - 1.f / (1.f + exp(x2));
                float mix = (mode == 2) ? 0.50f : 0.35f;
                float p_cal = (1.f - mix) * max(cdf_p, 0.f) + mix * w;
                float pin = simd_sum(p_cal);
                if (pin > 0.999f) p_cal *= 0.999f / pin;
                frontier[last] = mass + log(max(p_cal, 1.e-20f));
            } else {
                frontier[last] = mass + log(max(w, 1.e-20f));
            }
        }

        uint parent = last;
        for (uint j = 0; j < last; j++) if (frontier[j] > frontier[parent]) parent = j;
        mass = simd_max(frontier[parent]);
        uint pick = simd_min(frontier[parent] == mass ? parent * 32 + l : 96u);
        parent = min(pick / 32, last);
        if (l == pick % 32) frontier[parent] = -INFINITY;
        token[node] = top[dep[parent] * 32 + pick % 32];
#ifdef NANO_LEX_COMPARE
        token[node] = lex[token[node]];
#endif
        dep[node] = dep[parent] + 1;
        anc[node] = anc[parent] | (node << (2 * dep[node]));
        if (!l) {
            p[node] = uint2(token[node], start + node);
            p[16 + node] = uint2(parent, dep[node]);
            p[20 + node] = uint2(anc[node], 0);
            if (parent != last) ctl[27]++;
        }
    }
    if (!l) {
        p[16] = p[20] = uint2(0);
        p[MAX_BATCH] = uint2(4, 2);
        if (ctl[26]) ctl[29] = 1;
    }
}
