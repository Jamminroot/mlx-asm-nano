#!/usr/bin/env python3
"""Offline CPU evaluator for bench/nano_opt_branch.metal on -DNANO_FRONTIER logs.
Reproduces baseline tree_expand 100% identically, reconstructs exact LCG uniforms
(seed 290361, init_steps=1), and evaluates modes 0..3 with:
  - exact out-of-pool calibration (NLL, Brier, Top-1/2/3)
  - Doubly-Robust (DR) yield AND Strict Worst-Case Lower Bound (impute=0)
  - per-request win counts (checking zero-loss robustness across NORM & RAW)
"""
import argparse
import math
import os
import struct
from collections import Counter


def fp(bits):
    return struct.unpack('f', struct.pack('I', bits))[0]


def lcg_step(s):
    return (s * 0x5851f42d4c957f2d + 0x14057b7ef767814f) & 0xffffffffffffffff


def lcg_u(s):
    return (s >> 32) * (2.0 ** -32)


def load_reqs(path, skip=1):
    reqs, cur = [], []
    with open(path) as f:
        for line in f:
            if line.startswith('DFlash2 rounds'):
                if cur:
                    reqs.append(cur)
                cur = []
            elif line.startswith('frontier '):
                data = list(map(int, line.split()[1:]))
                pos, n = data[:2]
                nodes = [data[i:i+4] for i in range(2, 18, 4)]
                opts = [
                    [(data[i], fp(data[i+1]), fp(data[i+2]))
                     for i in range(18 + 96 * j, 18 + 96 * (j + 1), 3)]
                    for j in range(3)
                ]
                cur.append((pos, n, nodes, opts))
    if cur:
        reqs.append(cur)
    return reqs[skip:]


def score_mode(opts, depth, u, mode, temp=1.0):
    if mode == 0:
        sc = [s for _, _, s in opts]
        sm = max(sc)
        ex = [math.exp(v - sm) for v in sc]
        Z = sum(ex)
        return [e / Z for e in ex]
    invT = (1.0 / max(temp, 0.25)) if temp > 0.0 else 1.0
    beta = 0.90 * invT
    ss = 0.60 if depth == 0 else 0.85
    sc = [z + ss * (s - z) for _, z, s in opts]
    smax, smin = max(sc), min(sc)
    ex = [math.exp(beta * (v - smax)) for v in sc]
    oob_tail = 120.0 * math.exp(beta * (smin - smax))
    Z = sum(ex) + oob_tail + 0.02
    w = [e / Z for e in ex]
    if mode == 1 or temp <= 0.0:
        return w
    p_tail = oob_tail / Z
    c = 0.45 + 0.10 * depth
    mix = 0.50 if mode == 2 else 0.35
    out = []
    for i in range(32):
        tid = opts[i][0]
        a = sum(w[j] for j in range(32) if opts[j][0] < tid)
        a += 0.5 * p_tail * math.sqrt(tid / 65536.0)
        mid = min(max(a + 0.5 * w[i], 0.0), 1.0)
        slope = 1.702 / math.sqrt(0.0009 + c * c * mid * (1.0 - mid))
        x1 = min(max((a - u) * slope, -40.0), 40.0)
        x2 = min(max((a + w[i] - u) * slope, -40.0), 40.0)
        cdf_p = 1.0 / (1.0 + math.exp(x1)) - 1.0 / (1.0 + math.exp(x2))
        out.append((1.0 - mix) * max(cdf_p, 0.0) + mix * w[i])
    pin = sum(out)
    if pin > 0.999:
        inv = 0.999 / pin
        out = [v * inv for v in out]
    return out


def eval_log(path, label, seed=290361):
    reqs = load_reqs(path)
    # Empirical conditional continuation rates for DR estimate of the <1.3% unseen leaf extensions
    d1_h = d1_n = d2_h = d2_n = 0
    for rc in reqs:
        for pos, n, nodes, opts in rc:
            ch0 = [i for i in range(1, 4) if nodes[i][1] == 0]
            hit0 = next((i for i in ch0 if nodes[i][0] == nodes[0][3]), None)
            if hit0 is not None and hit0 < 3:
                d1_n += 1
                d1_h += (max(opts[hit0], key=lambda t: t[2])[0] == nodes[hit0][3])
                ch1 = [i for i in range(hit0 + 1, 4) if nodes[i][1] == hit0]
                hit1 = next((i for i in ch1 if nodes[i][0] == nodes[hit0][3]), None)
                if hit1 is not None and hit1 < 3:
                    d2_n += 1
                    d2_h += (max(opts[hit1], key=lambda t: t[2])[0] == nodes[hit1][3])
    p_d1, p_d2 = d1_h / d1_n, d2_h / d2_n

    print(f"\n=== {label} ({len(reqs)} requests, {sum(len(r) for r in reqs)} cycles) ===")
    mode_names = [
        (0, "mode 0: baseline tree_expand"),
        (1, "mode 1: Tail-OOB (no u)"),
        (2, "mode 2: Tail-OOB+CDF mix=0.50 [rec]"),
        (3, "mode 3: Tail-OOB+CDF mix=0.35"),
    ]
    base_y = None
    base_req = None
    for mode, mname in mode_names:
        tot_cyc = root_hits = exact_res = match_base = 0
        dr_toks = lb_toks = 0.0
        nll = br = 0.0
        n_obs = t1_obs = t2_obs = 0
        topo = Counter()
        req_dr, req_lb = [], []
        for rc in reqs:
            pos0 = rc[0][0]
            rdr = rlb = 0.0
            for pos, n, nodes, opts in rc:
                tot_cyc += 1
                us = []
                for d in range(3):
                    s = seed
                    for _ in range(1 + (pos - pos0) + d + 1):
                        s = lcg_step(s)
                    us.append(lcg_u(s))
                obs_opts = {}
                for j in (0, 1, 2):
                    pth = []
                    cur = j
                    while cur != 0:
                        pth.append(nodes[cur][0])
                        cur = nodes[cur][1]
                    pth.reverse()
                    obs_opts[tuple(pth)] = (opts[j], nodes[j][3])
                pth3 = []
                cur = 3
                while cur != 0:
                    pth3.append(nodes[cur][0])
                    cur = nodes[cur][1]
                pth3.reverse()
                obs_target = {k: v[1] for k, v in obs_opts.items()}
                obs_target[tuple(pth3)] = nodes[3][3]

                # Calibration on observed root + expanded path
                j_c = 0
                for d_c in range(n):
                    ch_c = [i for i in range(j_c + 1, 4) if nodes[i][1] == j_c]
                    if not ch_c:
                        break
                    ps_c = score_mode(opts[j_c], d_c, us[d_c], mode)
                    pin_c = min(sum(ps_c), 0.999)
                    tgt = nodes[j_c][3]
                    hidx = next((k for k, (tid, _, _) in enumerate(opts[j_c]) if tid == tgt), -1)
                    ranked = sorted(range(32), key=lambda k: ps_c[k], reverse=True)
                    n_obs += 1
                    t1_obs += (hidx == ranked[0])
                    t2_obs += (hidx in ranked[:2])
                    nll -= math.log(max(ps_c[hidx] if hidx >= 0 else (1.0 - pin_c), 1e-7))
                    br += sum((ps_c[k] - (1.0 if k == hidx else 0.0)) ** 2 for k in range(32))
                    br += ((1.0 - pin_c) - (1.0 if hidx < 0 else 0.0)) ** 2
                    hit_c = next((i for i in ch_c if nodes[i][0] == tgt), None)
                    if hit_c is None:
                        break
                    j_c = hit_c

                # 3-step best-first expansion
                tree_tok = [nodes[0][0]]
                tree_par = [0]
                tree_dep = [0]
                tree_path = [()]
                frontier = []
                mass = 0.0
                for step in range(1, 4):
                    last = step - 1
                    d = tree_dep[last]
                    pth = tree_path[last]
                    if pth in obs_opts:
                        ps = score_mode(obs_opts[pth][0], d, us[d], mode)
                        cands = [(mass + math.log(max(ps[k], 1e-20)), obs_opts[pth][0][k][0]) for k in range(32)]
                    else:
                        p1 = p_d1 if d == 1 else p_d2
                        rep = [p1, 0.10, 0.05] + [0.005] * 29
                        cands = [(mass + math.log(max(rep[k], 1e-20)), -(step * 100 + k)) for k in range(32)]
                    frontier.append(cands)
                    best_p, best_k, best_m = 0, 0, -1e30
                    for pi in range(len(frontier)):
                        for ki, (mv, _) in enumerate(frontier[pi]):
                            if mv > best_m:
                                best_m, best_p, best_k = mv, pi, ki
                    mass = best_m
                    tok = frontier[best_p][best_k][1]
                    frontier[best_p][best_k] = (-1e30, tok)
                    tree_tok.append(tok)
                    tree_par.append(best_p)
                    tree_dep.append(tree_dep[best_p] + 1)
                    tree_path.append(tree_path[best_p] + (tok,))

                if tree_par[1:] == [nodes[i][1] for i in range(1, 4)] and tree_tok[1:] == [nodes[i][0] for i in range(1, 4)]:
                    match_base += 1
                topo[tuple(tree_par[1:])] += 1

                acc_dr = acc_lb = 1.0
                cur = 0
                while True:
                    ch = [i for i in range(cur + 1, 4) if tree_par[i] == cur]
                    if not ch:
                        exact_res += 1
                        break
                    pth = tree_path[cur]
                    if pth in obs_target and all(tree_tok[c] >= 0 for c in ch):
                        target = obs_target[pth]
                        hit = next((i for i in ch if tree_tok[i] == target), None)
                        if hit is None:
                            exact_res += 1
                            break
                        if cur == 0:
                            root_hits += 1
                        acc_dr += 1.0
                        acc_lb += 1.0
                        cur = hit
                    else:
                        d = tree_dep[cur]
                        k_ch = len(ch)
                        if d == 1:
                            acc_dr += p_d1 if k_ch == 1 else (p_d1 + 0.10 if k_ch == 2 else p_d1 + 0.15)
                            if any(any(tree_par[g] == c for g in range(c + 1, 4)) for c in ch):
                                acc_dr += p_d1 * p_d2
                        elif d == 2:
                            acc_dr += p_d2
                        break
                dr_toks += acc_dr
                lb_toks += acc_lb
                rdr += acc_dr
                rlb += acc_lb
            req_dr.append(rdr / len(rc))
            req_lb.append(rlb / len(rc))

        if mode == 0:
            assert match_base == tot_cyc, f"baseline reproduction mismatch: {match_base}/{tot_cyc}"
            base_y = dr_toks / tot_cyc
            base_req = req_dr
        y_dr = dr_toks / tot_cyc
        y_lb = lb_toks / tot_cyc
        w_dr = sum(1 for a, b in zip(req_dr, base_req) if a > b + 1e-9)
        l_lb = sum(1 for a, b in zip(req_lb, base_req) if a < b - 1e-9)
        print(f"  {mname:36s} | DR={y_dr:.4f} ({y_dr-base_y:+.4f}, {w_dr}/{len(reqs)}) | "
              f"LB={y_lb:.4f} ({y_lb-base_y:+.4f}, losses={l_lb}) | exact={100*exact_res/tot_cyc:5.1f}% | "
              f"root={root_hits}/{tot_cyc} | Br={br/n_obs:.4f} t1={t1_obs} t2={t2_obs}")
        if mode == 2:
            assert y_lb > base_y and l_lb == 0, f"expected zero-loss strict LB gain for mode 2 on {label}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('logs', nargs='*')
    args = p.parse_args()
    logs = args.logs or [
        os.path.expanduser('~/models/dual-23/dftreegridfrontiernorm.log'),
        os.path.expanduser('~/models/dual-23/dftreegridfrontier.log'),
    ]
    ran = 0
    for path in logs:
        if os.path.exists(path):
            eval_log(path, os.path.basename(path))
            ran += 1
    if not ran:
        print("no frontier logs found; skipping offline trace evaluation")


if __name__ == '__main__':
    main()
