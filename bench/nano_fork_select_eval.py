#!/usr/bin/env python3
"""Offline analyzer for MTP 957 acceptance losses and fork_trace evaluation.

Subcommands:
  logs [dir]    Quantify MTP 957 acceptance losses on real logs in ~/models/dual-23
  trace <file>  Evaluate counterfactual 3rd-node policies (modes 0/1/2/3 + oracle +
                beta sweep + confidence calibration) on a NANO_FORK_TRACE=1 log.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys


RE_DFLASH = re.compile(
    r"^DFlash2 rounds (\d+) copied (\d+) accepted (\d+) tokens/cycle ([0-9.]+)$"
)
RE_TREE = re.compile(r"^tree rounds (\d+) branches (\d+) side hits (\d+)$")
RE_PATH = re.compile(r"^mtp_path (\d+) (\d+) (\d+) (\d+) (\d+)$", re.M)
RE_RANK = re.compile(r"^mtp_rank bf_second (\d+) int8_second (\d+) high_seen (\d+)$")
RE_MTP = re.compile(
    r"^mtp roots (\d+) df (\d+) top1 (\d+) both (\d+) top3 (\d+) top32 (\d+) "
    r"high_hits (\d+) body_ms ([0-9.]+) head_ms ([0-9.]+)$"
)
RE_HEADS = re.compile(
    r"^mtp_heads roots (\d+) bf_prefix (\d+) int8 (\d+) hybrid (\d+) agree (\d+) "
    r"int8_ms ([0-9.]+) int6_ms ([0-9.]+)$"
)
RE_CHAIN = re.compile(
    r"^mtp_chain roots (\d+) d1 (\d+) d2 (\d+) d3 (\d+) cycles (\d+) tokens (\d+) "
    r"one (\d+) two (\d+) three (\d+) four (\d+) tail (\d+)$"
)


def parse_online_pairs(path: Path) -> list[dict]:
    lines = path.read_text(errors="ignore").splitlines()
    out = []
    i = 0
    while i < len(lines):
        m1 = RE_DFLASH.match(lines[i])
        if m1 and i + 1 < len(lines):
            m2 = RE_TREE.match(lines[i + 1])
            if m2:
                out.append(
                    {
                        "rounds": int(m1[1]),
                        "copied": int(m1[2]),
                        "accepted": int(m1[3]),
                        "tpc": float(m1[4]),
                        "t_rounds": int(m2[1]),
                        "branches": int(m2[2]),
                        "side": int(m2[3]),
                    }
                )
                i += 2
                continue
        i += 1
    return out


def cmd_logs(log_dir: Path) -> int:
    print(f"=== MTP 957 Acceptance Loss Analysis ({log_dir}) ===")

    # 1. Offline rank breakdown
    rank_path = log_dir / "dftreegridmtpbenchrank.log"
    if rank_path.exists():
        lines = rank_path.read_text().splitlines()
        rows = []
        for i, ln in enumerate(lines):
            m1 = RE_RANK.match(ln)
            if m1 and i + 2 < len(lines):
                m2 = RE_MTP.match(lines[i + 1])
                m3 = RE_HEADS.match(lines[i + 2])
                if m2 and m3:
                    rows.append(
                        (
                            int(m2[1]), int(m2[3]), int(m2[5]), int(m2[6]), int(m2[7]),
                            int(m1[1]), int(m1[2]), int(m1[3]), int(m3[3]),
                        )
                    )
        rr = rows[1:]  # skip warmup
        roots, bf1, top3, top32, hi, bf2, i8_2, hi_seen, i8_1 = [
            sum(r[k] for r in rr) for k in range(9)
        ]
        print(f"\n[1] Offline MTP-1 rank ({rank_path.name}, {len(rr)} tasks, {roots} roots):")
        print(f"  BF16 top1={bf1} ({100*bf1/roots:.2f}%), second={bf2} ({100*bf2/roots:.2f}%), "
              f"rank3={top3-bf1-bf2} ({100*(top3-bf1-bf2)/roots:.2f}%), top32={top32} ({100*top32/roots:.2f}%)")
        print(f"  INT8 top1={i8_1} ({100*i8_1/roots:.2f}%), second={i8_2} ({100*i8_2/roots:.2f}%), "
              f"short-head top1 loss={bf1-i8_1} ({100*(bf1-i8_1)/roots:.2f}%), "
              f"high_hits(>=65536)={hi} ({100*hi/roots:.2f}%, seen={hi_seen})")

    # 2. Offline chain breakdown
    chain_path = log_dir / "dftreegridmtpbenchchain.log"
    if chain_path.exists():
        crows = [
            [int(m[k]) for k in range(1, 12)]
            for ln in chain_path.read_text().splitlines()
            if (m := RE_CHAIN.match(ln))
        ]
        cr = crows[1:]  # skip warmup
        roots, d1, d2, d3, cyc, tok, one, two, three, four, tail = [
            sum(r[k] for r in cr) for k in range(11)
        ]
        print(f"\n[2] Offline MTP-1/2/3 chain ({chain_path.name}, {len(cr)} tasks, {roots} roots):")
        print(f"  d1={d1} ({100*d1/roots:.2f}%), d2={d2} ({100*d2/roots:.2f}%, cond={100*d2/d1:.2f}%), "
              f"d3={d3} ({100*d3/roots:.2f}%, cond={100*d3/d2:.2f}%)")
        print(f"  step-2 conditional ratio P(c0|s0)/P(s0) = {(d2/d1)/(d1/roots):.3f}")

    # 3. Exact 4-way fork decomposition from dftreemtpparity.log
    par_path = log_dir / "dftreemtpparity.log"
    if par_path.exists():
        txt = par_path.read_text()
        paths = [tuple(int(m[k]) for k in range(1, 6)) for m in RE_PATH.finditer(txt)]
        recs = parse_online_pairs(par_path)
        tr = sum(r["t_rounds"] for r in recs)
        sh = sum(r["side"] for r in recs)
        if paths and len(paths) == tr and all(p[4] <= 3 for p in paths):
            c1 = sum(1 for p in paths if p[4] == 1)
            c2 = sum(1 for p in paths if p[4] == 2)
            c3 = sum(1 for p in paths if p[4] == 3)
            s0_only = c2 - sh
            s0_tot = s0_only + c3
            print(f"\n[3] Exact 4-way fork outcome decomposition ({par_path.name}, {tr} rounds):")
            print(f"  root miss (0 hits)    : {c1:4d} ({100*c1/tr:5.2f}%)")
            print(f"  s1 side hit (root->s1): {sh:4d} ({100*sh/tr:5.2f}%)")
            print(f"  s0 hit, c0 miss       : {s0_only:4d} ({100*s0_only/tr:5.2f}%)  <-- c1 opportunity (0 extra MTP passes)")
            print(f"  s0 + c0 hit           : {c3:4d} ({100*c3/tr:5.2f}%)")
            print(f"  P(s0)={100*s0_tot/tr:.2f}%, P(c0|s0)={100*c3/s0_tot:.2f}%, learned tok/cyc={(c1+2*c2+3*c3)/tr:.4f}")

    # 4. Online 957 suites
    print("\n[4] Online MTP 957 side-hit rate across 5 suites:")
    suites = [
        ("forknative1.log", lambda r: r[1:]),
        ("fork37soak.log", lambda r: r),
        ("dftreegridmtpbenchlongab.log", lambda r: [x for x in r[1:] if x["t_rounds"] > 100]),
        ("dftreegridmtpbenchholdoutlinear.log", lambda r: [x for x in r[1:] if x["t_rounds"] > 100]),
        ("dftreegridmtpbenchfreshgqa.log", lambda r: [x for x in r[1:] if x["t_rounds"] > 100]),
    ]
    g_tr = g_sh = 0
    for fn, flt in suites:
        p = log_dir / fn
        if not p.exists():
            continue
        arr = flt(parse_online_pairs(p))
        if not arr:
            continue
        tr = sum(x["t_rounds"] for x in arr)
        sh = sum(x["side"] for x in arr)
        lo = min(100 * x["side"] / x["t_rounds"] for x in arr)
        hi = max(100 * x["side"] / x["t_rounds"] for x in arr)
        print(f"  {fn:36s}: n={len(arr):2d} rounds={tr:5d} side={sh:4d} ({100*sh/tr:5.2f}%, range {lo:4.1f}-{hi:4.1f}%)")
        g_tr += tr
        g_sh += sh
    if g_tr:
        print(f"  TOTAL: {g_tr} tree rounds, side_hits={g_sh} ({100*g_sh/g_tr:.2f}%), wasted_node3={100*(1-g_sh/g_tr):.2f}%")
    return 0


def eff_temp(temp: float) -> float:
    return max(temp, 0.85)


def tail_cut(temp: float, log_min_p: float) -> float:
    return max(log_min_p, -8.0) if (temp > 0.0 and math.isfinite(log_min_p)) else -8.0


def band_score(cdf: float, p: float, u: float, var: float) -> float:
    a = cdf - u
    b = a + p
    band = 0.5 * max(0.0, b / math.sqrt(b * b + var) - a / math.sqrt(a * a + var))
    return 0.85 * band + 0.15 * p


def prob_from_logit(z: float, m1: float, Z: float, inv_t: float, cut: float) -> float:
    if not math.isfinite(m1):
        return 0.0
    d = (z - m1) * inv_t
    return math.exp(d) / Z if d >= cut else 0.0


def parse_trace(path: Path) -> list[dict]:
    rows = []
    for ln in path.read_text().splitlines():
        if not ln.startswith("fork_trace "):
            continue
        toks = ln.split()
        if len(toks) != 35:
            raise ValueError(f"expected 35 fields in fork_trace, got {len(toks)}")
        rows.append(
            {
                "pos": int(toks[1]),
                "temp": float(toks[2]),
                "logMinP": float(toks[3]),
                "ctl0": int(toks[4]),
                "t0": int(toks[5]),
                "t1": int(toks[6]),
                "t2": int(toks[7]),
                "t3": int(toks[8]),
                "node3": int(toks[9]),
                "parent3": int(toks[10]),
                "s0": int(toks[11]), "z1_0": float(toks[12]),
                "s1": int(toks[13]), "z1_1": float(toks[14]),
                "s2": int(toks[15]), "z1_2": float(toks[16]),
                "s_u": int(toks[17]), "z1_u": float(toks[18]),
                "Z1": float(toks[19]),
                "cdf1_0": float(toks[20]), "cdf1_1": float(toks[21]), "cdf1_u": float(toks[22]),
                "u0": float(toks[23]),
                "c0": int(toks[24]), "z2_0": float(toks[25]),
                "c1": int(toks[26]), "z2_1": float(toks[27]),
                "c_u": int(toks[28]), "z2_u": float(toks[29]),
                "Z2": float(toks[30]),
                "cdf2_0": float(toks[31]), "cdf2_1": float(toks[32]), "cdf2_u": float(toks[33]),
                "u1": float(toks[34]),
            }
        )
    return rows


def eval_policy(rows: list[dict], mode: int, beta_override: float | None = None) -> tuple[int, int, int, int]:
    # Returns (extra_hits, d1_hits, d2_hits, d2_switches)
    extra = d1_h = d2_h = d2_sw = 0
    for r in rows:
        inv_t = 1.0 / eff_temp(r["temp"])
        cut = tail_cut(r["temp"], r["logMinP"])
        p1_0 = 1.0 / max(r["Z1"], 1.0)
        p1_1 = prob_from_logit(r["z1_1"], r["z1_0"], max(r["Z1"], 1.0), inv_t, cut)
        p1_u = prob_from_logit(r["z1_u"], r["z1_0"], max(r["Z1"], 1.0), inv_t, cut)
        p2_1 = prob_from_logit(r["z2_1"], r["z2_0"], max(r["Z2"], 1.0), inv_t, cut)
        p2_u = prob_from_logit(r["z2_u"], r["z2_0"], max(r["Z2"], 1.0), inv_t, cut)

        node3, parent3 = r["s1"], 0
        if mode in (1, 2) or (mode == 3 and r["temp"] <= 0.0):
            beta = beta_override if beta_override is not None else (0.65 if mode == 2 else 0.85)
            if beta * p1_0 * p2_1 > p1_1:
                node3, parent3 = r["c1"], 1
        elif mode == 3:
            q1_0 = band_score(r["cdf1_0"], p1_0, r["u0"], 0.015)
            q1_1 = band_score(r["cdf1_1"], p1_1, r["u0"], 0.015)
            d1_alt, sc1 = r["s1"], q1_1
            if r["s_u"] != r["s0"] and r["s_u"] != r["s1"]:
                q1_u = band_score(r["cdf1_u"], p1_u, r["u0"], 0.015)
                if q1_u > sc1:
                    d1_alt, sc1 = r["s_u"], q1_u
            q2_1 = band_score(r["cdf2_1"], p2_1, r["u1"], 0.025)
            d2_alt, sc2 = r["c1"], q2_1
            if r["c_u"] != r["c0"] and r["c_u"] != r["c1"]:
                q2_u = band_score(r["cdf2_u"], p2_u, r["u1"], 0.025)
                if q2_u > sc2:
                    d2_alt, sc2 = r["c_u"], q2_u
            beta = beta_override if beta_override is not None else 0.85
            if beta * q1_0 * sc2 > sc1:
                node3, parent3 = d2_alt, 1
            else:
                node3, parent3 = d1_alt, 0

        if parent3 == 1:
            d2_sw += 1
            if r["t0"] == r["s0"] and r["t1"] != r["c0"] and r["t1"] == node3:
                extra += 1
                d2_h += 1
        else:
            if r["t0"] != r["s0"] and r["t0"] == node3:
                extra += 1
                d1_h += 1
    return extra, d1_h, d2_h, d2_sw


def cmd_trace(trace_path: Path) -> int:
    rows = parse_trace(trace_path)
    if not rows:
        print(f"no fork_trace lines found in {trace_path}", file=sys.stderr)
        return 1
    n = len(rows)
    s0_h = sum(1 for r in rows if r["t0"] == r["s0"])
    c0_h = sum(1 for r in rows if r["t0"] == r["s0"] and r["t1"] == r["c0"])
    s1_h = sum(1 for r in rows if r["t0"] == r["s1"] and r["t0"] != r["s0"])
    s2_h = sum(1 for r in rows if r["t0"] == r["s2"] and r["t0"] != r["s0"])
    su_h = sum(1 for r in rows if r["t0"] == r["s_u"] and r["t0"] != r["s0"])
    c1_h = sum(1 for r in rows if r["t0"] == r["s0"] and r["t1"] == r["c1"] and r["t1"] != r["c0"])
    cu_h = sum(1 for r in rows if r["t0"] == r["s0"] and r["t1"] == r["c_u"] and r["t1"] != r["c0"])
    oracle_h = sum(
        1
        for r in rows
        if (r["t0"] != r["s0"] and r["t0"] in (r["s1"], r["s2"], r["s_u"]))
        or (r["t0"] == r["s0"] and r["t1"] != r["c0"] and r["t1"] in (r["c1"], r["c_u"]))
    )

    base_spine = n + s0_h + c0_h  # 1 target + s0 + c0
    print(f"=== fork_trace Counterfactual Evaluation ({trace_path.name}, {n} cycles) ===")
    print(f"  Spine: s0={s0_h} ({100*s0_h/n:.2f}%), c0|s0={c0_h} ({100*c0_h/n:.2f}%, cond={100*c0_h/max(s0_h,1):.2f}%)")
    print(f"  Individual Node-3 candidates (unconditional hit rate):")
    print(f"    s1 (d1 rank-2) : {s1_h:4d} ({100*s1_h/n:5.2f}%)  [baseline 957]")
    print(f"    c1 (d2 rank-2) : {c1_h:4d} ({100*c1_h/n:5.2f}%)  [always depth-2 sibling]")
    print(f"    s2 (d1 rank-3) : {s2_h:4d} ({100*s2_h/n:5.2f}%)")
    print(f"    s_u (d1 u-CDF) : {su_h:4d} ({100*su_h/n:5.2f}%)")
    print(f"    c_u (d2 u-CDF) : {cu_h:4d} ({100*cu_h/n:5.2f}%)")
    print(f"    Oracle ceiling : {oracle_h:4d} ({100*oracle_h/n:5.2f}%)  -> max tok/cyc={(base_spine+oracle_h)/n:.4f}")

    print("\n  Exact counterfactual policy comparison:")
    base_ex = s1_h
    for mode, label in [
        (0, "mode 0: baseline 957 (always s1)"),
        (1, "mode 1: prob c1 vs s1 (beta=0.85)"),
        (2, "mode 2: prob c1 vs s1 (beta=0.65)"),
        (3, "mode 3: draw CDF-band {s1,su} vs {c1,cu}"),
    ]:
        ex, d1h, d2h, d2sw = eval_policy(rows, mode)
        tpc = (base_spine + ex) / n
        delta = (ex - base_ex) / n
        print(f"    {label:42s}: hits={ex:4d} (d1={d1h:3d}, d2={d2h:3d}, sw={d2sw:4d})  "
              f"tok/cyc={tpc:.4f} ({delta:+.4f})")

    print("\n  Beta sweep for mode 1 (prob c1 vs s1):")
    for b in (0.4, 0.55, 0.70, 0.85, 1.00, 1.20):
        ex, d1h, d2h, d2sw = eval_policy(rows, 1, b)
        print(f"    beta={b:4.2f}: hits={ex:4d} (d1={d1h:3d}, d2={d2h:3d}, sw={d2sw:4d})  delta={(ex-base_ex)/n:+.4f}")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in ("logs", "trace"):
        print("usage: nano_fork_select_eval.py [logs [dir] | trace <file>]", file=sys.stderr)
        return 2
    if argv[1] == "logs":
        d = Path(argv[2]) if len(argv) > 2 else (Path.home() / "models/dual-23")
        return cmd_logs(d)
    if len(argv) < 3:
        print("missing trace file path", file=sys.stderr)
        return 2
    return cmd_trace(Path(argv[2]))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
