#!/usr/bin/env python3
"""Summarize online and offline MTP benchmark logs from bench.py.

Usage:
    python3 bench/nano_mtp_report.py <log> <mode1> [mode2 ...]

Reconstructs the bench.py schedule:
  - records[0] is warmup (skipped from totals, still validated)
  - remaining records are grouped by prompt (n = len(modes) records per prompt)
  - per prompt i: rotate modes by i % n, reverse when (i // n) % 2 == 1

Never attributes suffix-copy tokens to learned rounds: online yield is always
reported explicitly over all speculative rounds (learned + copied).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from statistics import median
import sys
from typing import Iterable


RE_DFLASH = re.compile(
    r"^DFlash2 rounds (\d+) copied (\d+) accepted (\d+) tokens/cycle ([0-9.]+)$"
)
RE_TREE = re.compile(
    r"^tree rounds (\d+) branches (\d+) side hits (\d+)$"
)
RE_MTP_RANK = re.compile(
    r"^mtp_rank bf_second (\d+) int8_second (\d+) high_seen (\d+)$"
)
RE_MTP = re.compile(
    r"^mtp roots (\d+) df (\d+) top1 (\d+) both (\d+) top3 (\d+) top32 (\d+) "
    r"high_hits (\d+) body_ms ([0-9.]+) head_ms ([0-9.]+)$"
)
RE_MTP_HEADS = re.compile(
    r"^mtp_heads roots (\d+) bf_prefix (\d+) int8 (\d+) hybrid (\d+) agree (\d+) "
    r"int8_ms ([0-9.]+) int6_ms ([0-9.]+)$"
)
RE_MTP_CHAIN = re.compile(
    r"^mtp_chain roots (\d+) d1 (\d+) d2 (\d+) d3 (\d+) cycles (\d+) tokens (\d+) "
    r"one (\d+) two (\d+) three (\d+) four (\d+) tail (\d+)$"
)


@dataclass(frozen=True)
class OnlineStats:
    rounds: int
    copied: int
    accepted: int
    tpc_logged: float
    learned: int
    branches: int
    side_hits: int

    @property
    def all_tokens(self) -> int:
        # Each speculative round emits 1 anchor token + accepted proposals.
        # Note: accepted mixes learned (tree) and suffix-copy rounds.
        return self.accepted + self.rounds


@dataclass(frozen=True)
class RankStats:
    roots: int
    df: int
    top1: int
    both: int
    top3: int
    top32: int
    high_hits: int
    body_ms: float
    head_ms: float
    bf_prefix: int
    int8: int
    hybrid: int
    agree: int
    int8_ms: float
    int6_ms: float
    bf_second: int
    int8_second: int
    high_seen: int


@dataclass(frozen=True)
class ChainStats:
    roots: int
    d1: int
    d2: int
    d3: int
    cycles: int
    tokens: int
    one: int
    two: int
    three: int
    four: int
    tail: int


@dataclass(frozen=True)
class Record:
    kind: str  # "online", "rank", or "chain"
    online: OnlineStats
    rank: RankStats | None = None
    chain: ChainStats | None = None


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _validate_record(rec: Record, idx: int) -> None:
    o = rec.online
    tag = f"record {idx}"
    _check(o.rounds > 0, f"{tag}: rounds must be > 0, got {o.rounds}")
    _check(o.copied >= 0 and o.accepted >= 0, f"{tag}: negative DFlash2 counter")
    _check(
        o.learned >= 0 and o.branches >= 0 and o.side_hits >= 0,
        f"{tag}: negative tree counter",
    )
    _check(
        o.rounds == o.learned + o.copied,
        f"{tag}: rounds ({o.rounds}) != learned ({o.learned}) + copied ({o.copied})",
    )
    _check(
        o.side_hits <= o.learned,
        f"{tag}: side_hits ({o.side_hits}) > learned ({o.learned})",
    )
    # Learned tree rounds have width 4 (<=3 accepts); copy rounds have width <=8 (<=7 accepts).
    _check(
        o.accepted <= 3 * o.learned + 7 * o.copied,
        f"{tag}: accepted ({o.accepted}) exceeds 3*learned + 7*copied "
        f"({3 * o.learned + 7 * o.copied})",
    )
    expected_tpc = 1.0 + o.accepted / o.rounds
    _check(
        abs(expected_tpc - o.tpc_logged) <= 0.0011,
        f"{tag}: tokens/cycle mismatch: logged {o.tpc_logged:.3f} vs computed {expected_tpc:.4f}",
    )

    if rec.kind == "rank":
        r = rec.rank
        assert r is not None
        _check(r.roots > 0, f"{tag}: mtp roots must be > 0")
        _check(
            r.roots == o.learned,
            f"{tag}: mtp roots ({r.roots}) != learned tree rounds ({o.learned})",
        )
        _check(
            0 <= r.both <= min(r.df, r.top1),
            f"{tag}: invalid both ({r.both}) vs df ({r.df}), top1 ({r.top1})",
        )
        _check(
            r.df + r.top1 - r.both <= r.roots,
            f"{tag}: df+top1-both ({r.df + r.top1 - r.both}) > roots ({r.roots})",
        )
        _check(
            0 <= r.high_seen <= r.high_hits <= r.top1 <= r.top3 <= r.top32 <= r.roots,
            f"{tag}: broken rank/high monotonicity "
            f"(high_seen={r.high_seen}, high_hits={r.high_hits}, top1={r.top1}, "
            f"top3={r.top3}, top32={r.top32}, roots={r.roots})",
        )
        _check(
            0 <= r.bf_second <= r.roots and r.top1 + r.bf_second <= r.top3,
            f"{tag}: top1 ({r.top1}) + bf_second ({r.bf_second}) > top3 ({r.top3})",
        )
        _check(
            r.top1 - r.high_hits <= r.bf_prefix <= r.roots,
            f"{tag}: bf_prefix ({r.bf_prefix}) outside [{r.top1 - r.high_hits}, {r.roots}]",
        )
        _check(
            0 <= r.int8 <= r.roots
            and 0 <= r.int8_second <= r.roots
            and r.int8 + r.int8_second <= r.roots,
            f"{tag}: int8 ({r.int8}) + int8_second ({r.int8_second}) > roots ({r.roots})",
        )
        _check(
            0 <= r.hybrid <= r.roots and 0 <= r.agree <= r.roots,
            f"{tag}: hybrid ({r.hybrid}) or agree ({r.agree}) out of [0, {r.roots}]",
        )
        _check(
            abs(r.hybrid - r.top1) <= r.roots - r.agree,
            f"{tag}: |hybrid-top1| ({abs(r.hybrid - r.top1)}) > roots-agree ({r.roots - r.agree})",
        )
        _check(
            r.body_ms > 0 and r.head_ms > 0 and r.int8_ms > 0 and r.int6_ms > 0,
            f"{tag}: non-positive latency in rank record",
        )

    elif rec.kind == "chain":
        c = rec.chain
        assert c is not None
        _check(c.roots > 0, f"{tag}: mtp_chain roots must be > 0")
        _check(
            c.roots == o.learned,
            f"{tag}: mtp_chain roots ({c.roots}) != learned tree rounds ({o.learned})",
        )
        _check(
            0 <= c.d3 <= c.d2 <= c.d1 <= c.roots,
            f"{tag}: broken chain depth monotonicity "
            f"(d1={c.d1}, d2={c.d2}, d3={c.d3}, roots={c.roots})",
        )
        _check(c.cycles > 0, f"{tag}: mtp_chain cycles must be > 0")
        _check(
            c.one + c.two + c.three + c.four == c.cycles,
            f"{tag}: one+two+three+four ({c.one + c.two + c.three + c.four}) != cycles ({c.cycles})",
        )
        expected_tokens = c.one + 2 * c.two + 3 * c.three + 4 * c.four
        _check(
            expected_tokens == c.tokens,
            f"{tag}: 1*one+2*two+3*three+4*four ({expected_tokens}) != tokens ({c.tokens})",
        )
        _check(c.tail >= 0, f"{tag}: negative tail ({c.tail})")


def parse_log(lines: Iterable[str]) -> list[Record]:
    raw = [(lineno, line.strip()) for lineno, line in enumerate(lines, 1) if line.strip()]
    _check(len(raw) > 0, "empty log")

    records: list[Record] = []
    i = 0
    while i < len(raw):
        ln0, s0 = raw[i]
        m_df = RE_DFLASH.match(s0)
        _check(m_df is not None, f"line {ln0}: expected 'DFlash2 rounds ...', got: {s0}")
        _check(i + 1 < len(raw), f"line {ln0}: truncated record (missing 'tree rounds')")
        ln1, s1 = raw[i + 1]
        m_tr = RE_TREE.match(s1)
        _check(m_tr is not None, f"line {ln1}: expected 'tree rounds ...', got: {s1}")

        online = OnlineStats(
            rounds=int(m_df.group(1)),
            copied=int(m_df.group(2)),
            accepted=int(m_df.group(3)),
            tpc_logged=float(m_df.group(4)),
            learned=int(m_tr.group(1)),
            branches=int(m_tr.group(2)),
            side_hits=int(m_tr.group(3)),
        )
        i += 2

        if i < len(raw) and raw[i][1].startswith("mtp_rank "):
            _check(i + 2 < len(raw), f"line {raw[i][0]}: truncated offline rank record")
            ln2, s2 = raw[i]
            ln3, s3 = raw[i + 1]
            ln4, s4 = raw[i + 2]
            m_rk = RE_MTP_RANK.match(s2)
            m_mt = RE_MTP.match(s3)
            m_hd = RE_MTP_HEADS.match(s4)
            _check(m_rk is not None, f"line {ln2}: malformed mtp_rank line: {s2}")
            _check(m_mt is not None, f"line {ln3}: malformed mtp line: {s3}")
            _check(m_hd is not None, f"line {ln4}: malformed mtp_heads line: {s4}")
            roots = int(m_mt.group(1))
            h_roots = int(m_hd.group(1))
            _check(
                roots == h_roots,
                f"line {ln4}: mtp_heads roots ({h_roots}) != mtp roots ({roots})",
            )
            rec = Record(
                kind="rank",
                online=online,
                rank=RankStats(
                    roots=roots,
                    df=int(m_mt.group(2)),
                    top1=int(m_mt.group(3)),
                    both=int(m_mt.group(4)),
                    top3=int(m_mt.group(5)),
                    top32=int(m_mt.group(6)),
                    high_hits=int(m_mt.group(7)),
                    body_ms=float(m_mt.group(8)),
                    head_ms=float(m_mt.group(9)),
                    bf_prefix=int(m_hd.group(2)),
                    int8=int(m_hd.group(3)),
                    hybrid=int(m_hd.group(4)),
                    agree=int(m_hd.group(5)),
                    int8_ms=float(m_hd.group(6)),
                    int6_ms=float(m_hd.group(7)),
                    bf_second=int(m_rk.group(1)),
                    int8_second=int(m_rk.group(2)),
                    high_seen=int(m_rk.group(3)),
                ),
            )
            i += 3
        elif i < len(raw) and raw[i][1].startswith("mtp_chain "):
            ln2, s2 = raw[i]
            m_ch = RE_MTP_CHAIN.match(s2)
            _check(m_ch is not None, f"line {ln2}: malformed mtp_chain line: {s2}")
            rec = Record(
                kind="chain",
                online=online,
                chain=ChainStats(
                    roots=int(m_ch.group(1)),
                    d1=int(m_ch.group(2)),
                    d2=int(m_ch.group(3)),
                    d3=int(m_ch.group(4)),
                    cycles=int(m_ch.group(5)),
                    tokens=int(m_ch.group(6)),
                    one=int(m_ch.group(7)),
                    two=int(m_ch.group(8)),
                    three=int(m_ch.group(9)),
                    four=int(m_ch.group(10)),
                    tail=int(m_ch.group(11)),
                ),
            )
            i += 1
        elif i < len(raw) and not raw[i][1].startswith("DFlash2 "):
            ln_u, s_u = raw[i]
            raise ValueError(f"line {ln_u}: unexpected line: {s_u}")
        else:
            rec = Record(kind="online", online=online)

        _validate_record(rec, len(records))
        records.append(rec)

    kinds = {r.kind for r in records}
    _check(len(kinds) == 1, f"mixed record kinds in one log: {sorted(kinds)}")
    return records


def assign_schedule(records: list[Record], modes: list[str]) -> dict[str, list[Record]]:
    n = len(modes)
    _check(n > 0, "at least one mode label is required")
    _check(len(set(modes)) == n, f"duplicate mode labels: {modes}")
    _check(
        len(records) > 1,
        f"expected warmup + at least 1 measured record, got {len(records)}",
    )
    measured = records[1:]
    _check(
        len(measured) % n == 0,
        f"measured record count ({len(measured)}, excluding 1 warmup) "
        f"is not divisible by number of modes ({n})",
    )
    prompts = len(measured) // n
    by_mode: dict[str, list[Record]] = {m: [] for m in modes}
    for p in range(prompts):
        off = p % n
        order = modes[off:] + modes[:off]
        if (p // n) % 2:
            order.reverse()
        for j, mode in enumerate(order):
            by_mode[mode].append(measured[p * n + j])

    for mode, rows in by_mode.items():
        _check(len(rows) == prompts, f"mode {mode}: expected {prompts} prompts, got {len(rows)}")
    return by_mode


def _pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.2f}%" if den else "n/a"


def _rate(num: int, den: int) -> str:
    return f"{num / den:.4f}" if den else "n/a"


def _report_online(by_mode: dict[str, list[Record]], modes: list[str]) -> None:
    prompts = len(by_mode[modes[0]])
    print(
        "mode  learned  copied  all_rounds  all_tokens  yield_incl_copy  "
        "branches  side_hits  side/learned"
    )
    for mode in modes:
        rows = [r.online for r in by_mode[mode]]
        learned = sum(x.learned for x in rows)
        copied = sum(x.copied for x in rows)
        all_rounds = sum(x.rounds for x in rows)
        all_tokens = sum(x.all_tokens for x in rows)
        branches = sum(x.branches for x in rows)
        side_hits = sum(x.side_hits for x in rows)
        _check(all_rounds == learned + copied, f"mode {mode}: total rounds mismatch")
        print(
            f"{mode:<5} {learned:>7}  {copied:>6}  {all_rounds:>10}  {all_tokens:>10}  "
            f"{_rate(all_tokens, all_rounds):>15}  {branches:>8}  {side_hits:>9}  "
            f"{_pct(side_hits, learned):>12}"
        )
    print(
        "note: all_tokens and yield_incl_copy include suffix-copy rounds whenever copied > 0; "
        "copy tokens are NOT attributed to learned."
    )
    print("\nper-task:")
    print(
        "task  mode  learned  copied  all_rounds  all_tokens  yield_incl_copy  "
        "branches  side_hits  side/learned"
    )
    for p in range(prompts):
        for mode in modes:
            x = by_mode[mode][p].online
            print(
                f"p{p:<3}  {mode:<4}  {x.learned:>7}  {x.copied:>6}  {x.rounds:>10}  "
                f"{x.all_tokens:>10}  {_rate(x.all_tokens, x.rounds):>15}  "
                f"{x.branches:>8}  {x.side_hits:>9}  {_pct(x.side_hits, x.learned):>12}"
            )


def _report_rank(by_mode: dict[str, list[Record]], modes: list[str]) -> None:
    for mode in modes:
        recs = by_mode[mode]
        rows = [r.rank for r in recs]
        assert all(x is not None for x in rows)
        rlist = [x for x in rows if x is not None]
        olist = [r.online for r in recs]

        roots = sum(x.roots for x in rlist)
        df = sum(x.df for x in rlist)
        top1 = sum(x.top1 for x in rlist)
        both = sum(x.both for x in rlist)
        top3 = sum(x.top3 for x in rlist)
        top32 = sum(x.top32 for x in rlist)
        bf_prefix = sum(x.bf_prefix for x in rlist)
        int8 = sum(x.int8 for x in rlist)
        hybrid = sum(x.hybrid for x in rlist)
        agree = sum(x.agree for x in rlist)
        bf_second = sum(x.bf_second for x in rlist)
        int8_second = sum(x.int8_second for x in rlist)
        high_hits = sum(x.high_hits for x in rlist)
        high_seen = sum(x.high_seen for x in rlist)

        body_w = sum(x.body_ms * x.roots for x in rlist) / roots
        head_w = sum(x.head_ms * x.roots for x in rlist) / roots
        int8_w = sum(x.int8_ms * x.roots for x in rlist) / roots
        int6_w = sum(x.int6_ms * x.roots for x in rlist) / roots

        all_rounds = sum(x.rounds for x in olist)
        copied = sum(x.copied for x in olist)
        all_tokens = sum(x.all_tokens for x in olist)
        side_hits = sum(x.side_hits for x in olist)

        print(f"mode {mode} (offline rank, prompts={len(rlist)}, roots={roots}):")
        print(
            f"  base_online: learned={roots} copied={copied} all_rounds={all_rounds} "
            f"all_tokens={all_tokens} yield_incl_copy={_rate(all_tokens, all_rounds)} "
            f"side_hits={side_hits} ({_pct(side_hits, roots)})"
        )
        print(
            f"  accuracy:    df={df} ({_pct(df, roots)})  top1={top1} ({_pct(top1, roots)})  "
            f"both={both}  top3={top3} ({_pct(top3, roots)})  top32={top32} ({_pct(top32, roots)})"
        )
        print(
            f"  heads:       bf_prefix={bf_prefix} ({_pct(bf_prefix, roots)})  "
            f"int8={int8} ({_pct(int8, roots)})  hybrid={hybrid} ({_pct(hybrid, roots)})  "
            f"agree={agree}/{roots} ({_pct(agree, roots)})"
        )
        print(
            f"  rank2:       bf_second={bf_second} ({_pct(bf_second, roots)}, "
            f"top1+2={top1 + bf_second} {_pct(top1 + bf_second, roots)})  "
            f"int8_second={int8_second} ({_pct(int8_second, roots)}, "
            f"int8+2={int8 + int8_second} {_pct(int8 + int8_second, roots)})"
        )
        print(
            f"  high_id:     high_hits={high_hits} ({_pct(high_hits, roots)})  "
            f"high_seen={high_seen} ({_pct(high_seen, high_hits)} of high_hits, "
            f"{_pct(high_seen, roots)} of roots)"
        )
        print(
            f"  latency_ms:  weighted_mean(body={body_w:.4f}, head={head_w:.4f}, "
            f"int8={int8_w:.4f}, int6={int6_w:.4f})  "
            f"median(body={median(x.body_ms for x in rlist):.4f}, "
            f"head={median(x.head_ms for x in rlist):.4f}, "
            f"int8={median(x.int8_ms for x in rlist):.4f}, "
            f"int6={median(x.int6_ms for x in rlist):.4f})"
        )
        print("\nper-task:")
        print(
            "task  roots   df   top1  bf_r2  int8  i8_r2  hyb  high  seen  seen/high  "
            "body_ms  head_ms  int8_ms  int6_ms"
        )
        for p, x in enumerate(rlist):
            print(
                f"p{p:<3}  {x.roots:>5}  {x.df:>3}  {x.top1:>5}  {x.bf_second:>5}  "
                f"{x.int8:>4}  {x.int8_second:>5}  {x.hybrid:>3}  {x.high_hits:>4}  "
                f"{x.high_seen:>4}  {_pct(x.high_seen, x.high_hits):>9}  "
                f"{x.body_ms:>7.4f}  {x.head_ms:>7.4f}  {x.int8_ms:>7.4f}  {x.int6_ms:>7.4f}"
            )


def _report_chain(by_mode: dict[str, list[Record]], modes: list[str]) -> None:
    for mode in modes:
        recs = by_mode[mode]
        rows = [r.chain for r in recs]
        assert all(x is not None for x in rows)
        clist = [x for x in rows if x is not None]
        olist = [r.online for r in recs]

        roots = sum(x.roots for x in clist)
        d1 = sum(x.d1 for x in clist)
        d2 = sum(x.d2 for x in clist)
        d3 = sum(x.d3 for x in clist)
        cycles = sum(x.cycles for x in clist)
        tokens = sum(x.tokens for x in clist)
        one = sum(x.one for x in clist)
        two = sum(x.two for x in clist)
        three = sum(x.three for x in clist)
        four = sum(x.four for x in clist)
        tail = sum(x.tail for x in clist)
        _check(one + two + three + four == cycles, f"mode {mode}: total chain cycles mismatch")
        _check(
            one + 2 * two + 3 * three + 4 * four == tokens,
            f"mode {mode}: total chain tokens mismatch",
        )

        all_rounds = sum(x.rounds for x in olist)
        copied = sum(x.copied for x in olist)
        all_tokens = sum(x.all_tokens for x in olist)
        side_hits = sum(x.side_hits for x in olist)

        print(f"mode {mode} (offline chain, prompts={len(clist)}, roots={roots}):")
        print(
            f"  base_online: learned={roots} copied={copied} all_rounds={all_rounds} "
            f"all_tokens={all_tokens} yield_incl_copy={_rate(all_tokens, all_rounds)} "
            f"side_hits={side_hits} ({_pct(side_hits, roots)})"
        )
        print(
            f"  roots_chain: d1={d1}/{roots} ({_pct(d1, roots)})  "
            f"d2|d1={d2}/{d1} ({_pct(d2, d1)}, uncond {_pct(d2, roots)})  "
            f"d3|d2={d3}/{d2} ({_pct(d3, d2)}, uncond {_pct(d3, roots)})  "
            f"exp_tok/root={1.0 + (d1 + d2 + d3) / roots:.4f}"
        )
        print(
            f"  rollout:     cycles={cycles} tokens={tokens} "
            f"tokens/cycle={_rate(tokens, cycles)} "
            f"hist(1/2/3/4)={one}/{two}/{three}/{four} tail={tail}"
        )
        print("\nper-task:")
        print(
            "task  roots   d1   d1/r     d2   d2|d1    d3   d3|d2  cycles  tokens  "
            "tok/cyc  1/2/3/4       tail"
        )
        for p, x in enumerate(clist):
            hist = f"{x.one}/{x.two}/{x.three}/{x.four}"
            print(
                f"p{p:<3}  {x.roots:>5}  {x.d1:>3}  {_pct(x.d1, x.roots):>6}  "
                f"{x.d2:>4}  {_pct(x.d2, x.d1):>6}  {x.d3:>4}  {_pct(x.d3, x.d2):>6}  "
                f"{x.cycles:>6}  {x.tokens:>6}  {_rate(x.tokens, x.cycles):>7}  "
                f"{hist:<13} {x.tail:>4}"
            )


def summarize(log: Iterable[str], modes: list[str], path_label: str = "<stream>") -> None:
    records = parse_log(log)
    by_mode = assign_schedule(records, modes)
    kind = records[0].kind
    prompts = len(by_mode[modes[0]])
    print(
        f"log={path_label} kind={kind} records={len(records)} "
        f"(warmup=1, measured={len(records) - 1}) prompts={prompts} "
        f"modes={' '.join(modes)} checks=OK"
    )
    if kind == "online":
        _report_online(by_mode, modes)
    elif kind == "rank":
        _report_rank(by_mode, modes)
    elif kind == "chain":
        _report_chain(by_mode, modes)
    else:
        raise ValueError(f"unsupported kind: {kind}")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(f"usage: {argv[0]} <log> <mode1> [mode2 ...]", file=sys.stderr)
        return 2
    path = argv[1]
    modes = argv[2:]
    with open(path, encoding="utf-8") as f:
        summarize(f, modes, path_label=path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
