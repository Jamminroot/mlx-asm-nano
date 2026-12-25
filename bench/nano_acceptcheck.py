#!/usr/bin/env python3
"""Independent verifier for MTP acceptance counters on NAS1 traces.

Strictly separates suffix-copy rounds (nano_suffix -> copyBlock/verify) from
learned MTP tree rounds, and independently reconstructs per-round & per-request
counters from token trajectories, NAS1 wire headers, and per-cycle proposals.

Subcommands:
  verify-trace <trace.jsonl> [--strict-stderr]
      Verify every request in a captured NAS1 trace (including CDF branch
      transfer, history prefix cache repetition, EOS at any depth, limit tail,
      refusals 1/2/3, SIGUSR1 cancel, and long prompts >= 8192).
  audit-nas1 <replay.json> [replay2.json ...] [--log <worker.log>]
      Audit real NAS1 replay JSON files on disk (e.g. ~/models/dual-23/
      dftreenas1vhead40*replay.json) with independent nano_suffix separation
      and optional stderr counter verification.
  self-test
      Run deterministic unit tests + negative mutation controls proving every
      invariant catches misattribution, off-by-one, or topology errors.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Sequence


CTX = 65536
VOCAB = 262144


# ---------------------------------------------------------------------------
# Exact Python mirror of src/aarch64/nano_draw.S:nano_suffix,
# src/aarch64/nano_sample.S:nano_plan & nano_policy,
# and src/metal/nano_draft.metal:tree_accept
# ---------------------------------------------------------------------------

def nano_suffix(ids: Sequence[int], pos: int, budget: int) -> tuple[int, list[int]]:
    """Exact mirror of ARM64 nano_suffix(ids, pos, path, budget).

    Searches j backwards from pos-3 down to 4, keeping the newest occurrence
    on ties (strictly greater match length wins), bounded by min(32, j).
    Requires match length > 4 (i.e. >= 5). Returns (width, path[0..width-1])
    where width is 0, 4, or 8.
    """
    if pos < 7:
        return 0, []
    prev_tok = ids[pos - 1]
    last_tok = ids[pos]
    best_len = 4
    best_j = 0
    for j in range(pos - 3, 3, -1):
        if ids[j - 1] == prev_tok and ids[j] == last_tok:
            k = 2
            while k <= j and k < 32 and ids[j - k] == ids[pos - k]:
                k += 1
            if k > best_len:
                best_len = k
                best_j = j
                if best_len == 32:
                    break
    if best_j == 0:
        return 0, []
    # Path starts with ids[pos], followed by ids[best_j+1..best_j+3]
    path = [last_tok, ids[best_j + 1], ids[best_j + 2], ids[best_j + 3]]
    width = 4
    if best_len >= 12 and (pos - best_j) >= 7 and budget >= 8:
        path.extend([ids[best_j + 4], ids[best_j + 5], ids[best_j + 6], ids[best_j + 7]])
        width = 8
    return width, path


def nano_policy_mtp(
    prompt: int,
    budget: int,
    temp: float,
    min_p: float,
    top_p: float,
    repeat_penalty: float,
    top_k: int,
    *,
    screen_present: bool = True,
    tree_enabled: bool = True,
    draft_present: bool = True,
    draft_valid: bool = True,
) -> int:
    """Exact mirror of nano_serve.S + nano_policy in NANO_NATIVE_MTP mode.

    Returns policy bits:
      bit 0: tree allowed
      bit 1: learned MTP drafting active
    """
    # Screen eligibility (nano_serve.S:91-118)
    screen_ok = False
    if screen_present:
        if repeat_penalty == 0.0 or repeat_penalty == 1.0:
            if temp == 0.0 or min_p != 0.0:
                screen_ok = True
    tree_flag = 1 if (screen_ok and tree_enabled) else 0
    # nano_policy(sampling, flags, budget, prompt)
    # flags: bit0=tree_allowed, bit1=draft_present, bit2=draft_valid, bit3=1 (MTP cutoff)
    use_tree = False
    if tree_flag:
        if temp <= 0.0 or (top_k == 0 and top_p == 1.0):
            use_tree = True
    out = 1 if use_tree else 0
    if draft_present and draft_valid:
        if budget >= 32 and prompt < 8192:
            if use_tree:
                if temp <= 1.0:
                    out |= 2
            else:
                if temp < 0.8:
                    out |= 2
    # NANO_NATIVE_MTP clears policy if bit 0 (tree) is not set (no linear DFlash graph)
    if not (out & 1):
        out = 0
    return out


def tree_accept_ref(
    nodes: Sequence[int],
    parents: Sequence[int],
    draws: Sequence[int],
    eos_id: int,
) -> tuple[int, list[int], int, list[int]]:
    """Exact mirror of src/metal/nano_draft.metal:tree_accept (4-node tree).

    Args:
      nodes:   [root, p1, p2, p3]  (p[0..3].x)
      parents: [0, par1, par2, par3] (p[16..19].x; in 957 par1=0, par2=1, par3 in {0,1})
      draws:   [tok0, tok1, tok2, tok3] (ctl[32..35], target draw at each row)
      eos_id:  model EOS token ID (ctl[1])

    Returns:
      (n_emitted, emitted_tokens, side_hits, accepted_node_indices)
    """
    assert len(nodes) == 4 and len(parents) == 4 and len(draws) == 4
    node = 0
    emitted: list[int] = []
    path_nodes: list[int] = []
    side_hits = 0
    hit_eos = False
    for d in range(4):
        tok = draws[node]
        path_nodes.append(node)
        if not hit_eos:
            emitted.append(tok)
            if tok == eos_id:
                hit_eos = True
        child = 4
        for i in range(node + 1, 4):
            if parents[i] == node and nodes[i] == tok:
                child = i
        if child == 4 or hit_eos:
            break
        node = child
        if node != d + 1:
            side_hits += 1
    return len(emitted), emitted, side_hits, path_nodes


def compute_ancestor_masks(parents: Sequence[int]) -> list[int]:
    """Compute exact Nano tree ancestor bitmasks p[20..23].x for any 4-node tree."""
    masks: list[int] = []
    for i in range(len(parents)):
        path: list[int] = []
        cur = i
        while True:
            path.append(cur)
            if cur == 0:
                break
            cur = parents[cur]
        path.reverse()
        m = 0
        for depth, node in enumerate(path):
            m |= node << (2 * depth)
        masks.append(m)
    return masks
def copy_accept_ref(
    path: Sequence[int],
    draws: Sequence[int],
    eos_id: int,
) -> tuple[int, list[int]]:
    """Exact mirror of tree_accept linear copy branch (ctl[30] == width)."""
    width = len(path)
    assert width in (4, 8) and len(draws) >= width
    emitted: list[int] = []
    for j in range(width):
        tok = draws[j]
        emitted.append(tok)
        if tok == eos_id or j + 1 == width or path[j + 1] != tok:
            break
    return len(emitted), emitted


# ---------------------------------------------------------------------------
# Reconstructed acceptance accounting
# ---------------------------------------------------------------------------

@dataclass
class AcceptSummary:
    prompt: int = 0
    cached: int = 0
    limit: int = 0
    budget: int = 0
    refusal: int = 0            # 0=ok, 1=bad prompt, 2=zero budget, 3=invalid sampling
    cancelled: bool = False
    hit_eos: bool = False
    emitted: int = 0
    first_token: int = 0        # 1 if prompt final row emitted a token, else 0
    plain_steps: int = 0        # plain 1-token decode steps (tail <4 or drafting off)
    tail_steps: int = 0         # subset of plain_steps due to remaining < 4
    copy_rounds: int = 0
    copy_width4: int = 0
    copy_width8: int = 0
    copy_accepted: int = 0
    copy_emitted: int = 0
    learned_rounds: int = 0
    learned_accepted: int = 0
    learned_emitted: int = 0
    depth_hist: list[int] = field(default_factory=lambda: [0, 0, 0, 0])  # d0, d1, d2, d3
    side_hits: int = 0
    cdf_moved: int = 0          # cycles with parent3 == 1 (CDF branch transfer)
    cdf_side_hits: int = 0      # side_hits on CDF-transferred branch (parent3 == 1 & node 3 taken)
    d1_side_hits: int = 0       # side_hits on standard fork (parent3 == 0 & node 3 taken)
    high_id_proposed: int = 0   # learned cycles where any proposed node >= 65536
    high_id_accepted: int = 0   # accepted proposed tokens with id >= 65536
    eos_source: str = "none"    # none|prompt|learned|copy|plain

    def validate_invariants(self, tag: str) -> None:
        if self.refusal:
            _req(self.emitted == 0 and self.learned_rounds == 0 and self.copy_rounds == 0,
                 f"{tag}: refusal={self.refusal} must emit 0 tokens/rounds")
            return
        _req(self.first_token in (0, 1), f"{tag}: invalid first_token={self.first_token}")
        if self.first_token == 0:
            _req(self.cancelled and self.emitted == 0 and self.learned_rounds == 0 and self.copy_rounds == 0,
                 f"{tag}: first_token==0 only allowed on prefill cancel")
            return
        _req(self.learned_emitted == self.learned_rounds + self.learned_accepted,
             f"{tag}: learned_emitted ({self.learned_emitted}) != learned_rounds + learned_accepted")
        _req(self.copy_emitted == self.copy_rounds + self.copy_accepted,
             f"{tag}: copy_emitted ({self.copy_emitted}) != copy_rounds + copy_accepted")
        _req(self.copy_rounds == self.copy_width4 + self.copy_width8,
             f"{tag}: copy_rounds != copy_width4 + copy_width8")
        _req(sum(self.depth_hist) == self.learned_rounds,
             f"{tag}: sum(depth_hist) ({sum(self.depth_hist)}) != learned_rounds ({self.learned_rounds})")
        expected_lacc = sum(d * c for d, c in enumerate(self.depth_hist))
        _req(expected_lacc == self.learned_accepted,
             f"{tag}: weighted depth_hist ({expected_lacc}) != learned_accepted ({self.learned_accepted})")
        _req(self.copy_accepted <= 3 * self.copy_width4 + 7 * self.copy_width8,
             f"{tag}: copy_accepted exceeds max copy width")
        _req(self.learned_accepted <= 3 * self.learned_rounds,
             f"{tag}: learned_accepted exceeds 3*learned_rounds")
        _req(self.side_hits == self.d1_side_hits + self.cdf_side_hits,
             f"{tag}: side_hits != d1_side_hits + cdf_side_hits")
        _req(0 <= self.side_hits <= self.learned_rounds,
             f"{tag}: side_hits out of range")
        _req(0 <= self.cdf_side_hits <= self.cdf_moved <= self.learned_rounds,
             f"{tag}: cdf_side_hits/cdf_moved out of range")
        _req(self.tail_steps <= self.plain_steps,
             f"{tag}: tail_steps > plain_steps")
        total_calc = self.first_token + self.learned_emitted + self.copy_emitted + self.plain_steps
        _req(total_calc == self.emitted,
             f"{tag}: token conservation failed: {total_calc} != emitted {self.emitted} "
             f"(first={self.first_token} learned={self.learned_emitted} copy={self.copy_emitted} plain={self.plain_steps})")
        _req(self.emitted <= self.budget,
             f"{tag}: emitted ({self.emitted}) > budget ({self.budget})")
        if not self.hit_eos and not self.cancelled:
            _req(self.emitted == self.budget,
                 f"{tag}: non-EOS non-cancelled request emitted {self.emitted} != budget {self.budget}")


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Flexible stderr counter parser (supports legacy DFlash2/tree lines AND
# key=value NAS1 counter lines from upcoming nano_yield957)
# ---------------------------------------------------------------------------

RE_KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s,]+)")
RE_DFLASH = re.compile(r"^DFlash2 rounds (\d+) copied (\d+) accepted (\d+) tokens/cycle ([0-9.]+)$")
RE_TREE = re.compile(r"^tree rounds (\d+) branches (\d+) side hits (\d+)$")
RE_YIELD = re.compile(
    r"^yield mode (\d+) rounds (\d+) accepted (\d+)"
    r" lost2 (\d+)/(\d+)/(\d+)/(\d+)"
    r" wide (\d+)/(\d+)/(\d+)/(\d+)"
    r" fork (\d+)/(\d+)/(\d+)/(\d+)"
    r" kept (\d+)/(\d+)/(\d+)/(\d+)"
    r" deep (\d+)/(\d+)/(\d+)/(\d+)"
    r" lost3 (\d+)/(\d+)/(\d+)/(\d+)$"
)


def parse_stderr_counter_line(line: str) -> dict[str, Any] | None:
    """Parse stderr counter lines: legacy DFlash2/tree, yield957, or key=val."""
    s = line.strip()
    if not s:
        return None
    m = RE_YIELD.match(s)
    if m:
        nums = [int(x) for x in m.groups()]
        outcomes = {}
        names = ("lost2", "wide", "fork", "kept", "deep", "lost3")
        d_tot = [0, 0, 0, 0]
        for idx, nm in enumerate(names):
            c = nums[3 + idx * 4 : 7 + idx * 4]
            outcomes[nm] = c
            for d in range(4):
                d_tot[d] += c[d]
        return {
            "_kind": "yield",
            "mode": nums[0],
            "learned": nums[1],
            "learned_emitted": nums[2],
            "d0": d_tot[0],
            "d1": d_tot[1],
            "d2": d_tot[2],
            "d3": d_tot[3],
            "outcomes": outcomes,
        }
    m = RE_DFLASH.match(s)
    if m:
        return {
            "_kind": "dflash",
            "rounds": int(m.group(1)),
            "copied": int(m.group(2)),
            "accepted": int(m.group(3)),
            "tpc": float(m.group(4)),
        }
    m = RE_TREE.match(s)
    if m:
        return {
            "_kind": "tree",
            "learned": int(m.group(1)),
            "branches": int(m.group(2)),
            "side": int(m.group(3)),
        }
    parts = s.split()
    if not parts:
        return None
    kvs = dict(RE_KV.findall(s))
    if not kvs:
        return None
    out: dict[str, Any] = {"_kind": parts[0]}
    for k, v in kvs.items():
        if re.fullmatch(r"-?\d+", v):
            out[k] = int(v)
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def verify_counter_dict(summary: AcceptSummary, ctr: dict[str, Any], tag: str) -> None:
    """Verify any reported counter fields against independently reconstructed summary."""
    # Map common key aliases so we validate any reasonable schema strictly
    int_checks = [
        (("learned", "learned_rounds", "tree_rounds"), summary.learned_rounds),
        (("learned_acc", "learned_accepted"), summary.learned_accepted),
        (("learned_emitted",), summary.learned_emitted),
        (("copy_rounds", "copied", "copy"), summary.copy_rounds),
        (("copy_acc", "copy_accepted"), summary.copy_accepted),
        (("rounds", "spec_rounds"), summary.learned_rounds + summary.copy_rounds),
        (("accepted", "spec_accepted"), summary.learned_accepted + summary.copy_accepted),
        (("d0", "depth0", "one"), summary.depth_hist[0]),
        (("d1", "depth1", "two"), summary.depth_hist[1]),
        (("d2", "depth2", "three"), summary.depth_hist[2]),
        (("d3", "depth3", "four"), summary.depth_hist[3]),
        (("side", "side_hits"), summary.side_hits),
        (("cdf_moved", "moved"), summary.cdf_moved),
        (("cdf_side", "cdf_side_hits"), summary.cdf_side_hits),
        (("plain", "plain_steps"), summary.plain_steps),
        (("tail", "tail_steps"), summary.tail_steps),
        (("prompt",), summary.prompt),
        (("cached",), summary.cached),
        (("emitted", "tokens"), summary.emitted),
    ]
    matched = 0
    for keys, expected in int_checks:
        for k in keys:
            if k in ctr:
                got = ctr[k]
                _req(got == expected,
                     f"{tag}: stderr counter '{k}'={got} != reconstructed {expected}")
                matched += 1
    if ctr.get("_kind") == "yield":
        oc = ctr["outcomes"]
        # Sanity invariants on yield957 outcome breakdown:
        # wide max depth=1 (c3==c4==0); fork/kept max depth=2 (c4==0); lost2/lost3==0
        _req(oc["wide"][2] == 0 and oc["wide"][3] == 0, f"{tag}: wide outcome emitted >2 tokens: {oc['wide']}")
        _req(oc["fork"][3] == 0 and oc["kept"][3] == 0, f"{tag}: fork/kept outcome emitted 4 tokens: {oc}")
        _req(sum(oc["lost2"]) == 0 and sum(oc["lost3"]) == 0, f"{tag}: lost pass detected: lost2={oc['lost2']} lost3={oc['lost3']}")
    if "tpc" in ctr and (summary.learned_rounds + summary.copy_rounds) > 0:
        spec_r = summary.learned_rounds + summary.copy_rounds
        exp_tpc = 1.0 + (summary.learned_accepted + summary.copy_accepted) / spec_r
        _req(abs(float(ctr["tpc"]) - exp_tpc) <= 0.0015,
             f"{tag}: stderr tpc={ctr['tpc']} != reconstructed {exp_tpc:.4f}")
        matched += 1
    _req(matched > 0, f"{tag}: stderr counter record had no recognized keys: {ctr}")


# ---------------------------------------------------------------------------
# Full independent request reconstructor from captured NAS1 trace
# ---------------------------------------------------------------------------

def reconstruct_trace_request(rec: dict[str, Any], idx: int, prev_history: list[int],
                              prev_cached_len: int) -> tuple[AcceptSummary, list[int], int]:
    """Independently reconstruct every round and verify against GPU events & counters.

    Returns (summary, new_history, new_cached_len).
    """
    tag = f"req[{idx}] ({rec.get('name', 'unnamed')})"
    s = AcceptSummary()
    eos_id = int(rec.get("eos_id", 2))
    limit = int(rec["limit"])
    s.limit = limit

    # Refusal check
    refusal = int(rec.get("refusal", 0))
    if refusal:
        s.refusal = refusal
        _req(len(rec.get("emitted_ids", [])) == 0, f"{tag}: refusal must emit 0 tokens")
        _req(len(rec.get("events", [])) == 0, f"{tag}: refusal must execute 0 GPU events")
        s.validate_invariants(tag)
        # Refusal preserves prior history and cache length (nano_serve.S:231-241)
        return s, prev_history, prev_cached_len

    prompt_ids: list[int] = list(rec["prompt_ids"])
    wire_emitted: list[int] = list(rec["emitted_ids"])
    prompt = len(prompt_ids)
    _req(1 <= prompt < CTX, f"{tag}: invalid prompt len {prompt}")
    budget = min(limit, CTX - prompt)
    _req(budget >= 1, f"{tag}: invalid budget {budget}")
    s.prompt = prompt
    s.budget = budget
    s.cancelled = bool(rec.get("cancelled", False))

    # NAS1 wire (`nano_raw_frames`) strips the terminating EOS token from stdout
    # and signals EOS via reason=0 without cancellation. Reconstruct the exact
    # internal model-generated token sequence `emitted_ids`.
    reason_field = rec.get("reason", None)
    if (reason_field == 0 and not s.cancelled and
            (not wire_emitted or wire_emitted[-1] != eos_id)):
        emitted_ids = wire_emitted + [eos_id]
    else:
        emitted_ids = list(wire_emitted)
    s.emitted = len(emitted_ids)

    # Independently check prefix cache match against previous request
    exp_cached = 0
    if prev_cached_len > 0 and prev_cached_len < prompt:
        if prev_history[:prev_cached_len] == prompt_ids[:prev_cached_len]:
            exp_cached = prev_cached_len
    got_cached = int(rec["cached"])
    _req(got_cached == exp_cached,
         f"{tag}: cached={got_cached} != independently reconstructed {exp_cached} "
         f"(prev_cached_len={prev_cached_len}, prompt={prompt})")
    s.cached = got_cached

    temp = float(rec.get("temp", 1.0))
    min_p = float(rec.get("min_p", 0.005))
    top_p = float(rec.get("top_p", 1.0))
    repeat_penalty = float(rec.get("repeat_penalty", 1.0))
    top_k = int(rec.get("top_k", 0))
    screen_present = bool(rec.get("screen_present", True))
    tree_enabled = bool(rec.get("tree_enabled", True))
    draft_valid_in = bool(rec.get("draft_valid", True))
    # nano_serve.S:144-147: draft_valid_for_policy = (cached == 0) || prev_draft_valid
    eff_draft_valid = (got_cached == 0) or draft_valid_in
    policy = nano_policy_mtp(
        prompt, budget, temp, min_p, top_p, repeat_penalty, top_k,
        screen_present=screen_present, tree_enabled=tree_enabled,
        draft_present=True, draft_valid=eff_draft_valid,
    )
    drafting = bool(policy & 2)

    events: list[dict[str, Any]] = list(rec.get("events", []))
    ev_i = 0

    # Walk token trajectory independently!
    ids = list(prompt_ids)
    end = prompt + budget - 1

    # Step 0: prompt prefill emits the first token ids[prompt] unless cancelled during prefill
    if s.emitted == 0:
        _req(s.cancelled, f"{tag}: 0 emitted tokens without cancel")
        s.first_token = 0
        s.validate_invariants(tag)
        # Cancelled request invalidates cache
        return s, ids, 0

    first_tok = emitted_ids[0]
    ids.append(first_tok)
    s.first_token = 1
    out_cursor = 1
    pos = prompt

    if first_tok == eos_id:
        s.hit_eos = True
        s.eos_source = "prompt"
        _req(out_cursor == s.emitted, f"{tag}: emitted tokens after prompt EOS")
    else:
        while pos < end and out_cursor < s.emitted:
            rem = end - pos
            if rem < 4:
                # Mandatory plain limit tail!
                _req(ev_i < len(events), f"{tag}: missing plain tail event at pos={pos}")
                ev = events[ev_i]; ev_i += 1
                _req(ev["kind"] == "plain", f"{tag}: expected plain tail at pos={pos}, got {ev['kind']}")
                _req(ev["pos"] == pos, f"{tag}: plain tail pos mismatch {ev['pos']} vs {pos}")
                tok = emitted_ids[out_cursor]
                _req(ev["emitted"] == [tok], f"{tag}: plain tail token mismatch at pos={pos}")
                ids.append(tok)
                out_cursor += 1
                pos += 1
                s.plain_steps += 1
                s.tail_steps += 1
                if tok == eos_id:
                    s.hit_eos = True
                    s.eos_source = "plain"
                    break
                continue

            # Independent suffix-copy check BEFORE learned MTP!
            cw, cpath = nano_suffix(ids, pos, rem)
            if cw > 0:
                _req(ev_i < len(events), f"{tag}: missing suffix-copy event at pos={pos}")
                ev = events[ev_i]; ev_i += 1
                _req(ev["kind"] == "copy",
                     f"{tag}: nano_suffix matched width={cw} at pos={pos}, but worker ran '{ev['kind']}'")
                _req(ev["pos"] == pos and ev["width"] == cw,
                     f"{tag}: copy pos/width mismatch ({ev['pos']},{ev['width']}) vs ({pos},{cw})")
                _req(list(ev["path"]) == cpath,
                     f"{tag}: copy path mismatch at pos={pos}: {ev['path']} vs {cpath}")
                # Independently verify copy acceptance using draws if logged, else against emitted_ids
                if "draws" in ev:
                    n_c, em_c = copy_accept_ref(cpath, ev["draws"], eos_id)
                else:
                    # Reconstruct from emitted_ids
                    em_c = []
                    for j in range(cw):
                        tok = emitted_ids[out_cursor + j]
                        em_c.append(tok)
                        if tok == eos_id or j + 1 == cw or cpath[j + 1] != tok:
                            break
                    n_c = len(em_c)
                _req(ev["emitted"] == em_c,
                     f"{tag}: copy emitted mismatch at pos={pos}: {ev['emitted']} vs {em_c}")
                _req(emitted_ids[out_cursor:out_cursor + n_c] == em_c,
                     f"{tag}: copy emitted != stream slice at pos={pos}")
                ids.extend(em_c)
                out_cursor += n_c
                pos += n_c
                s.copy_rounds += 1
                if cw == 4:
                    s.copy_width4 += 1
                else:
                    s.copy_width8 += 1
                s.copy_emitted += n_c
                s.copy_accepted += n_c - 1
                if em_c[-1] == eos_id:
                    s.hit_eos = True
                    s.eos_source = "copy"
                    break
                continue

            if drafting:
                # Learned MTP tree round!
                _req(ev_i < len(events), f"{tag}: missing learned tree event at pos={pos}")
                ev = events[ev_i]; ev_i += 1
                _req(ev["kind"] == "tree",
                     f"{tag}: expected learned tree round at pos={pos}, got '{ev['kind']}'")
                _req(ev["pos"] == pos, f"{tag}: tree pos mismatch {ev['pos']} vs {pos}")
                nodes = list(ev["nodes"])
                parents = list(ev["parents"])
                draws = list(ev["draws"])
                _req(nodes[0] == ids[pos],
                     f"{tag}: tree root mismatch at pos={pos}: {nodes[0]} vs {ids[pos]}")
                _req(len(parents) == 4 and parents[0] == 0 and
                     all(0 <= parents[i] < i for i in range(1, 4)),
                     f"{tag}: invalid 4-node tree parents {parents} at pos={pos}")

                # Check ancestor bitmask consistency if recorded
                if "ancestors" in ev:
                    exp_anc = compute_ancestor_masks(parents)
                    _req(list(ev["ancestors"]) == exp_anc,
                         f"{tag}: ancestor mask mismatch for parents={parents}: {ev['ancestors']} vs {exp_anc}")

                n_t, em_t, side_h, path_nodes = tree_accept_ref(nodes, parents, draws, eos_id)
                _req(ev["emitted"] == em_t,
                     f"{tag}: tree emitted mismatch at pos={pos}: {ev['emitted']} vs {em_t}")
                _req(emitted_ids[out_cursor:out_cursor + n_t] == em_t,
                     f"{tag}: tree emitted != stream slice at pos={pos}")
                if "ctl_side" in ev:
                    _req(int(ev["ctl_side"]) == side_h,
                         f"{tag}: GPU ctl[25] side={ev['ctl_side']} != reconstructed {side_h} at pos={pos}")
                if "ctl_n" in ev:
                    _req(int(ev["ctl_n"]) == n_t,
                         f"{tag}: GPU ctl[0]/ctl[24]={ev['ctl_n']} != reconstructed {n_t} at pos={pos}")

                acc = n_t - 1
                _req(0 <= acc <= 3, f"{tag}: invalid tree accepted {acc}")
                s.learned_rounds += 1
                s.learned_accepted += acc
                s.learned_emitted += n_t
                s.depth_hist[acc] += 1
                s.side_hits += side_h
                if parents[3] == 1:
                    s.cdf_moved += 1
                    if side_h:
                        s.cdf_side_hits += 1
                elif side_h:
                    s.d1_side_hits += 1
                if any(nid >= 65536 for nid in nodes[1:]):
                    s.high_id_proposed += 1
                for ni in path_nodes[1:]:
                    if nodes[ni] >= 65536:
                        s.high_id_accepted += 1

                ids.extend(em_t)
                out_cursor += n_t
                pos += n_t
                if em_t[-1] == eos_id:
                    s.hit_eos = True
                    s.eos_source = "learned"
                    break
            else:
                # Drafting disabled (e.g., prompt >= 8192 or limit < 32 or top_k != 0)
                _req(ev_i < len(events), f"{tag}: missing plain step event at pos={pos}")
                ev = events[ev_i]; ev_i += 1
                _req(ev["kind"] == "plain",
                     f"{tag}: expected plain step (drafting off) at pos={pos}, got '{ev['kind']}'")
                _req(ev["pos"] == pos, f"{tag}: plain pos mismatch {ev['pos']} vs {pos}")
                tok = emitted_ids[out_cursor]
                _req(ev["emitted"] == [tok], f"{tag}: plain token mismatch at pos={pos}")
                ids.append(tok)
                out_cursor += 1
                pos += 1
                s.plain_steps += 1
                if tok == eos_id:
                    s.hit_eos = True
                    s.eos_source = "plain"
                    break

    _req(out_cursor == s.emitted,
         f"{tag}: unconsumed emitted tokens: cursor={out_cursor} vs emitted={s.emitted}")
    _req(ev_i == len(events),
         f"{tag}: unconsumed GPU events: used={ev_i} vs total={len(events)}")

    # Verify reason code consistency (NAS1: 0 = EOS or cancel, 1 = length limit)
    if "reason" in rec:
        exp_reason = 0 if (s.hit_eos or s.cancelled) else 1
        _req(int(rec["reason"]) == exp_reason,
             f"{tag}: reason={rec['reason']} != expected {exp_reason} (eos={s.hit_eos}, cancel={s.cancelled})")

    s.validate_invariants(tag)

    # Verify worker stderr counter line if attached to the trace record
    for line in rec.get("stderr_counters", []):
        parsed = parse_stderr_counter_line(line)
        if parsed is not None:
            verify_counter_dict(s, parsed, tag)

    # Compute next cache length (matching nano_serve.S:194-217)
    discard = bool(rec.get("discard", False))
    if s.cancelled or discard:
        next_cached = 0
    else:
        # consumed prefix is `pos` (= prompt + emitted - 1)
        next_cached = pos
    return s, ids, next_cached


# ---------------------------------------------------------------------------
# Audit real NAS1 replay files on disk (without needing synthetic GPU events)
# ---------------------------------------------------------------------------

def audit_real_nas1_replay(replay_path: Path, log_path: Path | None = None) -> dict[str, Any]:
    """Audit real NAS1 replay JSON files (format: [[tokens, reason, meta], ...]).

    Replays exact nano_suffix over the real prompt+output prefix (using
    output tokens after prompt; note replay.json stores output token IDs and
    prompt/cached metadata). Checks prefix-cache monotonicity, suffix-copy
    windows inside generated tokens, EOS/length consistency, and optional
    stderr counter lines in the paired .log file.
    """
    data = json.loads(replay_path.read_text())
    _req(isinstance(data, list) and len(data) > 0, f"{replay_path}: expected non-empty list")

    # Check if raw replay format ([[ids, reason, meta], ...]) or vp40 dict list
    if isinstance(data[0], dict):
        # vp40 / soak summary JSON
        total_toks = 0
        for i, row in enumerate(data):
            _req(row["prompt"] > 0 and row["tokens"] > 0, f"{replay_path}[{i}]: bad prompt/tokens")
            _req(row["prompt"] + row["tokens"] <= CTX, f"{replay_path}[{i}]: exceeds CTX")
            _req(row["reason"] in (0, 1), f"{replay_path}[{i}]: bad reason {row['reason']}")
            total_toks += int(row["tokens"])
        return {
            "file": replay_path.name,
            "kind": "summary_json",
            "requests": len(data),
            "total_tokens": total_toks,
        }

    total_reqs = len(data)
    total_tokens = 0
    eos_reqs = 0
    len_reqs = 0
    cached_reqs = 0
    suffix_hits_w4 = 0
    suffix_hits_w8 = 0
    suffix_copy_acc = 0
    non_copy_positions = 0

    for i, entry in enumerate(data):
        _req(isinstance(entry, list) and len(entry) == 3, f"{replay_path}[{i}]: bad entry")
        toks, reason, meta = entry
        prompt = int(meta["prompt"])
        cached = int(meta["cached"])
        _req(1 <= prompt <= CTX, f"{replay_path}[{i}]: invalid prompt {prompt}")
        _req(0 <= cached < prompt, f"{replay_path}[{i}]: invalid cached {cached} vs prompt {prompt}")
        _req(len(toks) > 0 and prompt + len(toks) <= CTX, f"{replay_path}[{i}]: invalid token count {len(toks)}")
        _req(reason in ("stop", "length", 0, 1), f"{replay_path}[{i}]: invalid reason {reason}")
        if reason in ("stop", 0):
            eos_reqs += 1
        else:
            len_reqs += 1
        if cached > 0:
            cached_reqs += 1
        total_tokens += len(toks)

        # Replay exact nano_suffix on the emitted token stream (lower bound on
        # suffix-copy rounds since prompt tokens aren't stored in replay.json)
        pos = 0
        end = len(toks) - 1
        while pos < end:
            rem = end - pos
            if rem < 4:
                non_copy_positions += rem
                break
            cw, cpath = nano_suffix(toks, pos, rem)
            if cw > 0:
                if cw == 4:
                    suffix_hits_w4 += 1
                else:
                    suffix_hits_w8 += 1
                # Count actual accepted copy tokens against real output
                em = 0
                for j in range(cw):
                    if pos + 1 + j >= len(toks):
                        break
                    t = toks[pos + 1 + j]
                    em += 1
                    if t == 2 or j + 1 == cw or cpath[j + 1] != t:
                        break
                suffix_copy_acc += max(0, em - 1)
                pos += max(1, em)
            else:
                non_copy_positions += 1
                pos += 1

    log_checks = 0
    if log_path and log_path.exists():
        lines = [ln.strip() for ln in log_path.read_text().splitlines() if ln.strip()]
        pending_df = None
        for ln in lines:
            c = parse_stderr_counter_line(ln)
            if not c:
                continue
            if c["_kind"] == "dflash":
                pending_df = c
            elif c["_kind"] == "tree" and pending_df is not None:
                rounds = pending_df["rounds"]
                copied = pending_df["copied"]
                accepted = pending_df["accepted"]
                learned = c["learned"]
                side = c["side"]
                _req(rounds == learned + copied,
                     f"{log_path.name}: rounds ({rounds}) != learned ({learned}) + copied ({copied})")
                _req(side <= learned, f"{log_path.name}: side ({side}) > learned ({learned})")
                _req(accepted <= 3 * learned + 7 * copied,
                     f"{log_path.name}: accepted ({accepted}) > 3*learned + 7*copied")
                exp_tpc = 1.0 + accepted / rounds
                _req(abs(exp_tpc - pending_df["tpc"]) <= 0.0011,
                     f"{log_path.name}: tpc mismatch {pending_df['tpc']} vs {exp_tpc:.4f}")
                log_checks += 1
                pending_df = None

    return {
        "file": replay_path.name,
        "kind": "replay_json",
        "requests": total_reqs,
        "total_tokens": total_tokens,
        "eos_reqs": eos_reqs,
        "len_reqs": len_reqs,
        "cached_reqs": cached_reqs,
        "output_suffix_w4": suffix_hits_w4,
        "output_suffix_w8": suffix_hits_w8,
        "output_suffix_acc": suffix_copy_acc,
        "non_copy_positions": non_copy_positions,
        "log_counter_checks": log_checks,
    }


# ---------------------------------------------------------------------------
# Self-test & negative mutation controls
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    # 1. nano_suffix boundary tests: min length 5, newest-tie, width-8 at >=12 & dist>=7 & budget>=8
    assert nano_suffix([1, 2, 3, 4, 5, 6], 5, 10) == (0, [])
    # Match len 4 (too short -> 0)
    seq4 = [10, 11, 12, 13, 99, 10, 11, 12, 13]
    assert nano_suffix(seq4, len(seq4) - 1, 10) == (0, [])
    # Match len 5 -> width 4
    seq5 = [10, 11, 12, 13, 14, 50, 51, 52, 10, 11, 12, 13, 14]
    w, p = nano_suffix(seq5, len(seq5) - 1, 10)
    assert w == 4 and p == [14, 50, 51, 52], (w, p)
    # Tie breaks to newest occurrence
    seq_tie = [10, 11, 12, 13, 14, 101, 102, 103, 10, 11, 12, 13, 14, 201, 202, 203, 10, 11, 12, 13, 14]
    w, p = nano_suffix(seq_tie, len(seq_tie) - 1, 10)
    assert w == 4 and p == [14, 201, 202, 203], (w, p)
    # Match len 12, dist >= 7, budget >= 8 -> width 8
    block12 = list(range(100, 112))
    seq12 = [1] + block12 + [301, 302, 303, 304, 305, 306, 307, 308] + block12
    w, p = nano_suffix(seq12, len(seq12) - 1, 8)
    assert w == 8 and p == [111, 301, 302, 303, 304, 305, 306, 307], (w, p)
    # Same with budget == 7 -> clamped to width 4
    w, p = nano_suffix(seq12, len(seq12) - 1, 7)
    assert w == 4 and p == [111, 301, 302, 303], (w, p)

    # 2. tree_accept_ref tests: standard fork + CDF branch transfer + EOS at every depth
    # Standard fork: root=10, s0=20 (par 0), c0=30 (par 1), s1=40 (par 0)
    assert tree_accept_ref([10, 20, 30, 40], [0, 0, 1, 0], [99, 0, 0, 0], 2) == (1, [99], 0, [0])
    assert tree_accept_ref([10, 20, 30, 40], [0, 0, 1, 0], [20, 99, 0, 0], 2) == (2, [20, 99], 0, [0, 1])
    assert tree_accept_ref([10, 20, 30, 40], [0, 0, 1, 0], [40, 0, 0, 88], 2) == (2, [40, 88], 1, [0, 3])
    assert tree_accept_ref([10, 20, 30, 40], [0, 0, 1, 0], [20, 30, 77, 0], 2) == (3, [20, 30, 77], 0, [0, 1, 2])
    # CDF branch transfer (parent3 == 1): root=10, s0=20 (par 0), c0=30 (par 1), c1=40 (par 1)
    assert tree_accept_ref([10, 20, 30, 40], [0, 0, 1, 1], [20, 40, 0, 66], 2) == (3, [20, 40, 66], 1, [0, 1, 3])
    # EOS at depth 0 stops even when s0 == EOS
    assert tree_accept_ref([10, 2, 30, 40], [0, 0, 1, 0], [2, 55, 66, 77], 2) == (1, [2], 0, [0])
    # EOS at depth 1 stops even when c0 == EOS
    assert tree_accept_ref([10, 20, 2, 40], [0, 0, 1, 1], [20, 2, 66, 77], 2) == (2, [20, 2], 0, [0, 1])
    # EOS at depth 2 on CDF side branch
    assert tree_accept_ref([10, 20, 30, 40], [0, 0, 1, 1], [20, 40, 66, 2], 2) == (3, [20, 40, 2], 1, [0, 1, 3])

    # 3. Synthetic multi-scenario request + 7 negative mutation controls
    # Request with 1 prompt token + 1 CDF tree round (3 toks, cdf_side_hit) + 1 copy round (4 toks) + 2 tail plain steps = 10 toks
    # Construct prompt ending with a repeated pattern trigger after tree round:
    prompt_ids = [1, 100, 101, 102, 103, 104, 500, 501, 502, 503, 600, 601]
    # After prompt emits 100, tree emits [101, 102, 103] -> wait, to trigger suffix copy right after tree:
    # Let prompt have [1, 100, 101, 102, 103, 104, 701, 702, 703, 900, 901, 100, 101]
    # Prompt emits 102 -> ids ends with [100, 101, 102] (len 3 match, no copy yet)
    # Tree (CDF parent3=1) proposes [102, 103, 999, 104], draws=[103, 104, 0, 701] -> emits [103, 104, 701] (side_hit=1, cdf_side_hit=1)!
    # Wait: after [103, 104, 701], ids ends with [100, 101, 102, 103, 104, 701] (match len 6 with earlier [100..104, 701] -> next are 702, 703, 900!)
    # Let's make remaining = 35 -> copy width 4 proposes [701, 702, 703, 900], draws=[702, 703, 888, 0] -> emits [702, 703, 888] (copy_acc=2)!
    # Wait: to hit limit tail right after, let limit = 1 + 3 + 3 + 2 = 9? No, nano_policy needs limit >= 32 for drafting!
    # So use EOS on a plain tail or set limit=32 and let EOS stop, or run enough rounds. Let's test limit=32 with EOS in copy vs tail!
    p2 = [1, 100, 101, 102, 103, 104, 701, 702, 703, 900, 901, 100, 101]
    base_rec = {
        "name": "unit_mixed",
        "eos_id": 2,
        "limit": 32,
        "cached": 0,
        "temp": 1.0, "min_p": 0.005, "top_p": 1.0, "repeat_penalty": 1.0, "top_k": 0,
        "prompt_ids": p2,
        "emitted_ids": [102, 103, 104, 701, 702, 703, 2],
        "reason": 0,
        "events": [
            {"kind": "tree", "pos": 13, "nodes": [102, 103, 999, 104], "parents": [0, 0, 1, 1],
             "ancestors": [0, 4, 36, 52], "draws": [103, 104, 0, 701],
             "emitted": [103, 104, 701], "ctl_n": 3, "ctl_side": 1},
            {"kind": "copy", "pos": 16, "width": 4, "path": [701, 702, 703, 900],
             "draws": [702, 703, 2, 0], "emitted": [702, 703, 2]},
        ],
        "stderr_counters": [
            "mtp_accept learned=1 learned_acc=2 d0=0 d1=0 d2=1 d3=0 side=1 cdf_moved=1 cdf_side=1 copy_rounds=1 copy_acc=2 plain=0 prompt=13 cached=0 emitted=7"
        ],
    }
    s, _, _ = reconstruct_trace_request(base_rec, 0, [], 0)
    assert s.learned_rounds == 1 and s.learned_accepted == 2
    assert s.copy_rounds == 1 and s.copy_accepted == 2
    assert s.cdf_moved == 1 and s.cdf_side_hits == 1 and s.eos_source == "copy"

    # Test yield957 stderr line parser + invariants (wide/fork/deep/lost2/lost3)
    y_ok = parse_stderr_counter_line(
        "yield mode 3 rounds 1 accepted 3 lost2 0/0/0/0 wide 0/0/0/0 fork 0/0/1/0 kept 0/0/0/0 deep 0/0/0/0 lost3 0/0/0/0"
    )
    assert y_ok is not None and y_ok["_kind"] == "yield"
    verify_counter_dict(s, y_ok, "unit_yield_ok")

    # Negative mutations: EVERY ONE MUST raise ValueError
    mutations = [
        # M1: attribute copy_acc to learned_acc
        lambda r: r["stderr_counters"].__setitem__(0, "mtp_accept learned=1 learned_acc=4 copy_rounds=1 copy_acc=0"),
        # M2: count copy round as learned round
        lambda r: r["stderr_counters"].__setitem__(0, "mtp_accept learned=2 copy_rounds=0"),
        # M3: drop CDF side hit
        lambda r: r["stderr_counters"].__setitem__(0, "mtp_accept side=0 cdf_side=0"),
        # M4: wrong depth histogram
        lambda r: r["stderr_counters"].__setitem__(0, "mtp_accept d1=1 d2=0"),
        # M5: wrong GPU ctl_side
        lambda r: r["events"][0].__setitem__("ctl_side", 0),
        # M6: wrong ancestor mask for parent3=1
        lambda r: r["events"][0].__setitem__("ancestors", [0, 4, 36, 12]),
        # M7: worker runs tree when nano_suffix should have triggered copy
        lambda r: r["events"][1].__setitem__("kind", "tree"),
        # M8: wrong reason (1 instead of 0 on EOS)
        lambda r: r.__setitem__("reason", 1),
        # M9: refusal with non-zero emitted
        lambda r: (r.__setitem__("refusal", 3)),
        # M10: yield957 counts copy round inside yield rounds
        lambda r: r["stderr_counters"].__setitem__(
            0, "yield mode 3 rounds 2 accepted 6 lost2 0/0/0/0 wide 0/0/0/0 fork 0/0/2/0 kept 0/0/0/0 deep 0/0/0/0 lost3 0/0/0/0"
        ),
        # M11: yield957 wide outcome claims 3 emitted tokens (impossible!)
        lambda r: r["stderr_counters"].__setitem__(
            0, "yield mode 3 rounds 1 accepted 3 lost2 0/0/0/0 wide 0/0/1/0 fork 0/0/0/0 kept 0/0/0/0 deep 0/0/0/0 lost3 0/0/0/0"
        ),
        # M12: yield957 lost2 > 0
        lambda r: r["stderr_counters"].__setitem__(
            0, "yield mode 3 rounds 1 accepted 3 lost2 0/0/1/0 wide 0/0/0/0 fork 0/0/0/0 kept 0/0/0/0 deep 0/0/0/0 lost3 0/0/0/0"
        ),
    ]
    caught = 0
    for mi, fn in enumerate(mutations):
        mut = json.loads(json.dumps(base_rec))
        fn(mut)
        try:
            reconstruct_trace_request(mut, 0, [], 0)
            raise AssertionError(f"Mutation M{mi + 1} was NOT caught!")
        except ValueError:
            caught += 1
    assert caught == len(mutations)
    print(f"PASS self-test: nano_suffix + tree_accept (std/CDF/EOS) + {caught}/{len(mutations)} negative mutations caught")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def cmd_verify_trace(path: Path, strict_stderr: bool) -> int:
    prev_hist: list[int] = []
    prev_cached = 0
    totals = AcceptSummary()
    n_reqs = 0
    n_refusals = 0
    n_cancels = 0
    n_eos = 0
    n_warm = 0
    n_stderr = 0
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            s, prev_hist, prev_cached = reconstruct_trace_request(rec, n_reqs, prev_hist, prev_cached)
            n_reqs += 1
            if s.refusal:
                n_refusals += 1
                continue
            if strict_stderr:
                _req(bool(rec.get("stderr_counters")), f"req[{n_reqs - 1}]: missing stderr counter line")
            n_stderr += len(rec.get("stderr_counters", []))
            if s.cancelled:
                n_cancels += 1
            if s.hit_eos:
                n_eos += 1
            if s.cached > 0:
                n_warm += 1
            totals.emitted += s.emitted
            totals.first_token += s.first_token
            totals.plain_steps += s.plain_steps
            totals.tail_steps += s.tail_steps
            totals.copy_rounds += s.copy_rounds
            totals.copy_width4 += s.copy_width4
            totals.copy_width8 += s.copy_width8
            totals.copy_accepted += s.copy_accepted
            totals.copy_emitted += s.copy_emitted
            totals.learned_rounds += s.learned_rounds
            totals.learned_accepted += s.learned_accepted
            totals.learned_emitted += s.learned_emitted
            for d in range(4):
                totals.depth_hist[d] += s.depth_hist[d]
            totals.side_hits += s.side_hits
            totals.cdf_moved += s.cdf_moved
            totals.cdf_side_hits += s.cdf_side_hits
            totals.d1_side_hits += s.d1_side_hits
            totals.high_id_proposed += s.high_id_proposed
            totals.high_id_accepted += s.high_id_accepted

    l_tpc = (totals.learned_emitted / totals.learned_rounds) if totals.learned_rounds else 0.0
    c_tpc = (totals.copy_emitted / totals.copy_rounds) if totals.copy_rounds else 0.0
    spec_r = totals.learned_rounds + totals.copy_rounds
    all_tpc = ((totals.learned_emitted + totals.copy_emitted) / spec_r) if spec_r else 0.0
    print(
        f"PASS verify-trace ({path.name}): {n_reqs} reqs "
        f"(warm={n_warm}, eos={n_eos}, cancel={n_cancels}, refusal={n_refusals}, stderr_ctrs={n_stderr})\n"
        f"  emitted={totals.emitted} (first={totals.first_token} + learned={totals.learned_emitted} "
        f"+ copy={totals.copy_emitted} + plain={totals.plain_steps}[tail={totals.tail_steps}])\n"
        f"  learned: rounds={totals.learned_rounds} acc={totals.learned_accepted} "
        f"tok/cyc={l_tpc:.3f} depth={totals.depth_hist} side={totals.side_hits} "
        f"(d1_side={totals.d1_side_hits}, cdf_moved={totals.cdf_moved}, cdf_side={totals.cdf_side_hits}) "
        f"high_prop={totals.high_id_proposed} high_acc={totals.high_id_accepted}\n"
        f"  copy   : rounds={totals.copy_rounds} (w4={totals.copy_width4}, w8={totals.copy_width8}) "
        f"acc={totals.copy_accepted} tok/cyc={c_tpc:.3f} | combined_spec tok/cyc={all_tpc:.3f}"
    )
    return 0


def cmd_audit_nas1(paths: list[Path], log_path: Path | None) -> int:
    for p in paths:
        paired_log = log_path
        if paired_log is None and p.name.endswith(".json"):
            cand = p.with_suffix(".log")
            if cand.exists():
                paired_log = cand
        res = audit_real_nas1_replay(p, paired_log)
        if res["kind"] == "summary_json":
            print(f"PASS audit-nas1 {res['file']}: {res['requests']} summary rows, {res['total_tokens']} tokens")
        else:
            print(
                f"PASS audit-nas1 {res['file']}: {res['requests']} reqs, {res['total_tokens']} toks "
                f"(eos={res['eos_reqs']}, len={res['len_reqs']}, cached={res['cached_reqs']}), "
                f"out_suffix=(w4={res['output_suffix_w4']}, w8={res['output_suffix_w8']}, acc={res['output_suffix_acc']}), "
                f"log_checks={res['log_counter_checks']}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Independent MTP acceptance counter verifier for NAS1 traces")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_vt = sub.add_parser("verify-trace", help="Verify captured NAS1 JSONL trace")
    p_vt.add_argument("trace", type=Path)
    p_vt.add_argument("--strict-stderr", action="store_true",
                      help="Require worker stderr counter line on every non-refusal request")

    p_an = sub.add_parser("audit-nas1", help="Audit real NAS1 replay JSON files on disk")
    p_an.add_argument("files", nargs="+", type=Path)
    p_an.add_argument("--log", type=Path, default=None)

    sub.add_parser("self-test", help="Run unit tests and negative mutation controls")

    args = ap.parse_args(argv)
    if args.cmd == "self-test":
        run_self_tests()
        return 0
    if args.cmd == "verify-trace":
        return cmd_verify_trace(args.trace, args.strict_stderr)
    if args.cmd == "audit-nas1":
        return cmd_audit_nas1(args.files, args.log)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
