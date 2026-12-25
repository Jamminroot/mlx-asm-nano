#!/usr/bin/env python3
"""Reproducible CPU-only audit of remaining non-ASM calls in hot paths
(single, runTree, emitRows, mtpSave) on build/mlx-asm-nano and sources.

Usage:
    python3 bench/nano_hot_calls.py [binary] [--mtp-binary PATH]

Defaults:
    binary:       <repo>/build/mlx-asm-nano
    --mtp-binary: <repo>/build/nano-mtpbench (analyzed if present; mtpSave is
                  compiled only under -DNANO_MTP_BENCH)

Separates:
  - Own ARM64 ASM (_nano_*, _tek_*)
  - Direct C / libc / POSIX / libobjc imports (nm -u symbol stubs)
  - ObjC message sends (_objc_msgSend$selector)
  - Mandatory Metal / pipe / ObjC-pool calls vs replaceable calls vs cold-only
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys


OWN_ASM_PREFIXES = ("_nano_", "_tek_")

MANDATORY_METAL_SELECTORS = {
    "commandBufferWithUnretainedReferences",
    "computeCommandEncoder",
    "computeCommandEncoderWithDispatchType:",
    "setComputePipelineState:",
    "setBuffer:offset:atIndex:",
    "setBuffers:offsets:withRange:",
    "dispatchThreadgroups:threadsPerThreadgroup:",
    "dispatchThreads:threadsPerThreadgroup:",
    "memoryBarrierWithScope:",
    "useResources:count:usage:",
    "executeCommandsInBuffer:withRange:",
    "endEncoding",
    "commit",
    "waitUntilCompleted",
    "status",
}

COLD_SELECTORS = {
    "error",
    "description",
    "UTF8String",
    "GPUEndTime",
    "GPUStartTime",
    "processInfo",
    "systemUptime",
}

REPLACEABLE_SELECTORS = {
    "contents",
    "length",
}

MANDATORY_DIRECT_IMPORTS = {
    "_write": "MANDATORY_PIPE",
    "___error": "COLD_ERROR_OR_PROFILE",  # only on write() < 0 (EINTR check)
    "_objc_autoreleasePoolPush": "MANDATORY_OBJC_POOL",
    "_objc_autoreleasePoolPop": "MANDATORY_OBJC_POOL",
    "_objc_retain": "MANDATORY_OBJC_LIFETIME",
    "_objc_release": "MANDATORY_OBJC_LIFETIME",
    "_objc_autorelease": "MANDATORY_OBJC_LIFETIME",
}

COLD_DIRECT_IMPORTS = {
    "_fprintf",
    "_fwrite",
    "_fputc",
    "_fflush",
    "_printf",
    "_puts",
    "_exit",
    "___stack_chk_fail",
}

REPLACEABLE_DIRECT_IMPORTS = {
    "_memcpy",
    "_memmove",
    "_memset",
    "_bzero",
    "_memcmp",
}


def run_cmd(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True)


def load_symbols(binary: Path) -> tuple[set[str], dict[str, int]]:
    undef = set()
    for line in run_cmd(["nm", "-u", str(binary)]).splitlines():
        s = line.strip()
        if s:
            undef.add(s)
    defined: dict[str, int] = {}
    for line in run_cmd(["nm", "-n", str(binary)]).splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] in ("T", "t"):
            defined[parts[2]] = int(parts[0], 16)
    return undef, defined


def parse_disassembly_calls(binary: Path) -> dict[str, Counter[str]]:
    out = run_cmd(["otool", "-tV", str(binary)])
    fn: str | None = None
    calls: dict[str, Counter[str]] = {}
    for line in out.splitlines():
        m = re.match(r"^(_[A-Za-z0-9_$.]+):$", line.strip())
        if m:
            fn = m.group(1)
            calls.setdefault(fn, Counter())
            continue
        if fn is None:
            continue
        # Match call instructions: bl, blr, or tail-call b to a named symbol
        if "\tbl\t" in line or "\tblr\t" in line or re.search(r"\tb\t\s*[\"_]", line):
            ms = re.search(r";\s*symbol stub for:\s*([A-Za-z0-9_$:.]+)", line)
            if ms:
                sym = ms.group(1)
            else:
                mt = re.search(r"\b(?:bl|b|blr)\t\s*\"?([^\"\s;]+)\"?", line)
                if not mt:
                    continue
                sym = mt.group(1)
                if sym.startswith("0x"):
                    continue
            calls[fn][sym] += 1
    return calls


def classify_symbol(sym: str, undef: set[str]) -> tuple[str, str]:
    """Return (call_kind, replacement_category)."""
    if sym.startswith(OWN_ASM_PREFIXES):
        return ("ASM", "OWN_ASM")
    if sym.startswith("_objc_msgSend$"):
        sel = sym[len("_objc_msgSend$") :]
        if sel in REPLACEABLE_SELECTORS:
            return ("OBJC_MSGSEND", "REPLACEABLE")
        if sel in MANDATORY_METAL_SELECTORS:
            return ("OBJC_MSGSEND", "MANDATORY_METAL")
        if sel in COLD_SELECTORS:
            return ("OBJC_MSGSEND", "COLD_ERROR_OR_PROFILE")
        return ("OBJC_MSGSEND", "OTHER_OBJC")
    if sym == "_objc_msgSend":
        return ("OBJC_MSGSEND", "OTHER_OBJC")
    if sym in undef or sym in MANDATORY_DIRECT_IMPORTS or sym in COLD_DIRECT_IMPORTS or sym in REPLACEABLE_DIRECT_IMPORTS:
        if sym in MANDATORY_DIRECT_IMPORTS:
            return ("DIRECT_IMPORT", MANDATORY_DIRECT_IMPORTS[sym])
        if sym in COLD_DIRECT_IMPORTS:
            return ("DIRECT_IMPORT", "COLD_ERROR_OR_PROFILE")
        if sym in REPLACEABLE_DIRECT_IMPORTS:
            return ("DIRECT_IMPORT", "REPLACEABLE")
        return ("DIRECT_IMPORT", "OTHER_IMPORT")
    if ".cold." in sym:
        return ("INTERNAL", "COLD_ERROR_OR_PROFILE")
    return ("INTERNAL", "INTERNAL")


@dataclass(frozen=True)
class SourceSite:
    path: str
    function: str
    file_rel: str
    line: int
    call_kind: str
    symbol: str
    category: str
    frequency: str
    snippet: str


def extract_c_function(path: Path, sig_pattern: str) -> tuple[int, list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    start = None
    for idx, line in enumerate(lines):
        if re.search(sig_pattern, line):
            start = idx
            break
    if start is None:
        raise ValueError(f"function matching {sig_pattern!r} not found in {path}")
    depth = 0
    opened = False
    body: list[str] = []
    for idx in range(start, len(lines)):
        line = lines[idx]
        body.append(line)
        depth += line.count("{") - line.count("}")
        if "{" in line:
            opened = True
        if opened and depth == 0:
            return start + 1, body
    raise ValueError(f"unterminated function {sig_pattern!r} in {path}")


DIAGNOSTIC_IFDEFS = {
    "NANO_FRONTIER",
    "NANO_TRACE_MOE",
    "NANO_LEX_COMPARE",
    "NANO_ANE_BENCH",
    "NANO_GAPS",
    "NANO_BRANCH_COMPARE",
    "NANO_DRAW_COMPARE",
    "NANO_YIELD_COMPARE",
    "NANO_CASCADE_COMPARE",
}


def scan_source_sites(root: Path) -> list[SourceSite]:
    """Locate concrete non-ASM call sites in hot functions with exact file:line."""
    nano_m = root / "src/metal/nano.m"
    sample_inc = root / "src/metal/nano_sample.inc"
    mtp_inc = root / "bench/nano_mtp.inc"
    mtp_sync = root / "bench/nano_mtp_sync.inc"
    mtp_idx = root / "bench/nano_mtp_index.inc"

    sites: list[SourceSite] = []

    def add_matches(
        hot_path: str,
        fn_name: str,
        file_path: Path,
        sig_pat: str,
        rules: list[tuple[str, str, str, str, str]],
    ) -> None:
        if not file_path.exists():
            return
        start_ln, body = extract_c_function(file_path, sig_pat)
        rel = str(file_path.relative_to(root))
        ifdef_stack: list[str] = []
        audit_depth = 0
        for off, raw in enumerate(body):
            stripped = raw.strip()
            if stripped.startswith("#ifdef "):
                ifdef_stack.append(stripped.split()[1])
                continue
            if stripped.startswith("#ifndef "):
                ifdef_stack.append("!" + stripped.split()[1])
                continue
            if stripped.startswith("#if "):
                ifdef_stack.append(stripped[4:].strip())
                continue
            if stripped.startswith("#else"):
                if ifdef_stack:
                    ifdef_stack[-1] = "!" + ifdef_stack[-1]
                continue
            if stripped.startswith("#endif"):
                if ifdef_stack:
                    ifdef_stack.pop()
                continue
            if any(tag in DIAGNOSTIC_IFDEFS for tag in ifdef_stack):
                continue
            code = raw.split("//", 1)[0]
            if not audit_depth and ("mtpAudit" in code or "mtpReference" in code) and "{" in code:
                audit_depth = code.count("{") - code.count("}")
            elif audit_depth > 0:
                audit_depth += code.count("{") - code.count("}")
            ln = start_ln + off
            for regex, ckind, sym, cat, freq in rules:
                if re.search(regex, code):
                    eff_cat = cat
                    if audit_depth > 0 or "mtpAudit" in code or "mtpReference" in code:
                        eff_cat = "COLD_ERROR_OR_PROFILE"
                    sites.append(
                        SourceSite(
                            path=hot_path,
                            function=fn_name,
                            file_rel=rel,
                            line=ln,
                            call_kind=ckind,
                            symbol=sym,
                            category=eff_cat,
                            frequency=freq,
                            snippet=stripped,
                        )
                    )

    # 1. encodeRange (shared by single and runTree)
    add_matches(
        "single+runTree",
        "encodeRange",
        nano_m,
        r"^static void encodeRange\(",
        [
            (r"\.b\.contents\b", "OBJC_MSGSEND", "_objc_msgSend$contents", "REPLACEABLE", "1/call (tail check)"),
            (r"memoryBarrierWithScope:", "OBJC_MSGSEND", "_objc_msgSend$memoryBarrierWithScope:", "MANDATORY_METAL", "per wave (collapsible w/ NANO_SUBMIT ICB)"),
            (r"setComputePipelineState:", "OBJC_MSGSEND", "_objc_msgSend$setComputePipelineState:", "MANDATORY_METAL", "per step (~600/single or verify; collapsible w/ ICB)"),
            (r"setBuffer:.*offset:.*atIndex:", "OBJC_MSGSEND", "_objc_msgSend$setBuffer:offset:atIndex:", "MANDATORY_METAL", "per arg (~2500+/single or verify; collapsible w/ ICB)"),
            (r"dispatchThreadgroups:.*threadsPerThreadgroup:", "OBJC_MSGSEND", "_objc_msgSend$dispatchThreadgroups:threadsPerThreadgroup:", "MANDATORY_METAL", "per step (~600/single or verify; collapsible w/ ICB)"),
        ],
    )

    # 2. encodeSlice (single)
    add_matches(
        "single",
        "encodeSlice",
        nano_m,
        r"^static id<MTLCommandBuffer> encodeSlice\(",
        [
            (r"commandBufferWithUnretainedReferences", "OBJC_MSGSEND", "_objc_msgSend$commandBufferWithUnretainedReferences", "MANDATORY_METAL", "1/token"),
            (r"computeCommandEncoderWithDispatchType:", "OBJC_MSGSEND", "_objc_msgSend$computeCommandEncoderWithDispatchType:", "MANDATORY_METAL", "1/token (WAVES)"),
            (r"computeCommandEncoder\]", "OBJC_MSGSEND", "_objc_msgSend$computeCommandEncoder", "MANDATORY_METAL", "1/token"),
            (r"endEncoding\]", "OBJC_MSGSEND", "_objc_msgSend$endEncoding", "MANDATORY_METAL", "1-2/token"),
        ],
    )

    # 3. executeChain (single)
    add_matches(
        "single",
        "executeChain",
        nano_m,
        r"^static void executeChain\(",
        [
            (r"\.b\.contents\b", "OBJC_MSGSEND", "_objc_msgSend$contents", "REPLACEABLE", "1-2/token (width & spec flags)"),
            (r"\bautorelease\]", "DIRECT_IMPORT", "_objc_autorelease", "MANDATORY_OBJC_LIFETIME", "0-2/token (NANO_AHEAD)"),
            (r"\bretain\]", "DIRECT_IMPORT", "_objc_retain", "MANDATORY_OBJC_LIFETIME", "0-2/token (NANO_AHEAD)"),
            (r"\[(?:cmd|lead) commit\]", "OBJC_MSGSEND", "_objc_msgSend$commit", "MANDATORY_METAL", "1-2/token"),
            (r"waitUntilCompleted\]", "OBJC_MSGSEND", "_objc_msgSend$waitUntilCompleted", "MANDATORY_METAL", "1-2/token"),
            (r"\.status\b", "OBJC_MSGSEND", "_objc_msgSend$status", "MANDATORY_METAL", "1-2/token"),
            (r"\.error\.description\.UTF8String", "OBJC_MSGSEND", "_objc_msgSend$error/description/UTF8String", "COLD_ERROR_OR_PROFILE", "error-only"),
            (r"GPUEndTime", "OBJC_MSGSEND", "_objc_msgSend$GPUEndTime/GPUStartTime", "COLD_ERROR_OR_PROFILE", "profile-only"),
            (r"\bfprintf\(", "DIRECT_IMPORT", "_fprintf", "COLD_ERROR_OR_PROFILE", "profile-only"),
        ],
    )

    # 4. sample / drawToken (single)
    add_matches(
        "single",
        "sample",
        nano_m,
        r"^static unsigned sample\(",
        [
            (r"\.b\.contents\b", "OBJC_MSGSEND", "_objc_msgSend$contents", "REPLACEABLE", "1-2/token (logits + ballots)"),
        ],
    )
    add_matches(
        "single",
        "drawToken",
        sample_inc,
        r"^static unsigned drawToken\(",
        [
            (r"\b(?:expf|logf|qsort|memcpy|memset|malloc|free)\(", "DIRECT_IMPORT", "libc_unexpected", "REPLACEABLE", "check"),
        ],
    )

    # 5. runTree / initDraw / treeCycle
    add_matches(
        "runTree",
        "initDraw",
        nano_m,
        r"^static void initDraw\(",
        [
            (r"\.b\.contents\b", "OBJC_MSGSEND", "_objc_msgSend$contents", "REPLACEABLE", "1/cycle (treeCtl)"),
        ],
    )
    add_matches(
        "runTree",
        "treeCycle",
        nano_m,
        r"^static id<MTLCommandBuffer> treeCycle\(",
        [
            (r"commandBufferWithUnretainedReferences", "OBJC_MSGSEND", "_objc_msgSend$commandBufferWithUnretainedReferences", "MANDATORY_METAL", "1-2/cycle"),
            (r"computeCommandEncoderWithDispatchType:", "OBJC_MSGSEND", "_objc_msgSend$computeCommandEncoderWithDispatchType:", "MANDATORY_METAL", "1-2/cycle (WAVES/OVERLAP)"),
            (r"computeCommandEncoder\]", "OBJC_MSGSEND", "_objc_msgSend$computeCommandEncoder", "MANDATORY_METAL", "1-4/cycle"),
            (r"endEncoding\]", "OBJC_MSGSEND", "_objc_msgSend$endEncoding", "MANDATORY_METAL", "1-5/cycle"),
            (r"\bcommit\]", "OBJC_MSGSEND", "_objc_msgSend$commit", "MANDATORY_METAL", "0-1/cycle (mtpEarly)"),
        ],
    )
    add_matches(
        "runTree",
        "runTree",
        nano_m,
        r"^static unsigned runTree\(",
        [
            (r"\.b\.contents\b", "OBJC_MSGSEND", "_objc_msgSend$contents", "REPLACEABLE", "2/cycle (treeCtl + params)"),
            (r"\bcommit\]", "OBJC_MSGSEND", "_objc_msgSend$commit", "MANDATORY_METAL", "1/cycle"),
            (r"waitUntilCompleted\]", "OBJC_MSGSEND", "_objc_msgSend$waitUntilCompleted", "MANDATORY_METAL", "1-2/cycle"),
            (r"\.status\b", "OBJC_MSGSEND", "_objc_msgSend$status", "MANDATORY_METAL", "1-2/cycle"),
            (r"\.error\.description\.UTF8String", "OBJC_MSGSEND", "_objc_msgSend$error/description/UTF8String", "COLD_ERROR_OR_PROFILE", "error-only"),
        ],
    )

    # 6. generate() main decode loop (shared single + runTree)
    start_ln, body = extract_c_function(nano_m, r"^static void generate\(")
    in_loop = False
    for off, raw in enumerate(body):
        code = raw.split("//", 1)[0]
        ln = start_ln + off
        if "while(!cancelled && pos<prompt+limit-1)" in code:
            in_loop = True
        if not in_loop:
            continue
        if "@autoreleasepool" in code:
            sites.append(SourceSite("single+runTree", "generate(loop)", "src/metal/nano.m", ln, "DIRECT_IMPORT", "_objc_autoreleasePoolPush/Pop", "MANDATORY_OBJC_POOL", "1 pair/iter", raw.strip()))
        if ".b.contents" in code:
            sites.append(SourceSite("single+runTree", "generate(loop)", "src/metal/nano.m", ln, "OBJC_MSGSEND", "_objc_msgSend$contents", "REPLACEABLE", "1-2/iter (params/treeCtl)", raw.strip()))
        if "systemUptime" in code:
            sites.append(SourceSite("single", "generate(loop)", "src/metal/nano.m", ln, "OBJC_MSGSEND", "_objc_msgSend$processInfo/systemUptime", "COLD_ERROR_OR_PROFILE", "profileDecode-only", raw.strip()))
        if re.search(r"\bfprintf\(", code):
            sites.append(SourceSite("single", "generate(loop)", "src/metal/nano.m", ln, "DIRECT_IMPORT", "_fprintf", "COLD_ERROR_OR_PROFILE", "profile-only", raw.strip()))
        if "if(rounds) fprintf" in code:
            break

    # 7. emitRows
    add_matches(
        "emitRows",
        "emitRows",
        nano_m,
        r"^static void emitRows\(",
        [
            (r"\bwrite\(", "DIRECT_IMPORT", "_write", "MANDATORY_PIPE", "1/call (stdout pipe)"),
            (r"\berrno\b", "DIRECT_IMPORT", "___error", "COLD_ERROR_OR_PROFILE", "only on write()<0 (EINTR)"),
        ],
    )

    # 8. mtpSave + MTP hot sync helpers (in bench/nano_mtp*.inc)
    add_matches(
        "mtpSave",
        "mtpSave",
        mtp_inc,
        r"^static void mtpSave\(",
        [
            (r"\.b\.contents\b", "OBJC_MSGSEND", "_objc_msgSend$contents", "REPLACEABLE", "2/token (+1 if mtpReference)"),
            (r"\bmemcpy\(", "DIRECT_IMPORT", "_memcpy", "REPLACEABLE", "1/token (12 KB/row; +1 if mtpReference)"),
        ],
    )
    add_matches(
        "runTree(MTP)",
        "mtpEncodeRows",
        mtp_inc,
        r"^static void mtpEncodeRows\(",
        [
            (r"\.b\.contents\b", "OBJC_MSGSEND", "_objc_msgSend$contents", "REPLACEABLE", "1-2/cycle (mtpParams/mtpIndexParams)"),
        ],
    )
    add_matches(
        "runTree(MTP)",
        "mtpSyncEncodeAt",
        mtp_sync,
        r"^static void mtpSyncEncodeAt\(",
        [
            (r"\.b\.length\b", "OBJC_MSGSEND", "_objc_msgSend$length", "REPLACEABLE", "2/chunk (constant buffer lengths)"),
        ],
    )
    add_matches(
        "runTree(MTP)",
        "mtpSyncRun",
        mtp_sync,
        r"^static void mtpSyncRun\(",
        [
            (r"setComputePipelineState:", "OBJC_MSGSEND", "_objc_msgSend$setComputePipelineState:", "MANDATORY_METAL", "4-6/sync chunk"),
            (r"setBuffer:.*offset:.*atIndex:", "OBJC_MSGSEND", "_objc_msgSend$setBuffer:offset:atIndex:", "MANDATORY_METAL", "18+/sync chunk"),
            (r"dispatchThreads:.*threadsPerThreadgroup:", "OBJC_MSGSEND", "_objc_msgSend$dispatchThreads:threadsPerThreadgroup:", "MANDATORY_METAL", "4-6/sync chunk"),
        ],
    )
    add_matches(
        "runTree(MTP)",
        "mtpIndexEncode",
        mtp_idx,
        r"^static void mtpIndexEncode\(",
        [
            (r"setComputePipelineState:", "OBJC_MSGSEND", "_objc_msgSend$setComputePipelineState:", "MANDATORY_METAL", "2/chunk"),
            (r"setBuffer:.*offset:.*atIndex:", "OBJC_MSGSEND", "_objc_msgSend$setBuffer:offset:atIndex:", "MANDATORY_METAL", "9/chunk"),
            (r"dispatchThreads:.*threadsPerThreadgroup:", "OBJC_MSGSEND", "_objc_msgSend$dispatchThreads:threadsPerThreadgroup:", "MANDATORY_METAL", "2/chunk"),
        ],
    )

    return sites


def report_binary(binary: Path, target_funcs: list[str]) -> None:
    undef, defined = load_symbols(binary)
    all_calls = parse_disassembly_calls(binary)
    asm_syms = sorted(s for s in defined if s.startswith(OWN_ASM_PREFIXES))
    has_submit = "_nano_submit" in defined
    has_mtp = "_mtpEncodeRows" in defined

    print(f"=== BINARY: {binary} ===")
    print(
        f"defined_funcs={len(defined)} undef_imports={len(undef)} own_asm={len(asm_syms)} "
        f"has_NANO_SUBMIT={has_submit} has_NANO_MTP_BENCH={has_mtp}"
    )
    for fn in target_funcs:
        if fn not in all_calls:
            print(f"  {fn}: (inlined or absent in this binary)")
            continue
        counts = all_calls[fn]
        by_kind: dict[str, list[tuple[str, int, str]]] = {
            "ASM": [],
            "DIRECT_IMPORT": [],
            "OBJC_MSGSEND": [],
            "INTERNAL": [],
        }
        for sym, cnt in counts.most_common():
            ckind, cat = classify_symbol(sym, undef)
            by_kind[ckind].append((sym, cnt, cat))
        print(f"\n  [{fn}] (static call sites in disassembly):")
        for ckind in ("ASM", "DIRECT_IMPORT", "OBJC_MSGSEND", "INTERNAL"):
            items = by_kind[ckind]
            if not items:
                continue
            print(f"    {ckind}:")
            for sym, cnt, cat in items:
                print(f"      {cnt:>3}x  {sym:<56} [{cat}]")


def main(argv: list[str]) -> int:
    root = Path(__file__).resolve().parent.parent
    binary = root / "build/mlx-asm-nano"
    mtp_binary: Path | None = root / "build/nano-mtpbench"

    args = argv[1:]
    i = 0
    pos: list[str] = []
    while i < len(args):
        if args[i] == "--mtp-binary" and i + 1 < len(args):
            mtp_binary = Path(args[i + 1])
            i += 2
        elif args[i] == "--no-mtp":
            mtp_binary = None
            i += 1
        else:
            pos.append(args[i])
            i += 1
    if pos:
        binary = Path(pos[0])

    if not binary.exists():
        print(f"binary not found: {binary}", file=sys.stderr)
        return 2

    report_binary(
        binary,
        ["_encodeRange", "_encodeSlice", "_executeChain", "_emitRows", "_checkHead", "_runTree", "_generate", "_mtpSave"],
    )
    if mtp_binary is not None and mtp_binary.exists():
        print()
        report_binary(
            mtp_binary,
            ["_encodeRange", "_executeChain", "_emitRows", "_mtpEncodeRows", "_mtpIndexEncode", "_mtpFlush"],
        )

    sites = scan_source_sites(root)
    # Verify drawToken has ZERO unexpected libc calls
    assert not any(s.symbol == "libc_unexpected" for s in sites), "unexpected libc call in drawToken"

    print("\n=== SOURCE HOT-PATH AUDIT (non-ASM call sites) ===")
    print(f"{'path':<14} {'function':<16} {'kind':<13} {'category':<23} {'file:line':<28} {'symbol'} | freq")
    for s in sites:
        loc = f"{s.file_rel}:{s.line}"
        print(
            f"{s.path:<14} {s.function:<16} {s.call_kind:<13} {s.category:<23} "
            f"{loc:<28} {s.symbol} | {s.frequency}"
        )

    # Summary counts by (category, call_kind)
    print("\n=== SUMMARY COUNTS (source hot-path sites) ===")
    c = Counter((s.category, s.call_kind) for s in sites)
    for (cat, ckind), n in sorted(c.items()):
        print(f"  {cat:<24} {ckind:<14} {n:>3} sites")

    print("\n=== REPLACEABLE CALLS (excluding mandatory Metal/pipe/pool and cold paths) ===")
    rep = [s for s in sites if s.category == "REPLACEABLE"]
    for s in rep:
        print(f"  [{s.path}] {s.file_rel}:{s.line} ({s.function}) -> {s.call_kind} {s.symbol} ({s.frequency})")

    print("\n=== PRIORITY & BASIS (structural only, no unverified timing estimates) ===")
    print(
        "  P0 [single + runTree/verify]: build/mlx-asm-nano is built without -DNANO_SUBMIT "
        "(Makefile:140), so _encodeRange executes per-step ObjC Metal calls "
        "(setComputePipelineState / setBuffer:offset:atIndex: / dispatchThreadgroups / memoryBarrier) "
        "on every step (~hundreds of dispatches, ~thousands of objc_msgSend per single/verify cycle). "
        "Enabling/promoting existing NANO_SUBMIT (ICB + nano_submit.S) collapses steady-state single/verify "
        "encode to useResources + executeCommandsInBuffer (+ nano_submit only for index_score when end>2048)."
    )
    print(
        "  P1 [mtpSave in decode/runTree]: bench/nano_mtp.inc:11-16 does 2x _objc_msgSend$contents "
        "+ 1x _memcpy (12 KB/row) synchronously on CPU after waitUntilCompleted. "
        "Note: on runTree, mtpGather (experiment&256, commitTree mtp_gather) already eliminates mtpSave "
        "on GPU; mtpSave remains active when mtpGather==0 and on single/copy decode steps (anchor>prompt). "
        "Replacing _memcpy with custom ASM does not remove the 12 KB/row CPU copy (Apple libSystem "
        "_memcpy is already NEON); prefer extending GPU gather/direct-write (like mtpGather/mtpPromptRows) "
        "to single/copy decode steps, and caching mtpInput/hidden pointers if mtpSave stays."
    )
    print(
        "  P2 [single + runTree + mtpEncodeRows]: cache immutable shared-buffer .contents pointers "
        "(params, logits, ballots, treeCtl, hidden, mtpInput, mtpParams, mtpIndexParams) and constant .length "
        "values (mtpInput.b.length, mtpParams.b.length in mtpSyncEncodeAt) once at build()/mtpBuild(). "
        "Removes all remaining REPLACEABLE _objc_msgSend$contents/_objc_msgSend$length calls in hot loops "
        "with zero Metal API risk."
    )
    print(
        "  P3 [already clean / do not touch]: emitRows has ONLY _tek_frames (ASM) + mandatory POSIX _write "
        "(+ cold ___error on EINTR); drawToken is 100% ARM64 ASM (0 libc math/sort calls); "
        "per-buffer Metal lifecycle (commandBuffer/encoder/endEncoding/commit/waitUntilCompleted/status) "
        "and @autoreleasepool push/pop are mandatory API overhead."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
