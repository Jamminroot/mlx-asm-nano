#!/usr/bin/env python3
"""Reproducible CPU-only import call-site audit for `make nano`.

Compiles `src/metal/nano.m` + `$(make -s nano-asm-sources)` into an isolated
temporary directory with `-g -O3` (leaving `build/` and all repo files untouched),
builds a `.dSYM`, disassembles with `otool -tV`, resolves full inline call stacks
via `atos -fullPath -i`, and reports every call site of memory/string imports
(`_memcpy`, `_memset`, `_memcmp`, `_memmove`, `_bzero`, `___memcpy_chk`,
`___memmove_chk`, `___memset_chk`, `_memset_pattern*`, `_strcmp`, etc.)
grouped into NON_TEST, STARTUP_COMPAT, and TEST_CHECK.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

MEM_EXACT: Set[str] = {
    "_memcpy",
    "_memmove",
    "_memset",
    "_memcmp",
    "_memchr",
    "_memrchr",
    "_bzero",
    "_bcmp",
    "_bcopy",
    "___memcpy_chk",
    "___memmove_chk",
    "___memset_chk",
    "___bzero",
    "_memset_pattern4",
    "_memset_pattern8",
    "_memset_pattern16",
    "_memset_s",
}

STR_EXACT: Set[str] = {
    "_strcmp",
    "_strncmp",
    "_strlen",
    "_strnlen",
    "_strcpy",
    "_strncpy",
    "_strlcpy",
    "_strcat",
    "_strncat",
    "_strlcat",
    "_strchr",
    "_strrchr",
    "_strstr",
    "_strdup",
    "___strcpy_chk",
    "___strncpy_chk",
    "___strcat_chk",
    "___strlcpy_chk",
    "___strlcat_chk",
    "___snprintf_chk",
    "___sprintf_chk",
    "_snprintf",
    "_sprintf",
    "_vsnprintf",
}

STARTUP_COMPAT_FUNCS: Set[str] = {
    "sparseCompatible",
    "byteUpCompatible",
}

NON_TEST_CHECK_FUNCS: Set[str] = {
    "checkCompleted",
}

STUB_CALL_RE = re.compile(
    r"^([0-9a-f]{16})\s+(bl|b|b\.[a-z]+)\s+0x[0-9a-f]+\s+;\s+symbol stub for:\s+(\S+)"
)
GOT_REF_RE = re.compile(
    r"^([0-9a-f]{16})\s+([a-z0-9.]+)\s+.*?;\s+literal pool symbol address:\s+(\S+)"
)
FUNC_HDR_RE = re.compile(r"^([^\s:]+):$")
ATOS_FRAME_RE = re.compile(r"^(.*?)\s+\(in [^)]+\)\s+\((.+):(\d+)\)$")


@dataclass
class Frame:
    func: str
    file: str
    line: int


@dataclass
class CallSite:
    addr: str
    op: str
    symbol: str
    family: str          # "mem" | "str" | "other"
    bucket: str          # "NON_TEST" | "STARTUP_COMPAT" | "TEST_CHECK"
    origin: str          # "explicit" | "compiler-emitted" | "asm" | "unknown"
    enclosing_sym: str
    frames: List[Frame]
    source_line: str


def classify_family(sym: str) -> str:
    if sym in MEM_EXACT or re.match(r"^_+(mem|bzero|bcmp|bcopy)", sym):
        return "mem"
    if sym in STR_EXACT or re.match(r"^_+(str|v?sn?printf)", sym):
        return "str"
    return "other"


def is_test_frame(frame: Frame) -> bool:
    if frame.func in STARTUP_COMPAT_FUNCS:
        return False
    if frame.func in NON_TEST_CHECK_FUNCS:
        return False
    if frame.file.endswith("nano_checks.inc"):
        return True
    if frame.func == "tailCheck":
        return True
    if re.match(r"^(test|check)[A-Z_]", frame.func):
        return True
    return False


def classify_bucket(frames: Sequence[Frame], enclosing_sym: str) -> str:
    if any(f.func in STARTUP_COMPAT_FUNCS for f in frames):
        return "STARTUP_COMPAT"
    if any(is_test_frame(f) for f in frames):
        return "TEST_CHECK"
    clean_enc = enclosing_sym.lstrip("_").split(".")[0]
    if clean_enc in STARTUP_COMPAT_FUNCS:
        return "STARTUP_COMPAT"
    if clean_enc not in NON_TEST_CHECK_FUNCS and (
        clean_enc == "tailCheck" or re.match(r"^(test|check)[A-Z_]", clean_enc)
    ):
        return "TEST_CHECK"
    return "NON_TEST"


def base_c_names(sym: str) -> List[str]:
    s = sym.lstrip("_")
    if s.endswith("_chk"):
        s = s[:-4]
    names = [s]
    if s.startswith("memset_pattern") or s == "bzero":
        names.extend(["memset", "bzero"])
    if s == "bcmp":
        names.append("memcmp")
    if s == "bcopy":
        names.extend(["memcpy", "memmove"])
    return names


def read_source_lines(cache: Dict[Path, List[str]], path: Path) -> List[str]:
    if path not in cache:
        try:
            cache[path] = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            cache[path] = []
    return cache[path]


def classify_origin(
    sym: str, frames: Sequence[Frame], repo: Path, cache: Dict[Path, List[str]]
) -> Tuple[str, str]:
    if not frames:
        return "unknown", ""
    inner = frames[0]
    src_path = Path(inner.file)
    if not src_path.is_absolute():
        src_path = repo / src_path
    lines = read_source_lines(cache, src_path)
    if not (1 <= inner.line <= len(lines)):
        return "unknown", ""
    line_text = lines[inner.line - 1].strip()
    if inner.file.endswith(".S"):
        return "asm", line_text

    # Check the target line (+/- 1 line for multi-line calls) ignoring // comments.
    lo = max(0, inner.line - 2)
    hi = min(len(lines), inner.line + 1)
    window = "\n".join(re.sub(r"//.*", "", lines[i]) for i in range(lo, hi))
    for name in base_c_names(sym):
        if re.search(rf"\b{re.escape(name)}\b", window):
            return "explicit", line_text
    return "compiler-emitted", line_text


def run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None) -> str:
    proc = subprocess.run(
        cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True
    )
    if proc.returncode != 0:
        sys.stderr.write(f"command failed ({proc.returncode}): {' '.join(cmd)}\n")
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    return proc.stdout


def parse_atos_blocks(raw: str, repo: Path) -> List[List[Frame]]:
    blocks: List[List[Frame]] = []
    cur: List[Frame] = []
    repo_prefix = str(repo.resolve()) + "/"
    for line in raw.splitlines():
        if not line.strip():
            if cur:
                blocks.append(cur)
                cur = []
            continue
        m = ATOS_FRAME_RE.match(line.strip())
        if m:
            func, fpath, lno = m.group(1), m.group(2), int(m.group(3))
            if fpath.startswith(repo_prefix):
                fpath = fpath[len(repo_prefix):]
            cur.append(Frame(func=func, file=fpath, line=lno))
        else:
            cur.append(Frame(func=line.strip(), file="?", line=0))
    if cur:
        blocks.append(cur)
    return blocks


def audit(
    repo: Path, extra_cflags: Sequence[str], all_imports: bool
) -> Dict[str, object]:
    asm_raw = run_cmd(["make", "-s", "-C", str(repo), "nano-asm-sources"]).strip()
    asm_sources = shlex.split(asm_raw)
    if not asm_sources:
        raise RuntimeError("`make -s nano-asm-sources` returned empty source list")

    sources = ["src/metal/nano.m"] + asm_sources
    src_cache: Dict[Path, List[str]] = {}

    with tempfile.TemporaryDirectory(prefix="nano_import_sites_") as tmp_str:
        tmp = Path(tmp_str)
        objs: List[Path] = []
        asm_obj_imports: Dict[str, List[str]] = {}

        for idx, rel in enumerate(sources):
            src_path = repo / rel
            if not src_path.exists():
                raise FileNotFoundError(f"missing source: {src_path}")
            obj = tmp / f"{idx:02d}_{src_path.name}.o"
            cmd = [
                "clang", "-g", "-O3", "-Wall", "-Wextra",
                *extra_cflags, "-c", str(src_path), "-o", str(obj),
            ]
            run_cmd(cmd)
            objs.append(obj)
            if rel.endswith(".S"):
                u_syms = sorted(
                    s.strip()
                    for s in run_cmd(["nm", "-u", str(obj)]).splitlines()
                    if s.strip()
                )
                asm_obj_imports[rel] = [
                    s for s in u_syms if all_imports or classify_family(s) in ("mem", "str")
                ]

        bin_path = tmp / "mlx-asm-nano"
        link_cmd = [
            "clang", "-g", "-O3",
            "-framework", "Foundation", "-framework", "Metal",
            *[str(o) for o in objs], "-o", str(bin_path),
        ]
        run_cmd(link_cmd)
        dsym_path = tmp / "mlx-asm-nano.dSYM"
        run_cmd(["dsymutil", str(bin_path), "-o", str(dsym_path)])
        dwarf_bin = dsym_path / "Contents/Resources/DWARF/mlx-asm-nano"

        nm_undef = sorted(
            s.strip()
            for s in run_cmd(["nm", "-u", str(bin_path)]).splitlines()
            if s.strip()
        )
        dis = run_cmd(["otool", "-tV", str(bin_path)])

        raw_sites: List[Tuple[str, str, str, str]] = []
        cur_sym = "<unknown>"
        for line in dis.splitlines():
            mh = FUNC_HDR_RE.match(line)
            if mh:
                cur_sym = mh.group(1)
                continue
            ms = STUB_CALL_RE.match(line)
            if ms:
                addr, op, sym = ms.groups()
                fam = classify_family(sym)
                if all_imports or fam in ("mem", "str"):
                    raw_sites.append((addr, op, sym, cur_sym))
                continue
            mg = GOT_REF_RE.match(line)
            if mg:
                addr, op, sym = mg.groups()
                fam = classify_family(sym)
                if fam in ("mem", "str"):
                    raw_sites.append((addr, f"got:{op}", sym, cur_sym))

        # Resolve inline stacks via atos in chunks to avoid arg limits.
        frames_per_site: List[List[Frame]] = []
        chunk = 128
        for i in range(0, len(raw_sites), chunk):
            part = raw_sites[i : i + chunk]
            addrs = ["0x" + s[0] for s in part]
            out = run_cmd(["atos", "-fullPath", "-o", str(dwarf_bin), "-i", *addrs])
            blocks = parse_atos_blocks(out, repo)
            if len(blocks) != len(part):
                # Fallback to one-by-one if atos omits a blank separator.
                blocks = []
                for a in addrs:
                    o1 = run_cmd(["atos", "-fullPath", "-o", str(dwarf_bin), "-i", a])
                    b1 = parse_atos_blocks(o1, repo)
                    blocks.append(b1[0] if b1 else [])
            frames_per_site.extend(blocks)

        sites: List[CallSite] = []
        for (addr, op, sym, enc), frames in zip(raw_sites, frames_per_site):
            fam = classify_family(sym)
            bucket = classify_bucket(frames, enc)
            origin, src_line = classify_origin(sym, frames, repo, src_cache)
            sites.append(
                CallSite(
                    addr="0x" + addr,
                    op=op,
                    symbol=sym,
                    family=fam,
                    bucket=bucket,
                    origin=origin,
                    enclosing_sym=enc,
                    frames=frames,
                    source_line=src_line,
                )
            )

        # Reconcile nm -u mem/str imports against located sites.
        nm_mem_str = [s for s in nm_undef if classify_family(s) in ("mem", "str")]
        located_syms = {s.symbol for s in sites}
        unlocated = [s for s in nm_mem_str if s not in located_syms]

        return {
            "repo": str(repo),
            "extra_cflags": list(extra_cflags),
            "asm_sources": asm_sources,
            "nm_undef_total": len(nm_undef),
            "nm_mem_str_imports": nm_mem_str,
            "unlocated_mem_str_imports": unlocated,
            "asm_obj_mem_str_imports": {k: v for k, v in asm_obj_imports.items() if v},
            "sites": sites,
        }


def fmt_stack(frames: Sequence[Frame]) -> str:
    if not frames:
        return "<no-dwarf>"
    return " <- ".join(f"{f.func} ({f.file}:{f.line})" for f in frames)


def print_site_group(title: str, sites: Sequence[CallSite]) -> None:
    print(f"\n=== {title} ({len(sites)} sites) ===")
    if not sites:
        print("  (none)")
        return
    for s in sites:
        print(
            f"  {s.symbol:18s} [{s.origin:16s}] {s.op:2s} {s.addr}  "
            f"({s.enclosing_sym})"
        )
        print(f"    stack: {fmt_stack(s.frames)}")
        if s.source_line:
            print(f"    src  : {s.source_line}")


def print_report(data: Dict[str, object], include_tests: bool) -> None:
    sites: List[CallSite] = data["sites"]  # type: ignore[assignment]
    asm_sources: List[str] = data["asm_sources"]  # type: ignore[assignment]
    nm_mem_str: List[str] = data["nm_mem_str_imports"]  # type: ignore[assignment]
    unlocated: List[str] = data["unlocated_mem_str_imports"]  # type: ignore[assignment]
    asm_imp: Dict[str, List[str]] = data["asm_obj_mem_str_imports"]  # type: ignore[assignment]

    print(f"nano import call-site audit (debug build -g -O3 in temp dir)")
    print(f"  sources: src/metal/nano.m + {len(asm_sources)} ASM files (from `make -s nano-asm-sources`)")
    if data["extra_cflags"]:
        print(f"  extra_cflags: {' '.join(data['extra_cflags'])}")
    print(f"  nm -u total: {data['nm_undef_total']} | mem/str imports: {len(nm_mem_str)} ({', '.join(nm_mem_str) or 'none'})")
    print(f"  ASM .S objects with mem/str imports: {len(asm_imp)}" + (f" ({asm_imp})" if asm_imp else " (clean)"))
    print(f"  reconciliation: unlocated mem/str imports = {len(unlocated)}" + (f" {unlocated}" if unlocated else " (all accounted for)"))

    # Summary matrix by symbol x bucket
    by_sym: Dict[str, Counter] = defaultdict(Counter)
    for s in sites:
        by_sym[s.symbol][s.bucket] += 1

    print("\n=== Summary by symbol (call sites) ===")
    print(f"  {'symbol':20s} {'fam':4s} {'NON_TEST':>8s} {'COMPAT':>8s} {'TEST':>8s} {'TOTAL':>8s}")
    for sym in sorted(by_sym, key=lambda k: (classify_family(k) != "mem", k)):
        c = by_sym[sym]
        tot = c["NON_TEST"] + c["STARTUP_COMPAT"] + c["TEST_CHECK"]
        print(
            f"  {sym:20s} {classify_family(sym):4s} "
            f"{c['NON_TEST']:8d} {c['STARTUP_COMPAT']:8d} {c['TEST_CHECK']:8d} {tot:8d}"
        )

    mem_nontest = [s for s in sites if s.family == "mem" and s.bucket == "NON_TEST"]
    mem_compat = [s for s in sites if s.family == "mem" and s.bucket == "STARTUP_COMPAT"]
    str_nontest = [s for s in sites if s.family == "str" and s.bucket == "NON_TEST"]
    other_nontest = [s for s in sites if s.family == "other" and s.bucket == "NON_TEST"]

    print_site_group("NON_TEST memory sites (mem*/bzero/memset_pattern*)", mem_nontest)
    print_site_group("STARTUP_COMPAT memory sites (normal startup probes in nano_checks.inc)", mem_compat)
    print_site_group("NON_TEST string/format sites (strcmp/etc.)", str_nontest)
    if other_nontest:
        print_site_group("NON_TEST other imports", other_nontest)

    if include_tests:
        test_sites = [s for s in sites if s.bucket == "TEST_CHECK"]
        print_site_group("TEST_CHECK sites (--test-* / NANO_CHECK_FUSE)", test_sites)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to mlx-asm repository root (default: parent of bench/)",
    )
    ap.add_argument(
        "--extra-cflags",
        default="",
        help="Optional extra compiler flags (e.g. '-DNANO_SUBMIT -DNANO_MTP_BENCH')",
    )
    ap.add_argument(
        "--all-imports",
        action="store_true",
        help="Include all imported stub symbols, not just mem/str family",
    )
    ap.add_argument(
        "--include-tests",
        action="store_true",
        help="Also print individual call sites inside TEST_CHECK functions",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON",
    )
    args = ap.parse_args()

    extra = shlex.split(args.extra_cflags) if args.extra_cflags else []
    data = audit(args.repo.resolve(), extra, args.all_imports)
    if args.json:
        out = dict(data)
        out["sites"] = [asdict(s) for s in data["sites"]]  # type: ignore[index]
        print(json.dumps(out, indent=2))
    else:
        print_report(data, args.include_tests)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
