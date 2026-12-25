#!/usr/bin/env python3
"""CPU-only analysis of LBF11 vs current 12-bit pack (NANO_PACK_AUTO) vs BF16
on real Unsloth GGUF shards.

Usage:
    python3 bench/nano_pack_cost.py [shard1.gguf shard2.gguf ...]

Defaults to ~/models/nemochonk-nano/unsloth-230bd63/*.gguf.
No GPU calls; uses read-only mmap and a temporary in-memory/tmp C helper
compiled with clang -O3 (cleaned up automatically on exit).

Traffic models (bytes read per decode pass / cycle):
  - BF16:           2.000000 B/w = 16.0000 b/w
  - LBF12 (pack_bf):1.5078125 B/w + 2.0 * fallback_rate = 12.0625 + 16 * fallback_rate b/w
                    (low 1 B/w + high 0.5 B/w + base 1 B/128w; fallback tiles
                     with max_e - min_e > 15 also read raw BF16 w[b])
  - Current AUTO:   LBF12 if nano_pack_misses < 256 else BF16
  - LBF11-row:      1.390625 B/w + 1.0 * exc_row_rate = 11.125 + 8 * exc_row_rate b/w
                    (exact bench/nano_lbf11.m: low 1 B/w + lo 2 B/8w + hi 1 B/8w
                     + meta 4 B/256w + exc 1 B/escape; 1 best per row of k)
  - LBF11-tile256:  1.390625 B/w + 1.0 * exc_t256_rate = 11.125 + 8 * exc_t256_rate b/w
                    (same compact11 kernel & metadata: optimal 7-exp window per 256w tile)
  - LBF11-tile128:  1.406250 B/w + 1.0 * exc_t128_rate = 11.250 + 8 * exc_t128_rate b/w
                    (4 B meta per 128w tile + optimal 7-exp window per 128w tile)
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


C_SOURCE = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct {
    uint32_t sample_misses;   // exact nano_pack_misses (1024 stratified 128-w tiles)
    uint64_t fallback_tiles;  // exact count over all size/128 tiles with max-min > 15
    uint64_t total_tiles128;  // size / 128
    uint64_t exc_row;         // LBF11 escapes with 1 best window [b, b+6] per row k
    uint64_t exc_tile256;     // LBF11 escapes with 1 best window [b, b+6] per 256-w tile
    uint64_t exc_tile128;     // LBF11 escapes with 1 best window [b, b+6] per 128-w tile
    uint64_t zero_weights;    // weights with exponent == 0 (zeros / subnormals)
} MatrixStats;

static inline uint32_t best_win7(const uint32_t hist[256], uint32_t *best_count) {
    uint32_t best = 0, peak = 0, total = 0;
    for (uint32_t e = 0; e < 256; e++) {
        total += hist[e];
        if (e >= 7) total -= hist[e - 7];
        if (e >= 6 && total > peak) {
            best = e - 6;
            peak = total;
        }
    }
    *best_count = peak;
    return best;
}

// Exact match to src/aarch64/nano_draw.S:nano_pack_misses
uint32_t pack_misses_ref(const uint16_t *w, uint32_t tiles) {
    uint32_t misses = 0;
    for (uint32_t i = 0; i < 1024; i++) {
        uint32_t w3 = (i * 633u) & 1023u;
        w3 |= (i << 10);
        uint64_t tile = ((uint64_t)w3 * (uint64_t)tiles) >> 20;
        const uint16_t *p = w + (tile << 7);
        uint8_t lo = 255, hi = 0;
        for (uint32_t j = 0; j < 128; j++) {
            uint8_t e = (uint8_t)((p[j] >> 7) & 255u);
            if (e < lo) lo = e;
            if (e > hi) hi = e;
        }
        if ((uint32_t)(hi - lo) > 15u) misses++;
    }
    return misses;
}

void analyze_bf16(const uint16_t *w, uint32_t k, uint32_t n, MatrixStats *out) {
    memset(out, 0, sizeof(*out));
    uint64_t size = (uint64_t)k * (uint64_t)n;
    uint32_t tiles128 = (uint32_t)(size / 128u);
    out->total_tiles128 = tiles128;
    out->sample_misses = pack_misses_ref(w, tiles128);

    uint64_t fallback = 0;
    uint64_t exc_row = 0;
    uint64_t exc_t256 = 0;
    uint64_t exc_t128 = 0;
    uint64_t zeros = 0;

    for (uint32_t row = 0; row < n; row++) {
        const uint16_t *rp = w + (uint64_t)row * k;
        uint32_t row_hist[256];
        memset(row_hist, 0, sizeof(row_hist));

        uint32_t t256_hist[256];
        memset(t256_hist, 0, sizeof(t256_hist));

        for (uint32_t off = 0; off < k; off += 128) {
            uint32_t t128_hist[256];
            memset(t128_hist, 0, sizeof(t128_hist));
            uint8_t lo = 255, hi = 0;
            const uint16_t *tp = rp + off;
            for (uint32_t j = 0; j < 128; j++) {
                uint8_t e = (uint8_t)((tp[j] >> 7) & 255u);
                if (e < lo) lo = e;
                if (e > hi) hi = e;
                t128_hist[e]++;
                t256_hist[e]++;
                row_hist[e]++;
            }
            zeros += t128_hist[0];
            if ((uint32_t)(hi - lo) > 15u) fallback++;

            uint32_t peak128 = 0;
            best_win7(t128_hist, &peak128);
            exc_t128 += 128u - peak128;

            if ((off & 128u) == 128u) {
                uint32_t peak256 = 0;
                best_win7(t256_hist, &peak256);
                exc_t256 += 256u - peak256;
                memset(t256_hist, 0, sizeof(t256_hist));
            }
        }
        if ((k & 255u) != 0) {
            uint32_t rem = k & 255u;
            uint32_t peak256 = 0;
            best_win7(t256_hist, &peak256);
            exc_t256 += rem - peak256;
        }
        uint32_t peak_row = 0;
        best_win7(row_hist, &peak_row);
        exc_row += k - peak_row;
    }

    out->fallback_tiles = fallback;
    out->exc_row = exc_row;
    out->exc_tile256 = exc_t256;
    out->exc_tile128 = exc_t128;
    out->zero_weights = zeros;
}
"""


class CMatrixStats(ctypes.Structure):
    _fields_ = [
        ("sample_misses", ctypes.c_uint32),
        ("fallback_tiles", ctypes.c_uint64),
        ("total_tiles128", ctypes.c_uint64),
        ("exc_row", ctypes.c_uint64),
        ("exc_tile256", ctypes.c_uint64),
        ("exc_tile128", ctypes.c_uint64),
        ("zero_weights", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class TensorInfo:
    shard_idx: int
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    file_offset: int


@dataclass(frozen=True)
class MatrixResult:
    layer: int
    kind: str
    name: str
    k: int
    n: int
    group: str  # "auto_packed", "auto_skipped", "gate12", "small_mv"
    sample_misses: int
    fallback_tiles: int
    total_tiles128: int
    exc_row: int
    exc_tile256: int
    exc_tile128: int
    zero_weights: int

    @property
    def size(self) -> int:
        return self.k * self.n

    @property
    def bf16_bytes(self) -> int:
        return self.size * 2

    @property
    def lbf12_bytes(self) -> int:
        # low (1 B/w) + high (0.5 B/w) + base (1 B/128w) + raw BF16 on fallback tiles (256 B/tile)
        return self.size + self.size // 2 + self.size // 128 + self.fallback_tiles * 256

    @property
    def current_bytes(self) -> int:
        # Engine under NANO_PACK=1 NANO_PACK_AUTO=1 (without NANO_GATE12 unless separate)
        if self.group == "auto_packed":
            return self.lbf12_bytes
        return self.bf16_bytes

    @property
    def current_with_gate12_bytes(self) -> int:
        if self.group in ("auto_packed", "gate12"):
            return self.lbf12_bytes
        return self.bf16_bytes

    @property
    def lbf11_row_bytes(self) -> int:
        # low (1 B/w) + lo (2 B/8w) + hi (1 B/8w) + meta (4 B/256w) + exc (1 B/escape)
        return self.size + (self.size * 3) // 8 + self.size // 64 + self.exc_row

    @property
    def lbf11_t256_bytes(self) -> int:
        return self.size + (self.size * 3) // 8 + self.size // 64 + self.exc_tile256

    @property
    def lbf11_t128_bytes(self) -> int:
        return self.size + (self.size * 3) // 8 + self.size // 32 + self.exc_tile128

    @property
    def fallback_rate(self) -> float:
        return self.fallback_tiles / self.total_tiles128

    @property
    def exc_row_rate(self) -> float:
        return self.exc_row / self.size

    @property
    def exc_t256_rate(self) -> float:
        return self.exc_tile256 / self.size


def parse_gguf(mm: mmap.mmap, shard_idx: int) -> list[TensorInfo]:
    pos = 0
    size = len(mm)

    def r_u32() -> int:
        nonlocal pos
        v = struct.unpack_from("<I", mm, pos)[0]
        pos += 4
        return v

    def r_u64() -> int:
        nonlocal pos
        v = struct.unpack_from("<Q", mm, pos)[0]
        pos += 8
        return v

    def r_str() -> str:
        nonlocal pos
        n = r_u64()
        s = mm[pos : pos + n].decode("utf-8")
        pos += n
        return s

    def skip_val(t: int) -> None:
        nonlocal pos
        fixed = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
        if t in fixed:
            pos += fixed[t]
        elif t == 8:
            n = r_u64()
            pos += n
        elif t == 9:
            et = r_u32()
            cnt = r_u64()
            if et in fixed:
                pos += fixed[et] * cnt
            else:
                for _ in range(cnt):
                    skip_val(et)
        else:
            raise ValueError(f"unsupported GGUF value type {t}")

    if mm[0:4] != b"GGUF":
        raise ValueError("invalid GGUF magic")
    pos = 4
    ver = r_u32()
    if ver not in (2, 3):
        raise ValueError(f"unsupported GGUF version {ver}")
    n_tensors = r_u64()
    n_kv = r_u64()

    alignment = 32
    for _ in range(n_kv):
        k = r_str()
        vt = r_u32()
        if k == "general.alignment" and vt == 4:
            alignment = r_u32()
        else:
            skip_val(vt)

    raw_tensors = []
    for _ in range(n_tensors):
        name = r_str()
        ndims = r_u32()
        dims = tuple(r_u64() for _ in range(ndims))
        ggml_type = r_u32()
        off = r_u64()
        raw_tensors.append((name, dims, ggml_type, off))

    data_offset = (pos + alignment - 1) // alignment * alignment
    assert data_offset <= size
    return [
        TensorInfo(shard_idx, name, dims, ggml_type, data_offset + off)
        for name, dims, ggml_type, off in raw_tensors
    ]


def build_helper(tmpdir: Path) -> ctypes.CDLL:
    src = tmpdir / "lbf11_cost.c"
    so = tmpdir / "liblbf11_cost.dylib"
    src.write_text(C_SOURCE, encoding="utf-8")
    subprocess.run(
        ["clang", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.pack_misses_ref.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.pack_misses_ref.restype = ctypes.c_uint32
    lib.analyze_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(CMatrixStats),
    ]
    lib.analyze_bf16.restype = None
    return lib


def self_test(lib: ctypes.CDLL) -> None:
    # Reproduce src/metal/nano_checks.inc:156-163 exact threshold test.
    buf = (ctypes.c_uint16 * (1024 * 128))()
    for i in range(1024):
        e = 16 if i % 4 == 0 else 15
        buf[128 * i + (i % 128)] = (e << 7) | 0x807F
    misses = lib.pack_misses_ref(ctypes.byref(buf), 1024)
    assert misses == 256, f"pack_misses_ref self-test failed: got {misses}, expected 256"


def fmt_gb(b: int) -> str:
    return f"{b / 1e9:.4f}"


def fmt_mb(b: int) -> str:
    return f"{b / 1e6:.2f}"


def bpw(b: int, w: int) -> float:
    return 8.0 * b / w if w else 0.0


def summarize_group(title: str, rows: list[MatrixResult], use_gate12: bool = False) -> None:
    w = sum(r.size for r in rows)
    bf16 = sum(r.bf16_bytes for r in rows)
    lbf12 = sum(r.lbf12_bytes for r in rows)
    cur = sum(r.current_with_gate12_bytes if use_gate12 else r.current_bytes for r in rows)
    r11 = sum(r.lbf11_row_bytes for r in rows)
    t256 = sum(r.lbf11_t256_bytes for r in rows)
    t128 = sum(r.lbf11_t128_bytes for r in rows)
    fb_tiles = sum(r.fallback_tiles for r in rows)
    tot_tiles = sum(r.total_tiles128 for r in rows)
    exc_r = sum(r.exc_row for r in rows)
    exc_256 = sum(r.exc_tile256 for r in rows)
    exc_128 = sum(r.exc_tile128 for r in rows)

    print(f"\n[{title}] matrices={len(rows)} weights={w/1e6:.2f}M")
    print(
        f"  BF16:          {fmt_gb(bf16)} GB ({bpw(bf16, w):.3f} b/w)"
    )
    print(
        f"  LBF12 (all):   {fmt_gb(lbf12)} GB ({bpw(lbf12, w):.3f} b/w, "
        f"fallback {100.0*fb_tiles/tot_tiles:.2f}%)"
    )
    print(
        f"  Current AUTO:  {fmt_gb(cur)} GB ({bpw(cur, w):.3f} b/w, "
        f"{100.0*(cur-bf16)/bf16:+.2f}% vs BF16)"
    )
    print(
        f"  LBF11-row:     {fmt_gb(r11)} GB ({bpw(r11, w):.3f} b/w, "
        f"exc {100.0*exc_r/w:.3f}%, "
        f"{100.0*(r11-cur)/cur:+.2f}% vs cur, {100.0*(r11-bf16)/bf16:+.2f}% vs BF16, "
        f"delta {(r11-cur)/1e6:+.1f} MB)"
    )
    print(
        f"  LBF11-tile256: {fmt_gb(t256)} GB ({bpw(t256, w):.3f} b/w, "
        f"exc {100.0*exc_256/w:.3f}%, "
        f"{100.0*(t256-cur)/cur:+.2f}% vs cur, {100.0*(t256-bf16)/bf16:+.2f}% vs BF16, "
        f"delta {(t256-cur)/1e6:+.1f} MB)"
    )
    print(
        f"  LBF11-tile128: {fmt_gb(t128)} GB ({bpw(t128, w):.3f} b/w, "
        f"exc {100.0*exc_128/w:.3f}%, "
        f"{100.0*(t128-cur)/cur:+.2f}% vs cur, {100.0*(t128-bf16)/bf16:+.2f}% vs BF16, "
        f"delta {(t128-cur)/1e6:+.1f} MB)"
    )


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        shard_paths = [Path(p) for p in argv[1:]]
    else:
        shard_paths = sorted(
            (Path.home() / "models/nemochonk-nano/unsloth-230bd63").glob("*.gguf")
        )
    if not shard_paths:
        print("no GGUF shards found", file=sys.stderr)
        return 2

    files = []
    mmaps: list[mmap.mmap] = []
    tensors: dict[str, TensorInfo] = {}
    try:
        for idx, p in enumerate(shard_paths):
            f = open(p, "rb")
            files.append(f)
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
            mmaps.append(mm)
            for ti in parse_gguf(mm, idx):
                assert ti.name not in tensors, f"duplicate tensor {ti.name}"
                tensors[ti.name] = ti

        # Identify every BF16 2D dense trunk matrix in blk.0..39, matching nano.m:build().
        trunk_bf16 = [
            t
            for t in tensors.values()
            if t.name.startswith("blk.")
            and t.name.endswith(".weight")
            and t.ggml_type == 30
            and len(t.dims) >= 2
            and t.dims[1] > 1
            and all(d == 1 for d in t.dims[2:])
        ]
        assert trunk_bf16, "no BF16 2D trunk tensors found"

        with tempfile.TemporaryDirectory(prefix="nano_pack_cost_") as td:
            lib = build_helper(Path(td))
            self_test(lib)

            results: list[MatrixResult] = []
            buf_ptrs = [
                ctypes.addressof(ctypes.c_char.from_buffer(mm)) for mm in mmaps
            ]

            for ti in sorted(trunk_bf16, key=lambda t: (int(t.name.split(".")[1]), t.name)):
                parts = ti.name.split(".")
                layer = int(parts[1])
                kind = ".".join(parts[2:-1])  # strip blk.<L>. and .weight
                k, n = ti.dims[0], ti.dims[1]
                assert k % 128 == 0, f"unexpected k={k} for {ti.name}"

                st = CMatrixStats()
                lib.analyze_bf16(buf_ptrs[ti.shard_idx] + ti.file_offset, k, n, ctypes.byref(st))

                # Sanity invariants
                assert st.exc_tile256 <= st.exc_row, f"exc_t256 > exc_row on {ti.name}"
                assert st.exc_tile128 <= st.exc_tile256, f"exc_t128 > exc_t256 on {ti.name}"

                if kind == "attn_gate":
                    group = "gate12"
                elif n < 768:
                    group = "small_mv"
                elif st.sample_misses < 256:
                    group = "auto_packed"
                else:
                    group = "auto_skipped"

                results.append(
                    MatrixResult(
                        layer=layer,
                        kind=kind,
                        name=ti.name,
                        k=k,
                        n=n,
                        group=group,
                        sample_misses=st.sample_misses,
                        fallback_tiles=st.fallback_tiles,
                        total_tiles128=st.total_tiles128,
                        exc_row=st.exc_row,
                        exc_tile256=st.exc_tile256,
                        exc_tile128=st.exc_tile128,
                        zero_weights=st.zero_weights,
                    )
                )

        packed = [r for r in results if r.group == "auto_packed"]
        skipped = [r for r in results if r.group == "auto_skipped"]
        mv_big = packed + skipped
        gate12 = [r for r in results if r.group == "gate12"]
        small = [r for r in results if r.group == "small_mv"]
        packable = mv_big + gate12

        # Check 24-bit meta offset safety for bench/nano_lbf11.m:42 (used < 1<<24)
        max_exc_row = max(results, key=lambda r: r.exc_row)
        max_exc_t256 = max(results, key=lambda r: r.exc_tile256)
        overflow_24 = [r for r in packable if r.exc_row >= (1 << 24)]
        k_not_256 = [r for r in packable if r.k % 256 != 0]

        print("shards:", ", ".join(p.name for p in shard_paths))
        print(
            f"trunk BF16 2D matrices: {len(results)} "
            f"(auto_packed={len(packed)}, auto_skipped={len(skipped)}, "
            f"gate12={len(gate12)}, small_mv={len(small)})"
        )
        print(
            f"24-bit exc offset check (<16777216): "
            f"max_row={max_exc_row.exc_row} ({max_exc_row.name}), "
            f"max_t256={max_exc_t256.exc_tile256} ({max_exc_t256.name}), "
            f"overflows={len(overflow_24)}, k%256!=0={len(k_not_256)}"
        )

        summarize_group("1. NANO_PACK_AUTO packed (mv, n>=768, misses<256)", packed)
        summarize_group("2. NANO_PACK_AUTO skipped (mv, n>=768, misses>=256)", skipped)
        summarize_group("3. All mv (n>=768: packed + skipped)", mv_big)
        summarize_group("4. attn_gate (32 rec layers, NANO_GATE12=1)", gate12, use_gate12=True)
        summarize_group("5. All packable trunk (mv n>=768 + attn_gate, cur w/ GATE12)", packable, use_gate12=True)
        summarize_group("6. All packable trunk (mv n>=768 + attn_gate, cur w/o GATE12)", packable, use_gate12=False)
        summarize_group("7. Small mv (n<768, always BF16)", small)
        summarize_group("8. Full dense trunk (all 40L BF16, cur w/ GATE12)", results, use_gate12=True)

        # Breakdown by matrix kind
        print("\nby matrix kind (k x n):")
        print(
            f"{'kind':<18} {'cnt':>3} {'skip':>4} {'w_M':>7} {'fb%':>6} "
            f"{'cur_bw':>6} {'r11_ex%':>7} {'r11_bw':>6} {'t256_ex%':>8} {'t256_bw':>7} {'d_t256_MB':>9}"
        )
        kinds = sorted({r.kind for r in results})
        for kind in kinds:
            sub = [r for r in results if r.kind == kind]
            w = sum(r.size for r in sub)
            sk = sum(1 for r in sub if r.group == "auto_skipped")
            fb = 100.0 * sum(r.fallback_tiles for r in sub) / sum(r.total_tiles128 for r in sub)
            cur = sum(r.current_with_gate12_bytes for r in sub)
            r11 = sum(r.lbf11_row_bytes for r in sub)
            t256 = sum(r.lbf11_t256_bytes for r in sub)
            ex_r = 100.0 * sum(r.exc_row for r in sub) / w
            ex_t = 100.0 * sum(r.exc_tile256 for r in sub) / w
            print(
                f"{kind:<18} {len(sub):>3} {sk:>4} {w/1e6:>7.1f} {fb:>6.2f} "
                f"{bpw(cur, w):>6.3f} {ex_r:>7.3f} {bpw(r11, w):>6.3f} "
                f"{ex_t:>8.3f} {bpw(t256, w):>7.3f} {(t256 - cur)/1e6:>+9.1f}"
            )

        # Detailed list of all NANO_PACK_AUTO skipped matrices
        print(f"\nNANO_PACK_AUTO skipped matrices ({len(skipped)}):")
        print(
            f"{'layer':>5} {'kind':<16} {'shape':<11} {'miss':>4} {'fb%':>6} "
            f"{'r11_ex%':>7} {'r11_bw':>6} {'t256_ex%':>8} {'t256_bw':>7} {'zero%':>6}"
        )
        for r in skipped:
            print(
                f"{r.layer:>5} {r.kind:<16} {f'{r.k}x{r.n}':<11} {r.sample_misses:>4} "
                f"{100.0*r.fallback_rate:>6.2f} {100.0*r.exc_row_rate:>7.3f} "
                f"{bpw(r.lbf11_row_bytes, r.size):>6.3f} {100.0*r.exc_t256_rate:>8.3f} "
                f"{bpw(r.lbf11_t256_bytes, r.size):>7.3f} {100.0*r.zero_weights/r.size:>6.3f}"
            )

        # Check if any packable matrix is worse under LBF11 than LBF12 or BF16
        worse_r11_vs_cur = [r for r in packable if r.lbf11_row_bytes > r.current_with_gate12_bytes]
        worse_t256_vs_cur = [r for r in packable if r.lbf11_t256_bytes > r.current_with_gate12_bytes]
        worse_r11_vs_bf16 = [r for r in packable if r.lbf11_row_bytes > r.bf16_bytes]
        print(
            f"\nregressions on packable ({len(packable)}): "
            f"LBF11-row > cur: {len(worse_r11_vs_cur)}, "
            f"LBF11-tile256 > cur: {len(worse_t256_vs_cur)}, "
            f"LBF11-row > BF16: {len(worse_r11_vs_bf16)}"
        )
        for r in worse_r11_vs_cur:
            print(
                f"  reg(row): L{r.layer} {r.kind} {r.k}x{r.n} cur={bpw(r.current_with_gate12_bytes, r.size):.3f} "
                f"r11={bpw(r.lbf11_row_bytes, r.size):.3f} t256={bpw(r.lbf11_t256_bytes, r.size):.3f}"
            )

        # Also check static RAM footprint of LBF11 vs LBF12
        cur_ram_mv = sum(
            (r.size + r.size // 2 + r.size // 128) for r in packed
        )
        lbf11_ram_mv_row = sum(r.lbf11_row_bytes for r in mv_big)
        lbf11_ram_mv_t256 = sum(r.lbf11_t256_bytes for r in mv_big)
        print(
            f"\nextra RAM (mv n>=768): "
            f"current NANO_PACK_AUTO={fmt_gb(cur_ram_mv)} GB (packed only), "
            f"LBF11-row(all mv)={fmt_gb(lbf11_ram_mv_row)} GB, "
            f"LBF11-tile256(all mv)={fmt_gb(lbf11_ram_mv_t256)} GB"
        )
        # Bandwidth time estimate at 614 GB/s (M5 Max theoretical)
        cur_all = sum(r.current_with_gate12_bytes for r in results)
        r11_all = sum(r.lbf11_row_bytes if r.group != "small_mv" else r.bf16_bytes for r in results)
        t256_all = sum(r.lbf11_t256_bytes if r.group != "small_mv" else r.bf16_bytes for r in results)
        bf16_all = sum(r.bf16_bytes for r in results)
        print(
            f"bandwidth floor @614 GB/s (full 40L dense trunk, small_mv=BF16): "
            f"BF16={bf16_all/614e6:.2f} ms, cur(AUTO+GATE12)={cur_all/614e6:.2f} ms, "
            f"LBF11-row={r11_all/614e6:.2f} ms ({(r11_all-cur_all)/614e6:+.2f} ms), "
            f"LBF11-t256={t256_all/614e6:.2f} ms ({(t256_all-cur_all)/614e6:+.2f} ms)"
        )
    finally:
        for mm in mmaps:
            mm.close()
        for f in files:
            f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
