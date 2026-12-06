#!/usr/bin/env python3
"""Generate reference vectors for tests/test_kernels.cpp.

The `gguf` PyPI package (gguf/quants.py) is used as an independent reference decoder.

Outputs (under tests/data/):
  synth_<TYPE>.bin   synthetic blocks of one element type and their dequantized values:
                     u32 type_id, u64 n_bytes, u64 n_elems, n_bytes raw block bytes,
                     n_elems float32 expected values.
  real_rows.bin      a few rows of real model tensors, dequantized by the gguf reader:
                     u32 n_entries, then per entry:
                     u32 name_len, name bytes, u64 slice, u32 row, u32 n_cols,
                     n_cols float32 expected values.

Usage: gen_kernel_vectors.py OUT_DIR [MODEL.gguf]
"""
import struct
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as QT
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES
from gguf.quants import dequantize

RNG = np.random.default_rng(1234)

F16_MAX, F16_NEG_MAX, F16_MIN_SUB, F16_NEG_ZERO, F16_INF, F16_ONE = 0x7BFF, 0xFBFF, 0x0001, 0x8000, 0x7C00, 0x3C00
EDGE_SCALES = [F16_MAX, F16_NEG_MAX, F16_MIN_SUB, F16_NEG_ZERO, 0x0000, F16_INF, F16_ONE, 0x03FF, 0x0400]
EDGE_BYTES = [0x00, 0xFF, 0x80, 0x7F, 0x0F, 0xF0, 0x55, 0xAA, 0x01, 0x3F, 0xC0]

# Byte offsets of the f16 scale fields inside one block, per type.
SCALE_FIELDS = {
    QT.Q4_0: [0], QT.Q4_1: [0, 2], QT.Q5_0: [0], QT.Q5_1: [0, 2], QT.Q8_0: [0],
    QT.Q4_K: [0, 2], QT.Q5_K: [0, 2], QT.Q6_K: [208], QT.IQ4_NL: [0],
}


def random_finite_f16(n):
    """Random finite f16 bit patterns of both signs over the whole exponent range."""
    v = RNG.integers(0, 0x10000, size=n, dtype=np.uint32)
    v = np.where((v & 0x7C00) == 0x7C00, v & 0x83FF, v)  # map inf/nan exponents to subnormals
    return v.astype(np.uint16)


def synth_blocks(qt):
    """Random blocks with finite scales plus every combination of edge scale x edge payload."""
    _, bpb = GGML_QUANT_SIZES[qt]
    fields = SCALE_FIELDS[qt]
    n_rand = 512
    blocks = RNG.integers(0, 256, size=(n_rand, bpb), dtype=np.uint8)
    for off in fields:
        blocks[:, off:off + 2] = random_finite_f16(n_rand).view(np.uint8).reshape(n_rand, 2)
    edge = []
    for s in EDGE_SCALES:
        for b in EDGE_BYTES:
            blk = np.full(bpb, b, dtype=np.uint8)
            for i, off in enumerate(fields):
                # second scale field (min / dmin) cycles through a different edge value
                sv = s if i == 0 else EDGE_SCALES[(EDGE_SCALES.index(s) + 3) % len(EDGE_SCALES)]
                blk[off:off + 2] = np.array([sv], dtype=np.uint16).view(np.uint8)
            edge.append(blk)
    return np.concatenate([blocks, np.stack(edge)], axis=0)


def write_synth(out_dir, qt, raw, expected):
    raw = np.ascontiguousarray(raw).view(np.uint8).reshape(-1)
    expected = np.ascontiguousarray(expected, dtype=np.float32).reshape(-1)
    with open(out_dir / f"synth_{qt.name}.bin", "wb") as f:
        f.write(struct.pack("<IQQ", int(qt), raw.size, expected.size))
        f.write(raw.tobytes())
        f.write(expected.tobytes())


def gen_synthetic(out_dir):
    for qt in SCALE_FIELDS:
        blocks = synth_blocks(qt)
        write_synth(out_dir, qt, blocks, dequantize(blocks, qt))
    # Every 16-bit pattern for the half-precision types (includes subnormals, infs, NaNs).
    all16 = np.arange(0x10000, dtype=np.uint32).astype(np.uint16)
    write_synth(out_dir, QT.F16, all16, dequantize(all16.view(np.uint8), QT.F16))
    write_synth(out_dir, QT.BF16, all16, dequantize(all16.view(np.uint8), QT.BF16))
    f32 = RNG.integers(0, 2**32, size=4096, dtype=np.uint64).astype(np.uint32)
    write_synth(out_dir, QT.F32, f32, f32.view(np.float32))


REAL_TENSORS = [
    "blk.0.attn_qkv_gate.weight",   # Q8_0 {2048, 12288}
    "blk.0.ffn_gate_exps.weight",   # Q6_K {2048, 512, 256}
    "blk.0.ffn_down_exps.weight",   # Q6_K {512, 2048, 256}
    "blk.1.ple_key.weight",         # BF16
    "blk.0.ssm_conv1d.weight",      # F32 {4, 8192}
    "blk.3.indexer.q_proj.weight",  # BF16
    "blk.1.ple_conv1d.weight",      # F16 {4, 8192}
    "blk.0.hc_attn_up.weight",      # Q8_0 {256, 8192}
]


def gen_real(out_dir, model_path):
    reader = GGUFReader(model_path)
    by_name = {t.name: t for t in reader.tensors}
    entries = []
    for name in REAL_TENSORS:
        t = by_name[name]
        dims = [int(d) for d in t.shape]  # GGUF order: dims[0] = columns
        cols, rows = dims[0], dims[1] if len(dims) > 1 else 1
        n_slices = dims[2] if len(dims) > 2 else 1
        bpe, bpb = GGML_QUANT_SIZES[t.tensor_type]
        row_bytes = cols // bpe * bpb
        raw = np.asarray(t.data).view(np.uint8).reshape(-1, row_bytes)  # memory-mapped view
        picks = {(0, 0), (0, rows - 1), (n_slices - 1, rows // 2), (n_slices // 2, rows // 3)}
        for s, r in sorted(picks):
            row = np.array(raw[s * rows + r])  # copies only this row
            entries.append((name, s, r, dequantize(row, t.tensor_type).astype(np.float32).reshape(-1)))
    with open(out_dir / "real_rows.bin", "wb") as f:
        f.write(struct.pack("<I", len(entries)))
        for name, s, r, vals in entries:
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)) + nb + struct.pack("<QII", s, r, vals.size))
            f.write(vals.tobytes())


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.errstate(invalid="ignore"):  # edge blocks deliberately contain inf * 0
        gen_synthetic(out_dir)
    if len(sys.argv) > 2:
        gen_real(out_dir, sys.argv[2])


if __name__ == "__main__":
    main()
