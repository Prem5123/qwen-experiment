#!/usr/bin/env python3
"""Read / compare Q4REF1 reference-logit files (development-only oracle helper).

  q4ref.py info  A.q4ref
  q4ref.py diff  A.q4ref B.q4ref      # max-abs-diff, KL(A||B), argmax agreement (mode 0, or mode 1 last row)

Needs numpy.
"""
import struct
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:8] != b"Q4REF1\0\0":
        raise SystemExit(f"{path}: bad magic")
    n_tok, n_vocab, mode, k = struct.unpack_from("<4I", buf, 8)
    off = 24
    tokens = np.frombuffer(buf, "<i4", n_tok, off)
    off += 4 * n_tok
    r = {"n_tokens": n_tok, "n_vocab": n_vocab, "mode": mode, "k": k, "tokens": tokens}
    if mode == 0:
        r["logits"] = np.frombuffer(buf, "<f4", n_tok * n_vocab, off).reshape(n_tok, n_vocab)
        off += 4 * n_tok * n_vocab
    else:
        rec = np.dtype([("ids", "<i4", (k,)), ("vals", "<f4", (k,))])
        a = np.frombuffer(buf, rec, n_tok, off)
        r["top_ids"], r["top_vals"] = a["ids"], a["vals"]
        off += rec.itemsize * n_tok
        r["last"] = np.frombuffer(buf, "<f4", n_vocab, off)
        off += 4 * n_vocab
    if off != len(buf):
        raise SystemExit(f"{path}: size mismatch ({off} expected, {len(buf)} actual)")
    return r


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def diff(a, b):
    if not np.array_equal(a["tokens"], b["tokens"]):
        raise SystemExit("token sequences differ")
    if a["mode"] == 0 and b["mode"] == 0:
        la, lb = a["logits"], b["logits"]
    else:
        la, lb = a.get("last", a.get("logits", [None])[-1])[None], b.get("last", b.get("logits", [None])[-1])[None]
    d = np.abs(la.astype(np.float64) - lb)
    pa, pb = log_softmax(la), log_softmax(lb)
    kl = (np.exp(pa) * (pa - pb)).sum(-1)
    agree = (la.argmax(-1) == lb.argmax(-1))
    print(f"rows={la.shape[0]} max_abs_diff={d.max():.6g} (row {d.max(-1).argmax()}) mean_abs_diff={d.mean():.6g}")
    print(f"KL(A||B) per row: max={kl.max():.6g} mean={kl.mean():.6g}")
    print(f"argmax agreement: {agree.sum()}/{agree.size}")
    if a["mode"] == 1 and b["mode"] == 1:
        same = (a["top_ids"][:, 0] == b["top_ids"][:, 0]).mean()
        print(f"top-1 agreement over all positions: {same:.4f}")


def info(a):
    print(f"n_tokens={a['n_tokens']} n_vocab={a['n_vocab']} mode={a['mode']} k={a['k']}")
    print("tokens[:16] =", a["tokens"][:16].tolist())
    last = a["logits"][-1] if a["mode"] == 0 else a["last"]
    print(f"last row: argmax={int(last.argmax())} max={last.max():.4f} min={last.min():.4f} finite={np.isfinite(last).all()}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "info":
        info(load(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "diff":
        diff(load(sys.argv[2]), load(sys.argv[3]))
    else:
        print(__doc__)
        sys.exit(1)
