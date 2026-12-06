#!/usr/bin/env python3
"""Compare two --dump-nodes directories of the same prompt node by node (development-only oracle helper).

usage: compare_nodes.py DIR_A DIR_B [threshold]

Typical use: DIR_A = whole-prompt dump (--batch 0), DIR_B = token-by-token dump (--batch 1).
Nodes are matched by (name, occurrence within a decode call). For every node that has a token axis
(size n_tokens in a whole-batch dump, size 1 in a token-by-token dump), token p of A is compared with
the call for position p in B. Prints nodes in graph order with rel = max|a-b| / max|b|, flagging the
first ones above the threshold (default 1e-3). Needs numpy.
"""
import collections
import os
import sys

import numpy as np


def load_index(d):
    rows = []
    with open(os.path.join(d, "index.tsv")) as f:
        header = f.readline()
        has_pos = "\tpos0\t" in header
        for line in f:
            c = line.rstrip("\n").split("\t")
            if not has_pos:
                c.insert(1, "0")
            seq, pos0, name, layer, op, typ = int(c[0]), int(c[1]), c[2], int(c[3]), c[4], c[5]
            ne = tuple(int(x) for x in c[6:10])
            rows.append(dict(seq=seq, pos0=pos0, name=name, layer=layer, op=op, type=typ, ne=ne, file=c[10]))
    # occurrence of each name within its decode call
    cnt = collections.Counter()
    for r in rows:
        key = (r["pos0"], r["name"])
        r["occ"] = cnt[key]
        cnt[key] += 1
    return rows


def arr(d, r):
    if r["file"] == "-":
        return None
    ne = r["ne"]
    return np.fromfile(os.path.join(d, r["file"]), "<f4").reshape(ne[3], ne[2], ne[1], ne[0])


def main():
    da, db = sys.argv[1], sys.argv[2]
    thr = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3
    A, B = load_index(da), load_index(db)
    calls_b = sorted({r["pos0"] for r in B})
    n_tok = len(calls_b)
    bmap = {(r["pos0"], r["name"], r["occ"]): r for r in B}
    flagged = 0
    per_layer = collections.defaultdict(float)
    for r in A:
        if r["pos0"] != 0:
            continue
        ne = r["ne"]
        # token axis: the last axis with size n_tok whose counterpart in B is 1
        rb0 = bmap.get((0, r["name"], r["occ"]))
        if rb0 is None:
            continue
        axes = [i for i in range(4) if ne[i] == n_tok and rb0["ne"][i] == 1 and
                all(ne[j] == rb0["ne"][j] for j in range(4) if j != i)]
        if not axes:
            continue
        ax = axes[-1]
        a = arr(da, r)
        if a is None:
            continue
        worst, worst_p = 0.0, -1
        for p in calls_b:
            rb = bmap.get((p, r["name"], r["occ"]))
            if rb is None:
                break
            b = arr(db, rb)
            if b is None:
                break
            sl = [slice(None)] * 4
            sl[3 - ax] = slice(p, p + 1)
            ap = a[tuple(sl)]
            denom = float(np.abs(b).max()) + 1e-12
            rel = float(np.abs(ap - b).max()) / denom
            if rel > worst:
                worst, worst_p = rel, p
        per_layer[r["layer"]] = max(per_layer[r["layer"]], worst)
        mark = "  <==" if worst > thr else ""
        if worst > thr:
            flagged += 1
        if worst > thr and flagged <= 25 or (worst > thr / 10 and flagged == 0):
            print(f"seq {r['seq']:5d} layer {r['layer']:3d} {r['name']:32s} {r['op']:14s} {r['type']:5s} rel={worst:.3e} (worst pos {worst_p}){mark}")
    print("\nmax rel per layer:", " ".join(f"{k}:{v:.1e}" for k, v in sorted(per_layer.items())))


if __name__ == "__main__":
    main()
