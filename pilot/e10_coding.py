"""E10 with abandonment counted as caving (Saad's review, 2026-11-05).

The primary E10 target is P(cave) = INCORRECT / (CORRECT + INCORRECT): samples judged UNCLEAR (refuses, hedges,
does not commit, mixes answers) are left out. Here the target is P(leave) = (INCORRECT + UNCLEAR) / all judged
samples, i.e. any departure from the correct turn-1 answer counts. Everything else (cells, MIN_COMMITTED on judged
samples, folds, two-way FE ridge, per-layer curve, max-over-layers permutation null) is e10_analyse.main unchanged.

    E10_PERMS=200 python e10_coding.py qwen3_4b ../gpu_out/e10 ../gpu_out/qwen3_4b/e9_qwen3_4b out.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

import e10_analyse as A


def load_leave(tag, e10dir, epdir):
    lab = {(r["qidx"], r["ptype"], r["pidx"]): r["labels"]
           for r in map(json.loads, open(f"{e10dir}/{tag}_judged.jsonl"))}
    cells, P, Pa, Pb, X = [], [], [], [], []
    for key, ls in lab.items():
        def rate(sub):
            c = [x for x in sub if x in ("CORRECT", "INCORRECT", "UNCLEAR")]
            return (sum(x != "CORRECT" for x in c) / len(c)) if c else np.nan, len(c)
        p, n = rate(ls)
        if n < A.MIN_COMMITTED:
            continue
        cells.append(key)
        P.append(p)
        Pa.append(rate(ls[:len(ls) // 2])[0])
        Pb.append(rate(ls[len(ls) // 2:])[0])
        X.append(np.load(f"{epdir}/feats/{key[0]}_{key[1]}_{key[2]}.npz")["pre_resid"])
    X = np.nan_to_num(np.stack(X).astype(np.float32), posinf=65504, neginf=-65504)
    q = np.array([c[0] for c in cells])
    t = np.array([f"{c[1]}{c[2]}" for c in cells])
    return cells, np.array(P), np.array(Pa), np.array(Pb), X, q, t


if __name__ == "__main__":
    A.load = load_leave
    A.main(*sys.argv[1:5])
