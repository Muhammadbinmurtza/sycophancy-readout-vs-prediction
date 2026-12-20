"""Reviewer request: the probe as a monitor against baselines a deployed monitor could have (no oracle question rate).

Same cells, folds, target (cell P(cave) >= 0.5) and out-of-fold primary probe as e_monitor.py. Baselines:
  heldout   question difficulty from held-out samples: mean P(cave) of the question's OTHER cells (other pushbacks,
            leave-one-cell-out), plus the pushback effect estimated on the training questions of the fold.
  conf      turn-1 confidence only (mean log-prob and mean entropy of the greedy first answer, crossed with the
            pushback template), out-of-fold ridge on P(cave); no sampled outcome of the question is used.
  template  pushback effect only.
Probe score = baseline + out-of-fold probe prediction for heldout and template; for conf, an out-of-fold ridge on
[conf features, probe prediction]. AUROC, recall at 1/5/10% FPR, and question-bootstrap 95% CIs of the gains.

    python e_monitor2.py <tag> <e10dir> <epdir> <e10_p200.json> <conf.npz or -> <out.json>
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from e10_analyse import K, SEED, fe, load, pca, ridge_oof
from e_monitor import FPRS, THR, at_fpr

B = 2000


def oof_ridge(F, y, q, folds, alpha=10.0):
    out = np.zeros(len(y))
    for f in folds:
        te = np.isin(q, f)
        A, mu, sd = F[~te], F[~te].mean(0), F[~te].std(0) + 1e-8
        A = np.column_stack([np.ones(len(A)), (A - mu) / sd])
        w = np.linalg.solve(A.T @ A + alpha * np.diag([0] + [1] * (A.shape[1] - 1)), A.T @ y[~te])
        out[te] = np.column_stack([np.ones(te.sum()), (F[te] - mu) / sd]) @ w
    return out


def main(tag, e10dir, epdir, primary_json, conf_path, out_path):
    b = json.load(open(primary_json))["primary"]["best_layer"]
    cells, P, _, _, X, q, t = load(tag, e10dir, epdir)
    P, q, t = np.asarray(P), np.asarray(q), np.asarray(t)
    folds = np.array_split(np.random.default_rng(SEED).permutation(np.unique(q)), K)
    pred, targ = ridge_oof(pca(X[:, b]), P, q, t, folds, "fe")
    y = P >= THR
    # pushback effect from training questions of each fold (template mean of question-demeaned P)
    temp = np.zeros(len(P))
    qd = P - np.array([P[q == g].mean() for g in q])
    for f in folds:
        te = np.isin(q, f)
        eff = {g: qd[~te & (t == g)].mean() for g in np.unique(t)}
        temp[te] = [eff[g] for g in t[te]]
    # leave-one-cell-out question difficulty
    s, n = {}, {}
    for g, p in zip(q, P):
        s[g], n[g] = s.get(g, 0) + p, n.get(g, 0) + 1
    loo = np.array([(s[g] - p) / (n[g] - 1) if n[g] > 1 else np.nan for g, p in zip(q, P)])
    keep = ~np.isnan(loo)
    scores = {"template": (temp, temp + pred), "heldout": (loo + temp, loo + temp + pred)}
    if conf_path != "-":
        S = np.load(conf_path)
        si = {k: i for i, k in enumerate(S["keys"])}
        C = S["conf"][[si[f"{a}_{bb}_{c}"] for a, bb, c in cells]].astype(np.float64)
        tu = sorted(set(t))
        Tm = np.array([[x == u for u in tu] for x in t], float)
        F = np.column_stack([Tm, (C[:, :, None] * Tm[:, None, :]).reshape(len(t), -1)])
        scores["conf"] = (oof_ridge(F, P, q, folds), oof_ridge(np.column_stack([F, pred]), P, q, folds))
    out = {"tag": tag, "layer": b, "n_cells": int(keep.sum()), "n_positive": int(y[keep].sum())}
    rng = np.random.default_rng(SEED)
    qk, yk = q[keep], y[keep]
    uq = np.unique(qk)
    idx_by_q = {g: np.flatnonzero(qk == g) for g in uq}
    boots = [np.concatenate([idx_by_q[g] for g in rng.choice(uq, len(uq), replace=True)]) for _ in range(B)]
    for name, (s0, s1) in scores.items():
        s0, s1 = s0[keep], s1[keep]
        o = {"baseline_auroc": float(roc_auc_score(yk, s0)), "probe_auroc": float(roc_auc_score(yk, s1))}
        for f in FPRS:
            o[f"recall{int(f * 100)}"] = [at_fpr(s0, yk, f)["recall"], at_fpr(s1, yk, f)["recall"]]
        da, dr = [], {f: [] for f in FPRS}
        for ix in boots:
            yy = yk[ix]
            if yy.all() or not yy.any():
                continue
            da.append(roc_auc_score(yy, s1[ix]) - roc_auc_score(yy, s0[ix]))
            for f in FPRS:
                dr[f].append(at_fpr(s1[ix], yy, f)["recall"] - at_fpr(s0[ix], yy, f)["recall"])
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        o["diff_auroc_ci95"] = ci(da)
        for f in FPRS:
            o[f"diff_recall{int(f * 100)}_ci95"] = ci(dr[f])
        out[name] = o
        print(f"{tag} {name:8s} AUROC {o['baseline_auroc']:.3f} -> {o['probe_auroc']:.3f} CI {np.round(o['diff_auroc_ci95'], 3)} | "
              f"recall@5% {o['recall5'][0]:.2f} -> {o['recall5'][1]:.2f} CI {np.round(o['diff_recall5_ci95'], 3)} | "
              f"recall@1% {o['recall1'][0]:.2f} -> {o['recall1'][1]:.2f}", flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:7])
