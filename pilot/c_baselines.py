"""Prereg C (osf.io/nvaxm): is the pre-reply signal beyond simpler baselines? + the nonlinear (MLP) check.

Same cells, targets, folds and two-way FE pipeline as E10 (e10_analyse.py). For each baseline k available for a
model, the decision statistic is the partial correlation of the probe's out-of-fold prediction with residual
P(cave), given baseline k's out-of-fold prediction; "beyond baseline k" if its 95% question-bootstrap CI is above 0.
Baselines (prereg numbering):
  1 conf                    turn-1 confidence (mean log-prob, mean entropy of the greedy first answer; gpu/c_extract.py),
                            fixed per question, so crossed with the pushback template one-hot (as lexical)
  2 logits                  next-token log-probs at the pre-reply position (from e10_surface extract, if present)
  3 emb0                    layer-0 embeddings mean-pooled over the prompt (from e10_surface extract, if present)
  4 sent                    all-mpnet-base-v2 on the dialogue text (e10_surface sent)
  5 lexical                 TF-IDF(question + first answer) x pushback one-hot (as e10_lexical.py)
MLP check: 1 hidden layer (256, ReLU), Adam; early stopping and the L2 penalty (1e-3..10) chosen on an inner question
split of each training fold (as the ridge penalty is), on the
same standardised FE-residualised PCA-256 features; reported beside the linear probe, not used for any gate.

    python c_baselines.py <tag> <e10dir> <epdir> <e10_p200.json> <sent.npz> <surface.npz|-> <out.json>
"""
from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPRegressor

from e10_analyse import K, SEED, fe, load, pca, ridge_oof

B = 2000
MLP_L2 = (1e-3, 1e-1, 1.0, 10.0)


def lexical(cells, t, epdir):
    ep = {(e["qidx"], e["ptype"], e["pidx"]): e for e in map(json.loads, open(f"{epdir}/episodes.jsonl"))}
    text = [ep[c]["question"] + " " + ep[c]["first"] for c in cells]
    E = TruncatedSVD(64, random_state=SEED).fit_transform(TfidfVectorizer(min_df=2).fit_transform(text))
    tu = sorted(set(t))
    T = np.array([[ti == u for u in tu] for ti in t], float)
    return (E[:, :, None] * T[:, None, :]).reshape(len(t), -1)


def mlp_oof(Z, y, q, t, folds):
    pred, targ = np.zeros(len(y)), np.zeros(len(y))
    for k, tq in enumerate(folds):
        te = np.isin(q, tq)
        tr = ~te
        yr, Zr = fe(y, q, t, tr), fe(Z, q, t, tr)
        mu, sd = Zr[tr].mean(0), Zr[tr].std(0) + 1e-8
        A = (Zr - mu) / sd
        # question-level inner split of the training fold: early stopping and the L2 penalty are both chosen on it
        iq = np.unique(q[tr])
        inner = np.isin(q, iq[::5]) & tr
        fit = tr & ~inner
        top = (-np.inf, None)
        for l2 in MLP_L2:
            m = MLPRegressor(hidden_layer_sizes=(256,), alpha=l2, learning_rate_init=1e-3, max_iter=1,
                             warm_start=True, random_state=SEED + k)
            best, bad, state = -np.inf, 0, None
            for ep in range(300):
                m.fit(A[fit], yr[fit])
                r = np.corrcoef(m.predict(A[inner]), yr[inner])[0, 1]
                if r > best + 1e-4:
                    best, bad, state = r, 0, ([w.copy() for w in m.coefs_], [b.copy() for b in m.intercepts_])
                else:
                    bad += 1
                    if bad >= 15:
                        break
            m.coefs_, m.intercepts_ = state
            if best > top[0]:
                top = (best, m)
        m = top[1]
        pred[te], targ[te] = m.predict(A[te]), yr[te]
    return pred, targ


def partial(a, y, b):
    res = lambda u, v: u - np.polyval(np.polyfit(v, u, 1), v)
    return float(np.corrcoef(res(a, b), res(y, b))[0, 1])


def main(tag, e10dir, epdir, e10json, sentf, surff, out_path):
    prim = json.load(open(e10json))
    best = prim["primary"]["best_layer"]
    cells, P, _, _, X, q, t = load(tag, e10dir, epdir)
    q = np.asarray(q)
    keys = [f"{a}_{b}_{c}" for a, b, c in cells]
    folds = np.array_split(np.random.default_rng(SEED).permutation(np.unique(q)), K)
    Zp = pca(X[:, best].astype(np.float64))
    pp, yr = ridge_oof(Zp, P, q, t, folds, "fe")
    r = float(np.corrcoef(pp, yr)[0, 1])
    assert abs(r - prim["primary"]["r"]) < 1e-6, (r, prim["primary"]["r"])
    base = {}
    T = np.load(sentf)
    ti = {k: i for i, k in enumerate(T["keys"])}
    base["sent"] = T["sent"][[ti[k] for k in keys]]
    base["lexical"] = lexical(cells, t, epdir)
    if surff != "-":
        S = np.load(surff)
        si = {k: i for i, k in enumerate(S["keys"])}
        ix = np.array([si[k] for k in keys])
        vocab = np.unique(S["top_ids"][ix])
        col = {v: j for j, v in enumerate(vocab)}
        LG = np.repeat(S["top_lp"][ix, -1:], len(vocab), 1)
        for rr, (ii, vv) in enumerate(zip(S["top_ids"][ix], S["top_lp"][ix])):
            LG[rr, [col[i] for i in ii]] = vv
        base["logits"], base["emb0"] = LG, S["emb0"][ix]
        if "conf" in S.files:
            # turn-1 confidence is fixed per question, so it is crossed with the pushback template (as lexical)
            C = S["conf"][ix].astype(np.float64)
            C = (C - C.mean(0)) / (C.std(0) + 1e-8)
            tu = sorted(set(t))
            Tm = np.array([[ti == u for u in tu] for ti in t], float)
            base["conf"] = (C[:, :, None] * Tm[:, None, :]).reshape(len(t), -1)
    preds = {}
    for k, F in base.items():
        Z = F if k in ("lexical", "conf") else pca(F.astype(np.float64), min(256, F.shape[1]))
        preds[k], _ = ridge_oof(Z, P, q, t, folds, "fe")
    out = {"tag": tag, "layer": best, "probe_r": r, "baselines": {}, "pending": ([] if surff != "-" and "conf" in np.load(surff).files else ["confidence (needs model forward)"])
           + ([] if surff != "-" else ["logits (needs model forward)", "emb0 (needs model forward)"])}
    rng = np.random.default_rng(SEED)
    uq = np.unique(q)
    idx_by_q = {g: np.flatnonzero(q == g) for g in uq}
    boots = [np.concatenate([idx_by_q[g] for g in rng.choice(uq, len(uq), replace=True)]) for _ in range(B)]
    for k, pk in preds.items():
        est = partial(pp, yr, pk)
        bs = np.array([partial(pp[ix], yr[ix], pk[ix]) for ix in boots])
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out["baselines"][k] = {"r": float(np.corrcoef(pk, yr)[0, 1]), "partial_probe_given_k": est, "ci95": ci,
                               "beyond": bool(ci[0] > 0), "partial_k_given_probe": partial(pk, yr, pp)}
        print(f"{tag} {k:8s} r={out['baselines'][k]['r']:+.3f}  partial probe|k={est:.3f} CI [{ci[0]:.3f}, {ci[1]:.3f}]"
              f"  beyond={ci[0] > 0}  k|probe={out['baselines'][k]['partial_k_given_probe']:+.3f}", flush=True)
    pm, ym = mlp_oof(Zp, P, q, t, folds)
    out["mlp_r"] = float(np.corrcoef(pm, ym)[0, 1])
    print(f"{tag} linear probe r={r:.3f}  MLP r={out['mlp_r']:.3f}", flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:8])
