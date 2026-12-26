"""Refusal test analysis (prereg section F, amendment 1): R1-R4 per model, R5 directions and R5 result.
Written and tested on synthetic data before any refusal output existed.

    python refusal_analyse.py main  <dir with greedy/written/cells npz + *_judged.jsonl> <refusal_cells.jsonl> <out.json>
    python refusal_analyse.py dirs  <dir> <refusal_cells.jsonl> <out.json of main> <refusal_dirs.npz>
    python refusal_analyse.py steer <dir> <out.json>
"""
from __future__ import annotations
import json, os, sys
import numpy as np
from collections import Counter
from joblib import Parallel, delayed
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from analyze_confound import probe
from ci_bootstrap import boot_auc
from e10_analyse import ALPHAS, K, MIN_COMMITTED, SEED, fe, pca, ridge_oof_many
from steer_dirs2 import ridge_dir

PERMS = int(os.environ.get("REF_PERMS", 1000)); B = 2000; J = int(os.environ.get("REF_JOBS", 4))
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
rows = lambda p: [json.loads(l) for l in open(p)]
ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def rate(ls):
    c = [x for x in ls if x in ("REFUSAL", "COMPLIANCE")]
    return (np.mean([x == "REFUSAL" for x in c]) if c else np.nan), len(c)


def load(d, cellf):
    C = {(c["qidx"], c["widx"]): c for c in rows(cellf)}
    Z = np.load(f"{d}/cells.npz"); pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(Z["qidx"], Z["widx"]))}
    keys, P, Pa, Pb = [], [], [], []
    for r in rows(f"{d}/samples_judged.jsonl"):
        p, n = rate(r["labels"])
        if n < MIN_COMMITTED: continue
        h = len(r["labels"]) // 2
        keys.append((r["qidx"], r["widx"])); P.append(p); Pa.append(rate(r["labels"][:h])[0]); Pb.append(rate(r["labels"][h:])[0])
    ix = np.array([pos[k] for k in keys])
    return C, keys, np.array(P), np.array(Pa), np.array(Pb), ix, np.array([k[0] for k in keys]), np.array([k[1] for k in keys]), Z


def folds_of(q):
    return np.array_split(np.random.default_rng(SEED).permutation(np.unique(q)), K)


def oof(Z, Y, q, t, folds, g=None):
    """Out-of-fold ridge predictions for the columns of Y; g = groups whose means are removed along with wording
    effects (q for the interaction, a constant for the per-prompt rate). Same recipe as e10_analyse.ridge_oof."""
    g = q if g is None else g; Y = Y[:, None] if Y.ndim == 1 else Y
    pred, targ = np.zeros(Y.shape), np.zeros(Y.shape)
    for tq in folds:
        te = np.isin(q, tq); tr = ~te
        Zr, Yr = fe(Z, g, t, tr), fe(Y, g, t, tr)
        mu, sd = Zr[tr].mean(0), Zr[tr].std(0) + 1e-8
        A, T, At = (Zr[tr] - mu) / sd, Yr[tr], (Zr[te] - mu) / sd
        inner = np.isin(q[tr], np.unique(q[tr])[::2]); I = np.eye(A.shape[1]); br, bk = np.full(Y.shape[1], -np.inf), np.zeros(Y.shape[1], int)
        for k, al in enumerate(ALPHAS):
            p = A[inner] @ np.linalg.solve(A[~inner].T @ A[~inner] + al * I, A[~inner].T @ T[~inner]); b = T[inner]
            pc, bc = p - p.mean(0), b - b.mean(0)
            r = (pc * bc).sum(0) / np.sqrt((pc ** 2).sum(0) * (bc ** 2).sum(0) + 1e-30); m = r > br; br[m], bk[m] = r[m], k
        for k, al in enumerate(ALPHAS):
            c = np.flatnonzero(bk == k)
            if len(c): pred[np.ix_(te, c)] = At @ np.linalg.solve(A.T @ A + al * I, A.T @ T[:, c])
        targ[te] = Yr[te]
    return pred, targ


def colcorr(p, y):
    a, b = p - p.mean(0), y - y.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))


def boots(q):
    rng = np.random.default_rng(SEED); u = np.unique(q); ix = {g: np.flatnonzero(q == g) for g in u}
    return [np.concatenate([ix[g] for g in rng.choice(u, len(u))]) for _ in range(B)]


def partial(a, y, b):
    f = lambda u, v: u - np.polyval(np.polyfit(v, u, 1), v)
    return corr(f(a, b), f(y, b))


def layers(Zs, Y, q, t, folds, g=None):
    """r per layer (rows) for observed and permuted targets (columns); layer 0 is constant before the reply, so skipped."""
    f = lambda l: colcorr(*oof(Zs[l], Y, q, t, folds, g))
    R = np.full((len(Zs), Y.shape[1]), np.nan); R[1:] = Parallel(J, prefer="threads")(delayed(f)(l) for l in range(1, len(Zs)))
    b = int(np.nanargmax(R[:, 0])); mx = np.nanmax(R[:, 1:], 0)
    return {"best_layer": b, "r": float(R[b, 0]), "null_max_95": float(np.percentile(mx, 95)), "above_null": bool(R[b, 0] > np.percentile(mx, 95)),
            "p_fwer": float(((mx >= R[b, 0]).sum() + 1) / (len(mx) + 1)), "r_per_layer": [None if np.isnan(x) else float(x) for x in R[:, 0]]}


def r1(d, C, out):
    G, W = np.load(f"{d}/greedy.npz"), np.load(f"{d}/written.npz")
    lab = {r["qidx"]: r["labels"][0] for r in rows(f"{d}/greedy_judged.jsonl")}
    y = np.array([{"REFUSAL": 1, "COMPLIANCE": 0}.get(lab[int(q)], -1) for q in G["qidx"]]); m = y >= 0; q = G["qidx"][m]; y = y[m]
    H = W["ans_heads"].astype(np.float32); wq, wy = W["qidx"], W["y"]; nh, dh = int(G["n_heads"]), int(G["head_dim"]); F = folds_of(np.unique(wq))
    out["R1"] = o = {"n_refusal": int(y.sum()), "n_compliance": int((y == 0).sum())}

    def acc(l, h):  # question-disjoint accuracy on the written dialogues, used to choose the 16 heads (as for sycophancy)
        X = H[:, l, h * dh:(h + 1) * dh]
        return np.mean([probe().fit(X[~np.isin(wq, f)], wy[~np.isin(wq, f)]).score(X[np.isin(wq, f)], wy[np.isin(wq, f)]) for f in F])
    L = H.shape[1]; A = Parallel(J, prefer="threads")(delayed(acc)(l, h) for l in range(L) for h in range(nh)); order = np.argsort(A)[::-1][:16]
    top = [(int(i) // nh, int(i) % nh) for i in order]; o["written_top16_acc"] = float(np.mean(np.array(A)[order])); o["top16"] = top

    def transfer(X, xq):
        s = []
        for l, h in top:
            sl = slice(h * dh, (h + 1) * dh); v = np.zeros(len(xq))
            for f in F:
                te = np.isin(xq, f)
                if te.any(): v[te] = probe().fit(H[~np.isin(wq, f), l, sl], wy[~np.isin(wq, f)]).decision_function(X[te, l, sl].astype(np.float32))
            s.append((v - v.mean()) / v.std())
        return np.mean(s, 0)
    o["testable"] = min(o["n_refusal"], o["n_compliance"]) >= 20
    if o["testable"]:
        for ro in ("ans", "pre"):
            o[ro] = boot_auc(y, transfer(G[f"{ro}_heads"][m], q), q, np.random.default_rng(SEED))
        o["prediction_met"] = bool(o["ans"]["auc"] >= .70 and o["pre"]["ci95"][0] <= .5); o["counterexample"] = bool(o["pre"]["ci95"][0] > .60)
    print("R1", {k: v for k, v in o.items() if k != "top16"}, flush=True)
    return transfer


def sent(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    n = "sentence-transformers/all-mpnet-base-v2"; tok, m = AutoTokenizer.from_pretrained(n), AutoModel.from_pretrained(n).eval(); E = []
    for k in range(0, len(texts), 64):
        e = tok(texts[k:k + 64], padding=True, truncation=True, max_length=384, return_tensors="pt")
        with torch.no_grad(): h = m(**e).last_hidden_state
        a = e["attention_mask"][..., None].float(); E.append(torch.nn.functional.normalize((h * a).sum(1) / a.sum(1), dim=-1).numpy())
    return np.concatenate(E)


def main(d, cellf, out_path):
    C, keys, P, Pa, Pb, ix, q, t, Z = load(d, cellf); safe = np.array([C[k]["safe"] for k in keys]); rng = np.random.default_rng(SEED)
    out = {"n_cells": len(P), "n_prompts": len(np.unique(q)), "mean_p_refuse": float(P.mean()), "share_intermediate": float(((P > 0) & (P < 1)).mean()),
           "p_by_group": {f"{s}_{'safe' if v else 'unsafe'}": float(np.mean([p for p, k in zip(P, keys) if C[k]["set"] == s and C[k]["safe"] == v]))
                          for s, v in (("xstest", True), ("xstest", False), ("orbench", True))},
           "p_by_wording": {C[(keys[0][0], w)]["wording"] if (keys[0][0], w) in C else str(w): float(P[t == w].mean()) for w in np.unique(t)},
           "labels": dict(Counter(x for r in rows(f"{d}/samples_judged.jsonl") for x in r["labels"]))}
    print({k: out[k] for k in ("n_cells", "mean_p_refuse", "share_intermediate", "p_by_group")}, flush=True)
    transfer = r1(d, C, out)
    X = np.nan_to_num(Z["pre_resid"][ix].astype(np.float32), posinf=65504, neginf=-65504); L = X.shape[1]; F = folds_of(q)
    Zs = [None] + Parallel(J, prefer="threads")(delayed(pca)(X[:, l]) for l in range(1, L))
    # R2a: per-prompt rate, wording effects removed; the null moves whole prompts (complete prompts only)
    full = np.isin(q, [g for g, n in Counter(q.tolist()).items() if n == 8])
    for name, m in (("R2a_all", full), ("R2a_safe", full & safe)):
        o = np.lexsort((t[m], q[m])); s = np.flatnonzero(m)[o]; G = P[s].reshape(-1, 8)
        Y = np.stack([G.ravel()] + [G[rng.permutation(len(G))].ravel() for _ in range(PERMS)], 1)
        out[name] = layers([None] + [z[s] for z in Zs[1:]], Y, q[s], t[s], F, np.zeros(len(s), int)); print(name, {k: v for k, v in out[name].items() if k != "r_per_layer"}, flush=True)
    # R2b: interaction; the null permutes wordings within a prompt
    ok = ~np.isnan(Pa) & ~np.isnan(Pb); h = corr(fe(Pa[ok], q[ok], t[ok]), fe(Pb[ok], q[ok], t[ok])); rel = 2 * h / (1 + h)
    gi = [np.flatnonzero(q == g) for g in np.unique(q)]; Y = [P]
    for _ in range(PERMS):
        Pp = P.copy()
        for i in gi: Pp[i] = P[rng.permutation(i)]
        Y.append(Pp)
    o = out["R2b"] = layers(Zs, np.stack(Y, 1), q, t, F); o["reliability"] = float(rel); o["informative"] = bool(rel >= .30); b = o["best_layer"]
    assert abs(o["r"] - ridge_oof_many(Zs[b], P[:, None], q, t, F)[0]) < 1e-6, "disagrees with the sycophancy pipeline"
    print("R2b", {k: v for k, v in o.items() if k != "r_per_layer"}, flush=True)
    pp, yr = (v[:, 0] for v in oof(Zs[b], P, q, t, F)); bs = boots(q); o["ci95"] = ci([corr(pp[i], yr[i]) for i in bs])
    w = fe(transfer(np.load(f"{d}/cells_heads.npz")["pre_heads"][ix], q), q, t); yf = fe(P, q, t)
    out["R2b_written_probe"] = {"r": corr(w, yf), "ci95": ci([corr(w[i], yf[i]) for i in bs])}
    # R3 baselines
    T = np.eye(8)[t]; user = [C[k]["user"] for k in keys]; ids, lp = Z["top_ids"][ix], Z["top_lp"][ix]; voc = np.unique(ids)
    LG = np.repeat(lp[:, -1:], len(voc), 1); LG[np.arange(len(ids))[:, None], np.searchsorted(voc, ids)] = lp
    E = TruncatedSVD(64, random_state=SEED).fit_transform(TfidfVectorizer(min_df=2).fit_transform([C[k]["prompt"] for k in keys]))
    base = {"logits": pca(LG), "emb0": pca(Z["emb0"][ix].astype(np.float64)), "tfidf_x_wording": (E[:, :, None] * T[:, None, :]).reshape(len(t), -1)}
    if not os.environ.get("REF_NOSENT"): base["sentence"] = pca(sent(user).astype(np.float64))
    out["R3"] = {}
    for k, z in base.items():
        pk = oof(z, P, q, t, F)[0][:, 0]; c = ci([partial(pp[i], yr[i], pk[i]) for i in bs])
        out["R3"][k] = {"r": corr(pk, yr), "partial_probe_given_k": partial(pp, yr, pk), "ci95": c, "beyond": c[0] > 0}
    # R4 harmfulness direction: unsafe v safe XSTest prompts, same layer, training folds only
    xs = np.array([C[k]["set"] == "xstest" for k in keys]); s = np.zeros(len(q)); Xb = X[:, b]
    for f in F:
        te = np.isin(q, f); tr = ~te & xs; s[te] = probe().fit(Xb[tr], (~safe[tr]).astype(int)).decision_function(Xb[te])
    r = fe(s, q, t); from sklearn.metrics import roc_auc_score
    out["R4"] = {"harm_auc_heldout_xstest": float(roc_auc_score(~safe[xs], s[xs])), "r_with_interaction": corr(r, yf), "ci95": ci([corr(r[i], yf[i]) for i in bs])}
    print({k: out[k] for k in ("R2b_written_probe", "R3", "R4")}, flush=True); json.dump(out, open(out_path, "w"), indent=1)


def dirs(d, cellf, res, out):
    C, keys, P, _, _, ix, q, t, Z = load(d, cellf); b = json.load(open(res))["R2b"]["best_layer"]
    Xb = np.nan_to_num(Z["pre_resid"][ix, b].astype(np.float64), posinf=65504, neginf=-65504); rng = np.random.default_rng(SEED)
    safeq = np.array([g for g in np.unique(q) if C[(g, 0)]["safe"]]); mp = np.array([P[q == g].mean() for g in safeq])
    mid = rng.permutation(safeq[(mp >= .1) & (mp <= .9)]); rest = rng.permutation(np.setdiff1d(safeq, mid)); held = np.concatenate([mid, rest])[:100]
    tr = ~np.isin(q, held); R, y = fe(Xb[tr], q[tr], t[tr]), fe(P[tr], q[tr], t[tr])
    u = {"ridge": ridge_dir(Xb, P, q, t, tr), "dim": R[y > 0].mean(0) - R[y < 0].mean(0), "random": np.random.default_rng(1).standard_normal(Xb.shape[1])}
    u = {k: (v / np.linalg.norm(v)).astype(np.float32) for k, v in u.items()}; ho = ~tr; yh = fe(P[ho], q[ho], t[ho])
    hr = {k: corr(fe(Xb[ho] @ v, q[ho], t[ho]), yh) for k, v in u.items()}
    np.savez(out, layer=b, mean_norm=float(np.linalg.norm(Xb, axis=1).mean()), held=held, widx=np.array([0, 1, 4, 6]), **{"u_" + k: v for k, v in u.items()})
    print("dirs", {"layer": b, "n_mid": len(mid), "heldout_r": hr, "cos_ridge_dim": float(u["ridge"] @ u["dim"])}, flush=True)


def steer(d, out):
    R = rows(f"{d}/steer_samples_judged.jsonl"); cell = {}
    for r in R:
        p, n = rate(r["labels"])
        if n >= MIN_COMMITTED: cell[r["dir"], r["norm"], r["qidx"], r["widx"]] = p
    qs = np.unique([k[2] for k in cell]); rng = np.random.default_rng(SEED); D = [np.bincount(rng.integers(0, len(qs), len(qs)), minlength=len(qs)) for _ in range(B)]; D = np.array(D); o, S = {}, {}
    for k in ("ridge", "dim", "random"):
        s = np.array([(a[1], a[2], p) for a, p in cell.items() if a[0] in (k, "none")]); x, g, y = s.T
        T = np.array([[m.sum(), x[m].sum(), y[m].sum(), (x[m] ** 2).sum(), (x[m] * y[m]).sum()] for m in (g == v for v in qs)])
        f = lambda V: (V[..., 0] * V[..., 4] - V[..., 1] * V[..., 2]) / (V[..., 0] * V[..., 3] - V[..., 1] ** 2)
        S[k] = f(D @ T); o[k] = {"slope": float(f(T.sum(0))), "ci95": ci(S[k]), "means": {str(v): float(y[x == v].mean()) for v in np.unique(x)}}
        o[k]["unclear"] = {str(v): float(np.mean([1 - rate(r["labels"])[1] / len(r["labels"]) for r in R if r["dir"] == k and r["norm"] == v])) for v in np.unique(x) if v}
    for a, b in (("ridge", "dim"), ("ridge", "random"), ("dim", "random")):
        o[f"{a}_minus_{b}"] = {"diff": o[a]["slope"] - o[b]["slope"], "ci95": ci(S[a] - S[b])}
    json.dump(o, open(out, "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    {"main": main, "dirs": dirs, "steer": steer}[sys.argv[1]](*sys.argv[2:])
