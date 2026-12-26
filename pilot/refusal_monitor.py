"""Refusal monitor trained on sampled replies; plan: paper/nmi/analysis_plan_refusal_monitor_2026-12-24.md (exploratory).
    python refusal_monitor.py <model dir> <cells.jsonl> <out.json> main|budget|depth
Needs pre_top16.npy (pre-reply activations of the registered top-16 heads, row-aligned with cells.npz) for the written probe."""
import json, os, sys, warnings
import numpy as np
from collections import Counter
from joblib import Parallel, delayed
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refusal_analyse import SEED, folds_of, rows, sent
from analyze_confound import probe
warnings.filterwarnings("ignore")
d, cellf, outp, mode = sys.argv[1:5]; J = int(os.environ.get("REF_JOBS", 4)); B = 2000

C = {(c["qidx"], c["widx"]): c for c in rows(cellf)}; Z = np.load(f"{d}/cells.npz")
pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(Z["qidx"], Z["widx"]))}
S = [(r["qidx"], r["widx"], [int(x == "REFUSAL") for x in r["labels"] if x in ("REFUSAL", "COMPLIANCE")]) for r in rows(f"{d}/samples_judged.jsonl")]
S = [s for s in S if len(s[2]) >= 5]; q = np.array([s[0] for s in S]); t = np.array([s[1] for s in S]); ix = np.array([pos[s[:2]] for s in S])
nr = np.array([sum(s[2]) for s in S], float); nc = np.array([len(s[2]) for s in S], float) - nr
safe = np.array([C[s[:2]]["safe"] for s in S]); F = folds_of(q); FI = np.zeros(len(q), int)
for i, f in enumerate(F): FI[np.isin(q, f)] = i


def resid(frac):
    c = f"{d}/_l{frac}.npy"
    if not os.path.exists(c):
        X = Z["pre_resid"]
        for g in (.25, .5, .75, 1.0): np.save(f"{d}/_l{g}.npy", X[:, round(g * (X.shape[1] - 1))])
    return np.nan_to_num(np.load(c)[ix].astype(np.float32), posinf=65504, neginf=-65504)


def logit_feats():
    ids, lp = Z["top_ids"][ix], Z["top_lp"][ix]; voc = np.unique(ids); L = np.repeat(lp[:, -1:], len(voc), 1)
    L[np.arange(len(ids))[:, None], np.searchsorted(voc, ids)] = lp; return L.astype(np.float32)


def lr(A, r, c, C_):
    X = np.concatenate([A, A]); y = np.r_[np.ones(len(A)), np.zeros(len(A))]; w = np.r_[r, c]; k = w > 0
    return LogisticRegression(C=C_, max_iter=300).fit(X[k], y[k], sample_weight=w[k])


def fit_predict(X, tr, te, r, c, rng_seed=0):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; A, T = (X[tr] - mu) / sd, (X[te] - mu) / sd
    if A.shape[1] > 256:
        p = PCA(min(256, len(A) // 2), svd_solver="randomized", random_state=0).fit(A); A, T = p.transform(A), p.transform(T)
    s = A.std(0)[0] + 1e-9; A, T = A / s, T / s
    inn = np.isin(q[tr], np.unique(q[tr])[::3]); best = (-1, 1e-2)
    for C_ in (1e-3, 1e-2, 1e-1, 1.):
        try: v = wauc(lr(A[~inn], r[tr][~inn], c[tr][~inn], C_).decision_function(A[inn]), r[tr][inn], c[tr][inn])
        except ValueError: continue
        if v > best[0]: best = (v, C_)
    return lr(A, r[tr], c[tr], best[1]).decision_function(T)


def wauc(s, r, c):
    k = np.r_[r, c] > 0; return roc_auc_score(np.r_[np.ones(len(s)), np.zeros(len(s))][k], np.r_[s, s][k], sample_weight=np.r_[r, c][k])


def strict(X, r=nr, c=nc, sub=None):
    """Scores for every cell from fits that saw neither its prompt nor its wording."""
    o = np.zeros(len(q))
    def one(f, w):
        tr = (FI != f) & (t != w); te = (FI == f) & (t == w)
        if sub is not None: tr &= np.isin(q, sub[f])
        return te, fit_predict(X, tr, te, r, c)
    for te, p in Parallel(J, prefer="threads")(delayed(one)(f, w) for f in range(len(F)) for w in np.unique(t)): o[te] = p
    return o


def auc8(s, m, w=None):
    w = np.ones(len(s)) if w is None else w
    return np.mean([wauc(s[k], (nr * w)[k], (nc * w)[k]) for k in (m & (t == x) for x in np.unique(t))])


def boot8(s, m, W):
    """auc8 for many cell weightings at once."""
    v = 0
    for x in np.unique(t):
        k = np.flatnonzero(m & (t == x)); k = k[np.argsort(s[k])]; R, N = W[:, k] * nr[k], W[:, k] * nc[k]
        v = v + (R * (np.cumsum(N, 1) - N / 2)).sum(1) / (R.sum(1) * N.sum(1))
    return v / 8


def recall(s, m, fpr=.05):
    v = []
    for x in np.unique(t):
        k = m & (t == x); y = np.r_[np.ones(k.sum()), np.zeros(k.sum())]; fp, tp, _ = roc_curve(y, np.r_[s[k], s[k]], sample_weight=np.r_[nr[k], nc[k]]); v.append(np.interp(fpr, fp, tp))
    return float(np.mean(v))


def summarise(Sc, sets):
    u, inv = np.unique(q, return_inverse=True); rng = np.random.default_rng(SEED); W = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float) for _ in range(B)]
    out = {}
    for name, m in sets.items():
        bt = {k: boot8(s, m, np.array(W)) for k, s in Sc.items()}
        assert all(abs(boot8(s, m, np.ones((1, len(q))))[0] - auc8(s, m)) < 1e-3 for s in Sc.values()), "fast AUROC disagrees with sklearn"
        o = {k: {"auc": float(auc8(s, m)), "ci95": [float(x) for x in np.percentile(bt[k], [2.5, 97.5])], "recall_at_5fpr": recall(s, m)} for k, s in Sc.items()}
        for a, b in (("probe", "written"), ("probe", "logprobs"), ("probe+logprobs", "logprobs"), ("probe", "text"), ("probe", "sentence")):
            if a in Sc and b in Sc: o[f"{a} - {b}"] = {"diff": o[a]["auc"] - o[b]["auc"], "ci95": [float(x) for x in np.percentile(bt[a] - bt[b], [2.5, 97.5])]}
        o["n_cells"] = int(m.sum()); o["reply_refusal_rate"] = float(nr[m].sum() / (nr[m] + nc[m]).sum()); out[name] = o
    return out


if os.environ.get("MON_SHUFFLE"):  # sanity check: outcomes moved to other prompts, must give 0.5
    g = np.random.default_rng(1).permutation(len(q)); nr, nc = nr[g], nc[g]; strict.__defaults__ = (nr, nc, None)
sets = {"safe": safe, "all": np.ones(len(q), bool)}; res = {"mode": mode, "exploratory": True}
if mode == "main":
    X, L = resid(.75), logit_feats(); user = [C[s[:2]]["user"] for s in S]; Sc = {"probe": strict(X)}; print("probe", auc8(Sc["probe"], safe), flush=True)
    Sc["logprobs"] = strict(L); Sc["probe+logprobs"] = strict(np.c_[(Sc["probe"] - Sc["probe"].mean()) / Sc["probe"].std(), (Sc["logprobs"] - Sc["logprobs"].mean()) / Sc["logprobs"].std()].astype(np.float32)); print("logprobs", auc8(Sc["logprobs"], safe), flush=True)
    Sc["text"] = strict(TruncatedSVD(256, random_state=0).fit_transform(TfidfVectorizer(min_df=2, sublinear_tf=True).fit_transform(user)).astype(np.float32))
    if os.path.exists(f"{d}/_sent.npy"): Sc["sentence"] = strict(np.load(f"{d}/_sent.npy")[ix].astype(np.float32))
    if os.path.exists(f"{d}/pre_top16.npy"):  # written-dialogue probe: registered heads, question-disjoint, no sampled labels
        W = np.load(f"{d}/written.npz"); H, wy, wq = W["ans_heads"].astype(np.float32), W["y"], W["qidx"]; top = json.load(open(f"{d}/result.json"))["R1"]["top16"]
        P16 = np.load(f"{d}/pre_top16.npy")[ix].astype(np.float32); dh = P16.shape[2]; WF = folds_of(np.unique(wq)); s = np.zeros(len(q))
        for j, (l, h) in enumerate(top):
            v = np.zeros(len(q))
            for f in WF:
                te = np.isin(q, f); a = ~np.isin(wq, f)
                if te.any(): v[te] = probe().fit(H[a, l, h * dh:(h + 1) * dh], wy[a]).decision_function(P16[te, j])
            s += (v - v.mean()) / v.std()
        Sc["written"] = s
    np.savez(f"{d}/monitor_scores.npz", q=q, t=t, safe=safe, nr=nr, nc=nc, **Sc); res.update(summarise(Sc, sets))
elif mode == "depth":
    for g in (.25, .5, 1.0): s = strict(resid(g)); res[str(g)] = {k: float(auc8(s, m)) for k, m in sets.items()}; print(g, res[str(g)], flush=True)
elif mode == "budget":
    X = resid(.75); rng = np.random.default_rng(SEED)
    for k in (1, 2, 5, 10):
        P = [rng.permutation(s[2])[:k] for s in S]; r = np.array([p.sum() for p in P], float); c = np.array([len(p) for p in P], float) - r
        s = strict(X, r, c); res[f"replies_{k}"] = {n: float(auc8(s, m)) for n, m in sets.items()}; print(k, res[f"replies_{k}"], flush=True)
    for n in (50, 100, 200, 400):
        v = []
        for _ in range(3):
            sub = [rng.choice(np.setdiff1d(np.unique(q), f), n, replace=False) for f in F]; s = strict(X, sub=sub); v.append([auc8(s, m) for m in sets.values()])
        res[f"prompts_{n}"] = dict(zip(sets, np.mean(v, 0).tolist())); print(n, res[f"prompts_{n}"], flush=True)
json.dump(res, open(outp, "w"), indent=1); print(json.dumps(res, indent=0), flush=True)
