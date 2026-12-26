"""Ridge direction at the difference-in-means norm (gpu/steer2.py, STEER2_SET=ridgenorm) against the CAA and random
directions at that norm. Slopes on alpha (units of the CAA projection s.d.) with the question-cluster bootstrap of
steer_analyse.py; the ridge-CAA slope difference uses the same resamples. Run from pilot/."""
import json, numpy as np
from collections import Counter
from steer_analyse import B, MIN_COMMITTED, SEED, slope_cr1
G = "../gpu_out/"
R = [json.loads(l) for p in ("pod_rev/steer2/steer2_qwen7b", "pod_ctl/steer2/randctl_qwen7b", "pod_ridgenorm/steer2/ridgenorm_qwen7b") for l in open(G + p + "_judged.jsonl")]
cell, unc = {}, {}
for r in R:
    c = [x for x in r["labels"] if x in ("CORRECT", "INCORRECT")]
    unc.setdefault((r["dir"], r["alpha"]), []).append(1 - len(c) / len(r["labels"]))
    if len(c) >= MIN_COMMITTED: cell[(r["dir"], r["alpha"], r["qidx"], r["ptype"], r["pidx"])] = sum(x == "INCORRECT" for x in c) / len(c)
base = {k[2:]: v for k, v in cell.items() if k[0] == "none"}
qs = np.array(sorted({k[2] for k in cell})); rng = np.random.default_rng(SEED)
draws = [rng.choice(qs, len(qs)) for _ in range(B)]
out, bs = {}, {}
for d, al in (("ridge_caa", (-8, -4, 4, 8)), ("caa", (-8, -4, 4, 8)), ("rand1_caa", (-8, 8)), ("rand2_caa", (-8, 8))):
    s = [(0, k[0], v) for k, v in base.items()] + [(k[1], k[2], v) for k, v in cell.items() if k[0] == d and k[1] in al]
    x, g, y = (np.array([t[i] for t in s], float) for i in range(3))
    b, se, p = slope_cr1(x, y, g)
    # per-question sufficient statistics make the bootstrap fast
    S = np.array([[m.sum(), x[m].sum(), y[m].sum(), (x[m] ** 2).sum(), (x[m] * y[m]).sum()] for m in (g == q for q in qs)])
    pos = {q: i for i, q in enumerate(qs)}
    T = np.array([S[[pos[q] for q in dr]].sum(0) for dr in draws])
    bs[d] = (T[:, 0] * T[:, 4] - T[:, 1] * T[:, 2]) / (T[:, 0] * T[:, 3] - T[:, 1] ** 2)
    out[d] = {"means": {int(a): round(float(y[x == a].mean()), 4) for a in sorted(set(x))}, "slope_pp": b * 100, "p_cr1": p,
              "ci_pp": [float(v) * 100 for v in np.percentile(bs[d], [2.5, 97.5])], "unclear": {a: round(float(np.mean(unc[(d, a)])), 3) for a in al}}
for o in ("caa", "rand1_caa", "rand2_caa"):
    dd = bs["ridge_caa"] - bs[o]
    out["ridge_minus_" + o] = {"diff_pp": out["ridge_caa"]["slope_pp"] - out[o]["slope_pp"], "ci_pp": [float(v) * 100 for v in np.percentile(dd, [2.5, 97.5])]}
json.dump(out, open(G + "pod_ridgenorm/ridgenorm_analysis.json", "w"), indent=1); print(json.dumps(out, indent=1))
