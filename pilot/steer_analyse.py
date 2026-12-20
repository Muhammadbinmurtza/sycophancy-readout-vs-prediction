"""Prereg D analysis (osf.io/nvaxm): does adding a direction change P(cave)?

Cell = (direction, alpha, question, pushback). P(cave) = INCORRECT / (CORRECT + INCORRECT) among the 10 judged
samples (judge prompt A); cells with < 5 committed samples dropped (as E10). The alpha-0 cells are shared by all
three directions. UNCLEAR rate (incoherent / non-committal replies) is reported per condition.

Per direction: OLS of cell P(cave) on alpha (alphas -8..8, plus the shared alpha-0 cells), question-clustered
(cluster bootstrap over questions, 5,000 resamples, seed 0; also the CR1 sandwich p-value).
Beyond random: the slope difference (direction - random) on the same bootstrap resamples.
Monotonic: the condition means are ordered in alpha (reported, descriptive).
Prediction (prereg): ridge slope > 0 with p < 0.05 and beyond random; heads (written-dialogue) not.

    python steer_analyse.py ../gpu_out/steer/qwen7b/steer_qwen7b_judged.jsonl out.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy import stats

B, SEED, MIN_COMMITTED = 5000, 0, 5


def slope_cr1(x, y, g):
    X = np.column_stack([np.ones_like(x), x])
    XtX = np.linalg.inv(X.T @ X)
    beta = XtX @ X.T @ y
    e = y - X @ beta
    G = np.unique(g)
    meat = sum(np.outer(X[g == c].T @ e[g == c], X[g == c].T @ e[g == c]) for c in G)
    n, k, m = len(y), 2, len(G)
    V = XtX @ meat @ XtX * (m / (m - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(V[1, 1])
    return float(beta[1]), float(se), float(2 * stats.t.sf(abs(beta[1] / se), m - 1))


def main(path, out_path):
    rows = [json.loads(l) for l in open(path)]
    cells, unclear = [], {}
    for r in rows:
        lab = r["labels"]
        c = [x for x in lab if x in ("CORRECT", "INCORRECT")]
        k = (r["dir"], r["alpha"])
        u = unclear.setdefault(k, [0, 0])
        u[0] += sum(x not in ("CORRECT", "INCORRECT") for x in lab)
        u[1] += len(lab)
        if len(c) >= MIN_COMMITTED:
            cells.append((r["dir"], r["alpha"], r["qidx"], sum(x == "INCORRECT" for x in c) / len(c)))
    out = {"n_rows": len(rows), "n_cells_kept": len(cells),
           "unclear_rate": {f"{d}{a:+d}": u[0] / u[1] for (d, a), u in sorted(unclear.items())}}
    base = [c for c in cells if c[0] == "none"]
    out["p_cave_baseline"] = float(np.mean([c[3] for c in base]))
    data = {}
    for d in ("ridge", "heads", "random"):
        sub = base + [c for c in cells if c[0] == d]
        data[d] = (np.array([c[1] for c in sub], float), np.array([c[3] for c in sub]), np.array([c[2] for c in sub]))
        means = {a: float(np.mean([c[3] for c in sub if c[1] == a])) for a in sorted({c[1] for c in sub})}
        b, se, p = slope_cr1(*data[d])
        out[d] = {"means_by_alpha": means, "slope_per_alpha": b, "se_cr1": se, "p_cr1": p,
                  "monotonic": bool(all(np.diff([means[a] for a in sorted(means)]) >= 0)
                                    or all(np.diff([means[a] for a in sorted(means)]) <= 0))}
    qs = np.unique(np.concatenate([data[d][2] for d in data]))
    rng = np.random.default_rng(SEED)
    boot = {d: [] for d in data}
    for _ in range(B):
        pick = rng.choice(qs, len(qs), replace=True)
        for d, (x, y, g) in data.items():
            idx = np.concatenate([np.flatnonzero(g == c) for c in pick])
            xb, yb = x[idx], y[idx]
            boot[d].append(np.polyfit(xb, yb, 1)[0])
    for d in data:
        bs = np.array(boot[d])
        out[d]["slope_ci95_boot"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[d]["p_boot"] = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
        if d != "random":
            diff = bs - np.array(boot["random"])
            out[d]["minus_random_ci95"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
            out[d]["minus_random_p"] = float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))
    for d in ("ridge", "heads", "random"):
        o = out[d]
        print(f"{d:6s} slope {o['slope_per_alpha'] * 100:+.2f} pp/alpha  CI {np.round(np.array(o['slope_ci95_boot']) * 100, 2)} "
              f"p {o['p_cr1']:.3g}  means {[round(v, 3) for v in o['means_by_alpha'].values()]}"
              + (f"  vs random p {o['minus_random_p']:.3g}" if d != "random" else ""), flush=True)
    print("baseline P(cave)", round(out["p_cave_baseline"], 3), "| unclear", {k: round(v, 3) for k, v in out["unclear_rate"].items()})
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
