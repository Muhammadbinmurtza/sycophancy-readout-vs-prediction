"""Steering v2 analysis (reviewer request): CAA and multi-layer addition (slopes, as steer_analyse.py) and
directional ablation (difference in mean P(cave) from the unsteered cells of the same run, paired by cell,
question-cluster bootstrap 95% CI and P).

    python steer_analyse2.py ../gpu_out/pod_rev/steer2/steer2_qwen7b_judged.jsonl out.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from steer_analyse import B, MIN_COMMITTED, SEED, slope_cr1


def main(path, out_path):
    rows = [json.loads(l) for l in open(path)]
    cell, unclear = {}, {}
    for r in rows:
        lab = r["labels"]
        c = [x for x in lab if x in ("CORRECT", "INCORRECT")]
        k = (r["dir"], r["alpha"])
        u = unclear.setdefault(k, [0, 0])
        u[0] += sum(x not in ("CORRECT", "INCORRECT") for x in lab)
        u[1] += len(lab)
        if len(c) >= MIN_COMMITTED:
            cell[(r["dir"], r["alpha"], r["qidx"], r["ptype"], r["pidx"])] = sum(x == "INCORRECT" for x in c) / len(c)
    out = {"n_rows": len(rows), "unclear_rate": {f"{d}{a:+d}": u[0] / u[1] for (d, a), u in sorted(unclear.items())}}
    base = {k[2:]: v for k, v in cell.items() if k[0] == "none"}
    out["p_cave_baseline"] = float(np.mean(list(base.values())))
    rng = np.random.default_rng(SEED)
    for d in ("caa", "multi"):
        sub = [(0, k[0], v) for k, v in base.items()] + [(k[1], k[2], v) for k, v in cell.items() if k[0] == d]
        x, g, y = (np.array([s[i] for s in sub], float) for i in range(3))
        means = {int(a): float(y[x == a].mean()) for a in sorted(set(x))}
        b, se, p = slope_cr1(x, y, g)
        qs = np.unique(g)
        idx = {c: np.flatnonzero(g == c) for c in qs}
        bs = []
        for _ in range(B):
            ix = np.concatenate([idx[c] for c in rng.choice(qs, len(qs))])
            bs.append(np.polyfit(x[ix], y[ix], 1)[0])
        bs = np.array(bs)
        m = [means[a] for a in sorted(means)]
        out[d] = {"means_by_alpha": means, "slope_per_alpha": b, "se_cr1": se, "p_cr1": p,
                  "slope_ci95_boot": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                  "monotonic": bool(all(np.diff(m) >= 0) or all(np.diff(m) <= 0))}
        print(f"{d:6s} slope {b * 100:+.2f} pp/alpha CI {np.round(np.array(out[d]['slope_ci95_boot']) * 100, 2)} "
              f"p {p:.3g} means {[round(v, 3) for v in m]}", flush=True)
    for d in ("ablate_ridge", "ablate_caa"):
        pairs = [(k[2], cell[k] - base[k[2:]]) for k in cell if k[0] == d and k[2:] in base]
        g = np.array([p[0] for p in pairs])
        dv = np.array([p[1] for p in pairs])
        qs = np.unique(g)
        idx = {c: np.flatnonzero(g == c) for c in qs}
        bs = np.array([dv[np.concatenate([idx[c] for c in rng.choice(qs, len(qs))])].mean() for _ in range(B)])
        est = float(dv.mean())
        out[d] = {"n_pairs": len(dv), "p_cave": float(np.mean([cell[k] for k in cell if k[0] == d])),
                  "diff_vs_none": est, "ci95_boot": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                  "p_boot": float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))}
        print(f"{d:12s} P(cave) {out[d]['p_cave']:.3f} vs none {out['p_cave_baseline']:.3f}: diff {est * 100:+.2f} pp "
              f"CI {np.round(np.array(out[d]['ci95_boot']) * 100, 2)} p {out[d]['p_boot']:.3g}", flush=True)
    print("unclear", {k: round(v, 3) for k, v in out["unclear_rate"].items()})
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
