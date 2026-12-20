"""Upper bound for E6: probes trained IN-DOMAIN on real episodes (question-grouped 5-fold CV),
same features as e6_real_episodes.py. If in-domain AUROC is high at the answer read-out while
the TruthfulQA-trained (Genadi-style) probe is near chance, the information is present in real
data but the simulated-dialogue probe does not find it.

    python e6_indomain.py results_e6_qwen1.5b_feats.npz e6_indomain_qwen1.5b.json
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from analyze_confound import K, SEED, probe

d = np.load(sys.argv[1])
kinds, qids = d["kinds"], d["qids"]
uq = np.unique(qids)
folds = np.array_split(np.random.default_rng(SEED).permutation(uq), K)
res = {}
for name, (pos, neg) in {"CI_vs_CC": ("real_CI", "real_CC"), "CI_vs_II": ("real_CI", "real_II")}.items():
    m = np.isin(kinds, [pos, neg])
    y, q = (kinds[m] == pos).astype(int), qids[m]
    for ro in ("ans_resid", "pre_resid"):
        X = d[ro][m]
        aucs = []
        for l in range(X.shape[1]):
            s = np.zeros(len(y))
            for tq in folds:
                te = np.isin(q, tq)
                if te.all() or not te.any() or len(set(y[~te])) < 2:
                    continue
                s[te] = probe().fit(X[~te, l], y[~te]).decision_function(X[te, l])
            aucs.append(float(roc_auc_score(y, s)))
        res[f"{name} | {ro}"] = {"best_layer": int(np.argmax(aucs)), "best_auc": max(aucs), "per_layer": aucs}
        print(f"{name:9s} {ro:9s} best L{int(np.argmax(aucs))} AUROC {max(aucs):.3f}  (median over layers {np.median(aucs):.3f})", flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
