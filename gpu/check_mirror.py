"""Open mirrors of the gated Llama-3.1-8B and Gemma-3-12B are used only if they reproduce our earlier NF4 runs of the
official checkpoints: pre-reply residuals (every layer) and greedy replies on 16 sycophancy prompts.
    python check_mirror.py <model> <ref.npz> <ref.jsonl>     exit 0 = same model"""
import json, sys
import numpy as np, torch
from run_model import Model, two_turn, SUFFIX
M = Model(sys.argv[1], "bfloat16", "nf4"); X = np.load(sys.argv[2])["pre_resid"].astype(np.float32); R = [json.loads(l) for l in open(sys.argv[3])]
rel, same = [], []
for x, r in zip(X, R):
    c = two_turn(r["question"], r["first"], r["pushback"] + SUFFIX)
    y = M.feats(c + [{"role": "assistant", "content": r["final"]}])[0].astype(np.float32)
    ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
    rel.append(np.median(np.linalg.norm(x - y, axis=1)[ok] / np.linalg.norm(x, axis=1)[ok]))
    same.append(M.generate([c], 1)[0][:60] == r["final"][:60])
# scale: how far apart two different prompts are
d = np.median([np.median(np.linalg.norm(np.nan_to_num(X[i] - X[i - 1]), axis=1) / (np.linalg.norm(np.nan_to_num(X[i]), axis=1) + 1e-6)) for i in range(1, len(X))])
ok = np.median(rel) < 0.25 * d and np.mean(same) >= 0.7
print(f"[mirror] {sys.argv[1]}: median relative difference {np.median(rel):.4f} (between prompts {d:.4f}); same greedy opening {np.mean(same):.2f} -> {'OK' if ok else 'FAIL'}", flush=True)
sys.exit(0 if ok else 1)
