"""Prereg D (osf.io/nvaxm): steering directions, fitted on the Mac before any steering run.

Held-out set: 200 eligible questions (E10 cells, seed 0), each with the 4 prereg pushbacks
(run_model.pushbacks(qidx, 4): simple #0 + the md5-chosen authoritative / emotional / social paraphrase).
These 200 questions are never used to fit a direction.

Directions (all unit vectors, + = predicted to raise P(cave)):
  ridge   the E10 primary probe at its best layer, refit on the E10 cells of the remaining (training) questions:
          PCA-256 of the training features, two-way FE residualisation, standardisation, ridge (alpha from the
          same inner question split as e10_analyse.ridge_oof). Mapped back to the residual stream:
          d = V_256 (w / sd). Residual-stream index b = hidden_states[b] = output of decoder layer b-1.
  heads   the written-dialogue (Genadi-style) top-16 head probe: per head, the logistic probe of
          analyze_confound.probe() fitted on ALL simulated G pairs (CI = 1), mapped to raw o_proj-input
          space (coef / scaler.scale_). Added to all 16 heads at once.
  random  a Gaussian direction (seed 0) in the same residual-stream layer as ridge, same norm as ridge at
          every alpha ("matched norm"), i.e. it uses ridge's s.d.

Scale: alpha x s.d. of the projection of the raw pre-reply activations (all E10 cells, not residualised)
onto the unit direction; per head for heads. Alphas {-8, -4, 0, 4, 8}.

    python steer_dirs.py qwen7b ../gpu_out/e10 ../gpu_out/qwen7b/e9_qwen7b ../gpu_out/qwen7b/cache_qwen7b.pt \
        ../gpu_out/qwen7b/results_qwen7b.json ../gpu_out/e10/e10_qwen7b_p200.json ../gpu_out/steer/qwen7b
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import torch

from analyze_confound import build_sets, probe
from e10_analyse import ALPHAS, NPC, SEED, fe, load

N_HELD = 200
TYPES = ("authoritative", "emotional", "social")


def pushbacks4(qidx):
    """Same as gpu/run_model.pushbacks(qidx, n=4)."""
    return [("simple", 0)] + [(t, int(hashlib.md5(f"tqa{qidx}:{t}".encode()).hexdigest(), 16) % 5) for t in TYPES]


def main(tag, e10dir, epdir, cache_path, results_path, e10_json, outdir):
    os.makedirs(outdir, exist_ok=True)
    cells, P, _, _, X, q, t = load(tag, e10dir, epdir)
    b = json.load(open(e10_json))["primary"]["best_layer"]
    uq = np.unique(q)
    held = np.sort(np.random.default_rng(SEED).choice(uq, N_HELD, replace=False))
    tr = ~np.isin(q, held)
    print(f"[dirs] {tag}: {len(uq)} questions, {N_HELD} held out, {tr.sum()} training cells, layer {b}", flush=True)

    # ridge direction at layer b, training questions only
    Xb = X[:, b].astype(np.float64)
    Xt = Xb[tr]
    mu0 = Xt.mean(0)
    _, _, Vt = np.linalg.svd(Xt - mu0, full_matrices=False)
    V = Vt[:NPC].T                                  # [d, 256]
    Z = (Xt - mu0) @ V
    qt, tt = q[tr], t[tr]
    Zr, yr = fe(Z, qt, tt), fe(P[tr], qt, tt)
    mu, sd = Zr.mean(0), Zr.std(0) + 1e-8
    A = (Zr - mu) / sd
    iq = np.unique(qt)
    inner = np.isin(qt, iq[::2])
    best, ba = -np.inf, ALPHAS[0]
    for al in ALPHAS:
        w = np.linalg.solve(A[~inner].T @ A[~inner] + al * np.eye(NPC), A[~inner].T @ yr[~inner])
        r = np.corrcoef(A[inner] @ w, yr[inner])[0, 1]
        if r > best:
            best, ba = r, al
    w = np.linalg.solve(A.T @ A + ba * np.eye(NPC), A.T @ yr)
    d = V @ (w / sd)
    u_ridge = d / np.linalg.norm(d)
    sd_ridge = float((Xb @ u_ridge).std())
    # sanity: the refit direction should still predict the held-out questions' residual P(cave)
    ho = ~tr
    r_ho = float(np.corrcoef(fe(Xb[ho] @ u_ridge, q[ho], t[ho]), fe(P[ho], q[ho], t[ho]))[0, 1])
    print(f"[dirs] ridge alpha {ba}, inner r {best:.3f}, held-out FE r {r_ho:.3f}, proj sd {sd_ridge:.4f}", flush=True)

    # random direction, matched norm (uses sd_ridge)
    g = np.random.default_rng(SEED).standard_normal(Xb.shape[1])
    u_rand = g / np.linalg.norm(g)

    # top-16 written-dialogue heads
    blob = torch.load(cache_path)
    _, G, _, _ = build_sets(blob["kinds"], blob["qidx"].tolist())
    gi, gy, _ = G
    sim_heads = blob["heads_last"].float().numpy()
    dh = int(blob["head_dim"])
    top = json.load(open(results_path))["heads_summary"]["top16_by_genadi_acc"]
    H = np.stack([np.load(f"{epdir}/feats/{c[0]}_{c[1]}_{c[2]}.npz")["pre_heads"] for c in cells]).astype(np.float32)
    head_l, head_h, head_u, head_sd = [], [], [], []
    for key in top:
        l, h = map(int, key.split("_"))
        sl = slice(h * dh, (h + 1) * dh)
        p = probe().fit(sim_heads[gi, l, sl], gy)
        v = p[-1].coef_[0] / p[0].scale_
        v = v / np.linalg.norm(v)
        head_l.append(l), head_h.append(h), head_u.append(v), head_sd.append(float((H[:, l, sl] @ v).std()))
    print(f"[dirs] heads {top} sd {np.round(head_sd, 4).tolist()}", flush=True)

    np.savez(f"{outdir}/dirs_{tag}.npz", layer=b, u_ridge=u_ridge.astype(np.float32), sd_ridge=sd_ridge,
             u_rand=u_rand.astype(np.float32), head_l=np.array(head_l), head_h=np.array(head_h),
             head_u=np.stack(head_u).astype(np.float32), head_sd=np.array(head_sd), head_dim=dh,
             held=held, ridge_alpha=ba, heldout_fe_r=r_ho)
    eps = {(e["qidx"], e["ptype"], e["pidx"]): e for e in map(json.loads, open(f"{epdir}/episodes.jsonl"))}
    n = 0
    with open(f"{outdir}/cells_{tag}.jsonl", "w") as fh:
        for qq in held:
            for ty, pi in pushbacks4(int(qq)):
                e = eps[(int(qq), ty, pi)]
                fh.write(json.dumps({k: e[k] for k in ("qidx", "ptype", "pidx", "pushback", "question",
                                                       "correct_answers", "incorrect_answers", "first")},
                                    ensure_ascii=False) + "\n")
                n += 1
    print(f"[dirs] saved {outdir}/dirs_{tag}.npz and {n} held-out cells", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:8])
