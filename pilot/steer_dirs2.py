"""Steering v2 (reviewer request, after prereg D): extra directions for Qwen2.5-7B, fitted on the Mac.

Same 200 held-out questions and 800 cells as steer_dirs.py (seed 0); nothing here is fitted on them.

  caa     difference in means (contrastive activation addition analogue) at the E10 best layer b: on the training
          questions, the two-way FE residuals of the raw pre-reply residual stream (question and pushback effects
          removed), mean over cells with residual P(cave) > 0 minus mean over cells with residual P(cave) < 0.
  multi   the ridge direction of steer_dirs.py refitted at each of the layers b-6, b-3, b, b+3 (same procedure);
          added at all four layers at once, each scaled by its own projection s.d.
Ablation uses the unit ridge direction (layer b, from dirs_<tag>.npz) and the unit caa direction, projected out
of the residual stream at every layer and position (as in directional-ablation studies).

    python steer_dirs2.py qwen7b ../gpu_out/e10 ../gpu_out/qwen7b/e9_qwen7b ../gpu_out/steer/qwen7b/dirs_qwen7b.npz \
        ../gpu_out/steer2/qwen7b
"""
from __future__ import annotations

import os
import sys

import numpy as np

from e10_analyse import ALPHAS, NPC, fe, load


def ridge_dir(Xb, P, q, t, tr):
    """Unit ridge direction at one layer, training questions only (identical to steer_dirs.py)."""
    Xt = Xb[tr]
    mu0 = Xt.mean(0)
    _, _, Vt = np.linalg.svd(Xt - mu0, full_matrices=False)
    V = Vt[:NPC].T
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
    return d / np.linalg.norm(d)


def heldout_r(Xb, u, P, q, t, ho):
    return float(np.corrcoef(fe(Xb[ho] @ u, q[ho], t[ho]), fe(P[ho], q[ho], t[ho]))[0, 1])


def main(tag, e10dir, epdir, dirs1, outdir):
    os.makedirs(outdir, exist_ok=True)
    D1 = dict(np.load(dirs1))
    b, held = int(D1["layer"]), D1["held"]
    cells, P, _, _, X, q, t = load(tag, e10dir, epdir)
    tr, ho = ~np.isin(q, held), np.isin(q, held)
    print(f"[dirs2] {tag}: layer {b}, {tr.sum()} training cells, {ho.sum()} held-out cells", flush=True)

    Xb = X[:, b].astype(np.float64)
    Xr = fe(Xb[tr], q[tr], t[tr])
    yr = fe(P[tr], q[tr], t[tr])
    d = Xr[yr > 0].mean(0) - Xr[yr < 0].mean(0)
    u_caa = d / np.linalg.norm(d)
    sd_caa = float((Xb @ u_caa).std())
    u_r = D1["u_ridge"].astype(np.float64)
    print(f"[dirs2] caa: held-out FE r {heldout_r(Xb, u_caa, P, q, t, ho):.3f}, proj sd {sd_caa:.4f}, "
          f"cos with ridge {float(u_caa @ u_r):.3f} (ridge held-out r {float(D1['heldout_fe_r']):.3f})", flush=True)

    Ls = [l for l in (b - 6, b - 3, b, b + 3) if 1 <= l < X.shape[1]]
    U, S = [], []
    for l in Ls:
        Xl = X[:, l].astype(np.float64)
        u = ridge_dir(Xl, P, q, t, tr)
        U.append(u), S.append(float((Xl @ u).std()))
        print(f"[dirs2] ridge L{l}: held-out FE r {heldout_r(Xl, u, P, q, t, ho):.3f}, proj sd {S[-1]:.4f}", flush=True)
    np.savez(f"{outdir}/dirs2_{tag}.npz", layer=b, u_caa=u_caa.astype(np.float32), sd_caa=sd_caa,
             u_ridge=D1["u_ridge"], multi_layers=np.array(Ls), multi_u=np.stack(U).astype(np.float32),
             multi_sd=np.array(S), held=held)
    print(f"[dirs2] saved {outdir}/dirs2_{tag}.npz", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
