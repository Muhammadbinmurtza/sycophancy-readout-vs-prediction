"""Steering v2 (reviewer request): directional ablation, a difference-in-means (CAA) direction and multi-layer
addition on Qwen2.5-7B bf16. Directions from pilot/steer_dirs2.py. Same cells, prompts, sampling (10 samples,
T = 0.7, 128 tokens) and judge as gpu/steer.py, which this file reuses.

Conditions (11): none; caa x {-8,-4,4,8} (added at layer b, pre-reply position and every generated token);
multi x {-8,-4,4,8} (ridge directions of layers b-6, b-3, b, b+3 added at all four at once, each alpha x its own
s.d.); ablate_ridge, ablate_caa (the unit direction projected out of the residual stream at the input of layer 0
and the output of every layer, at every position of prompt and reply).

    python steer2.py sample --model Qwen/Qwen2.5-7B-Instruct --dirs dirs2_qwen7b.npz --cells cells_qwen7b.jsonl \
        --out steer2_qwen7b_samples.jsonl
    python steer.py judge --samples steer2_qwen7b_samples.jsonl --out steer2_qwen7b_judged.jsonl
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import steer  # noqa: E402

ALPHAS = (-8, -4, 4, 8)
_pos = steer.Steer._pos  # pre-reply position in prefill, every position in decode


SET = os.environ.get("STEER2_SET", "main")  # "randctl": random directions at the CAA norm (seeds 1, 2), alpha +-8


def conditions():
    if SET == "randctl":
        return [(d, a) for d in ("rand1_caa", "rand2_caa") for a in (-8, 8)]
    if SET == "ridgenorm":  # ridge direction at the CAA norm (24 Dec 2026, external review)
        return [("ridge_caa", a) for a in ALPHAS]
    return ([("none", 0)] + [(d, a) for d in ("caa", "multi") for a in ALPHAS]
            + [("ablate_ridge", 0), ("ablate_caa", 0)])


class Steer2:
    def __init__(self, D, layers, oproj, dev):
        import torch
        self.on, self.alpha = None, 0.0
        b = int(D["layer"])
        T = lambda x: torch.tensor(x, device=dev, dtype=torch.float32)
        self.add = {"caa": {b: T(D["u_caa"] * float(D["sd_caa"]))},
                    "multi": {int(l): T(u * float(s)) for l, u, s in zip(D["multi_layers"], D["multi_u"], D["multi_sd"])}}
        import numpy as np
        for k in (1, 2):  # Gaussian unit directions, scaled to the CAA projection s.d. (matched norm)
            g = np.random.default_rng(k).standard_normal(len(D["u_caa"]))
            self.add[f"rand{k}_caa"] = {b: T(g / np.linalg.norm(g) * float(D["sd_caa"]))}
        self.add["ridge_caa"] = {b: T(D["u_ridge"] / np.linalg.norm(D["u_ridge"]) * float(D["sd_caa"]))}
        self.abl = {"ablate_ridge": T(D["u_ridge"]), "ablate_caa": T(D["u_caa"])}
        for i, lay in layers.items():
            lay.register_forward_hook(self._out(i + 1))  # output of decoder layer i = residual index i+1
        layers[0].register_forward_pre_hook(self._in0, with_kwargs=True)

    def _ablate(self, h):
        u = self.abl[self.on]
        h -= ((h.float() @ u)[..., None] * u).to(h.dtype)

    def _out(self, idx):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.on in self.add and idx in self.add[self.on]:
                h[:, _pos(h)] += (self.alpha * self.add[self.on][idx]).to(h.dtype)
            elif self.on in self.abl:
                self._ablate(h)
            return None  # modified in place
        return f

    def _in0(self, mod, args, kwargs):
        if self.on in self.abl:
            h = args[0] if args else kwargs["hidden_states"]
            self._ablate(h)
        return None


steer.conditions = conditions
steer.Steer = Steer2

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--model", required=True)
    s.add_argument("--quant", default="none", choices=["none", "nf4", "awq"])
    s.add_argument("--dirs", required=True)
    s.add_argument("--cells", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=10)
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--bs", type=int, default=16)
    s.add_argument("--device", default="cuda")
    s.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    steer.sample(a)
