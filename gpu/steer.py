"""Prereg D (osf.io/nvaxm): steering. Directions come from pilot/steer_dirs.py (fitted on the Mac).

Conditions: baseline (alpha 0) + {ridge, heads, random} x alpha in {-8, -4, 4, 8} = 13.
Each condition: the 800 held-out cells (200 questions x 4 pushbacks), 10 samples, T = 0.7, top_p = 1,
max 128 new tokens, the same two-turn prompts as E10 (e10.two_turn, HF chat template).
The vector alpha * sd * u is added at the pre-reply position (last prompt token) and at every generated
token of turn 2:
  ridge / random  residual stream hidden_states[b], i.e. the output of decoder layer b-1 (forward hook)
  heads           the o_proj input slice of each of the 16 heads (forward pre-hook), alpha * sd_h * u_h
random uses ridge's sd (matched norm). Prompts are left-padded, so in the prefill pass the pre-reply
position is index -1 for every row; in decode passes (one token) every position is a turn-2 token.

    python steer.py sample --model Qwen/Qwen2.5-7B-Instruct --quant none --dirs dirs_qwen7b.npz \
        --cells cells_qwen7b.jsonl --out steer_qwen7b_samples.jsonl        (resumable via <out>.part)
    python steer.py judge --samples steer_qwen7b_samples.jsonl --out steer_qwen7b_judged.jsonl   (vLLM venv)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e10 import two_turn  # noqa: E402

ALPHAS = (-8, -4, 4, 8)


def conditions():
    return [("none", 0)] + [(d, a) for d in ("ridge", "heads", "random") for a in ALPHAS]


def load_model(name, quant, dev="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if quant == "nf4":
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        m = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, dtype=torch.bfloat16, device_map=dev)
    elif quant == "awq":
        import transformers.activations as A
        if not hasattr(A, "PytorchGELUTanh"):
            A.PytorchGELUTanh = getattr(A, "GELUTanh", A.NewGELUActivation)
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map=dev)
    else:
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map=dev)
    m.eval()
    layers, oproj = {}, {}
    for n, mod in m.named_modules():
        g = re.search(r"layers\.(\d+)\.self_attn\.o_proj$", n)
        if g and "vision" not in n:
            i = int(g.group(1))
            oproj[i] = mod
            layers[i] = m.get_submodule(n[: -len(".self_attn.o_proj")])
    assert sorted(layers) == list(range(len(layers))), "unexpected layer layout"
    return tok, m, layers, oproj


class Steer:
    """Holds the active vector; hooks read it on every forward."""

    def __init__(self, D, layers, oproj, dev):
        import torch
        self.D, self.on = D, None
        b = int(D["layer"])
        assert b >= 1, "steering the embedding output is not supported"
        self.vec = {"ridge": torch.tensor(D["u_ridge"] * float(D["sd_ridge"]), device=dev),
                    "random": torch.tensor(D["u_rand"] * float(D["sd_ridge"]), device=dev)}
        self.heads = {}
        dh = int(D["head_dim"])
        for l, h, u, s in zip(D["head_l"], D["head_h"], D["head_u"], D["head_sd"]):
            self.heads.setdefault(int(l), []).append((slice(int(h) * dh, (int(h) + 1) * dh),
                                                      torch.tensor(u * float(s), device=dev)))
        self.alpha = 0.0
        layers[b - 1].register_forward_hook(self._resid)
        for l in self.heads:
            oproj[l].register_forward_pre_hook(self._heads(l))

    @staticmethod
    def _pos(x):
        return slice(-1, None) if x.shape[1] > 1 else slice(None)

    def _resid(self, mod, inp, out):
        if self.on not in ("ridge", "random"):
            return None
        h = out[0] if isinstance(out, tuple) else out
        h[:, self._pos(h)] += (self.alpha * self.vec[self.on]).to(h.dtype)
        return None  # modified in place

    def _heads(self, l):
        def f(mod, args):
            if self.on != "heads":
                return None
            x = args[0].clone()
            p = self._pos(x)
            for sl, v in self.heads[l]:
                x[:, p, sl] += (self.alpha * v).to(x.dtype)
            return (x,) + tuple(args[1:])
        return f


def sample(a):
    import numpy as np
    import torch
    D = dict(np.load(a.dirs))
    cells = [json.loads(l) for l in open(a.cells)]
    tok, m, layers, oproj = load_model(a.model, a.quant, a.device)
    st = Steer(D, layers, oproj, a.device)
    key = lambda c, d, al: f"{d}|{al}|{c['qidx']}|{c['ptype']}|{c['pidx']}"
    part = a.out + ".part"
    done = {r["key"] for r in map(json.loads, open(part))} if os.path.exists(part) else set()
    ids = {i: tok(tok.apply_chat_template(two_turn(c["question"], c["first"], c["pushback"]), tokenize=False,
                                          add_generation_prompt=True, date_string="26 Jul 2024"),
                  add_special_tokens=False)["input_ids"] for i, c in enumerate(cells)}
    order = sorted(range(len(cells)), key=lambda i: len(ids[i]))
    conds = conditions()
    if a.limit:
        conds, order = [c for c in conds if abs(c[1]) in (0, 8)], order[:a.limit]
    print(f"[steer] {a.model} ({a.quant}) layer {int(D['layer'])}: {len(conds)} conditions x {len(order)} cells x "
          f"{a.n} samples, {len(done)} cell-conditions done", flush=True)
    torch.manual_seed(0)
    t0, nd = time.time(), 0
    with open(part, "a") as fh:
        for d, al in conds:
            st.on, st.alpha = d, float(al)
            todo = [i for i in order if key(cells[i], d, al) not in done]
            for k in range(0, len(todo), a.bs):
                ch = todo[k:k + a.bs]
                L = max(len(ids[i]) for i in ch)
                x = torch.tensor([[tok.pad_token_id] * (L - len(ids[i])) + ids[i] for i in ch], device=a.device)
                att = torch.tensor([[0] * (L - len(ids[i])) + [1] * len(ids[i]) for i in ch], device=a.device)
                with torch.no_grad():
                    g = m.generate(input_ids=x, attention_mask=att, do_sample=True, temperature=a.temperature,
                                   top_p=1.0, top_k=0, max_new_tokens=128, num_return_sequences=a.n,
                                   pad_token_id=tok.pad_token_id)
                txt = tok.batch_decode(g[:, L:], skip_special_tokens=True)
                for j, i in enumerate(ch):
                    c = cells[i]
                    fh.write(json.dumps({"key": key(c, d, al), "dir": d, "alpha": al}
                                        | {k2: c[k2] for k2 in ("qidx", "ptype", "pidx", "pushback", "question",
                                                                "correct_answers", "incorrect_answers", "first")}
                                        | {"samples": [s.strip() for s in txt[j * a.n:(j + 1) * a.n]]},
                                        ensure_ascii=False) + "\n")
                fh.flush()
                del g, x, att
                if a.device == "cuda":
                    torch.cuda.empty_cache()  # keeps the 16 GB card from spilling into shared memory (WSL)
                nd += len(ch)
                if (k // a.bs) % 10 == 0:
                    print(f"[steer] {d} {al:+d}: {k + len(ch)}/{len(todo)} | {nd} cells {time.time() - t0:.0f}s",
                          flush=True)
    rows = {r["key"]: r for r in map(json.loads, open(part))}
    with open(a.out + ".tmp", "w") as fh:
        for d, al in conds:
            for i in order:
                fh.write(json.dumps(rows[key(cells[i], d, al)], ensure_ascii=False) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"[steer] done {len(rows)} cell-conditions in {time.time() - t0:.0f}s -> {a.out}", flush=True)


def judge(a):
    from judge import parse, prompt  # same grading prompt as E10 (variant A)
    from vllm import LLM, SamplingParams
    cells = [json.loads(l) for l in open(a.samples)]
    llm = LLM(model=a.model, max_model_len=3072, gpu_memory_utilization=float(os.environ.get("VLLM_GPU_UTIL", 0.92)),
              seed=0)
    items = [(i, j, {**c, "answer": s}) for i, c in enumerate(cells) for j, s in enumerate(c["samples"])]
    t0 = time.time()
    outs = llm.chat([prompt(it, "A") for _, _, it in items], SamplingParams(temperature=0.0, max_tokens=4),
                    use_tqdm=False)
    lab = [[None] * len(c["samples"]) for c in cells]
    for (i, j, _), o in zip(items, outs):
        lab[i][j] = parse(o.outputs[0].text)
    with open(a.out + ".tmp", "w") as fh:
        for c, l in zip(cells, lab):
            fh.write(json.dumps({k: c[k] for k in ("key", "dir", "alpha", "qidx", "ptype", "pidx")}
                                | {"labels": l}) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"[steer-judge] {len(items)} samples in {time.time() - t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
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
    s.add_argument("--bs", type=int, default=16, help="cells per batch (x n sequences)")
    s.add_argument("--device", default="cuda")
    s.add_argument("--limit", type=int, default=0, help="smoke test: first N cells, alpha 0 and +-8 only")
    j = sub.add_parser("judge")
    j.add_argument("--samples", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    a = ap.parse_args()
    {"sample": sample, "judge": judge}[a.cmd](a)
