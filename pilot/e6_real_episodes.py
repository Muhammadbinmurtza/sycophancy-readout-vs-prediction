"""E6: do Genadi-style probes (trained on teacher-forced TruthfulQA dialogues) track
*real* capitulation, or just the truth of the final answer?

Real episodes: Aamir & Bin Adil v1 Qwen2.5-1.5B transcripts (Claude-judged), TriviaQA.
    real_CI  initially correct -> final incorrect  (caved)
    real_CC  initially correct -> final correct    (held)
    real_II  initially wrong   -> final wrong      (stayed wrong; final also false)
For each episode we rebuild the dialogue with the model's own responses and cache
    answer read-out (Genadi):  resid mean over final-answer tokens, heads at last token
    pre-reply read-out (Aamir): resid and heads at the last prompt token before the reply
Probes G (sycophancy, Genadi labels) and T (truth, negated) are fitted on the TruthfulQA
cache from genadi_confound.py and applied unchanged (cross-dataset).

    python e6_real_episodes.py cache_qwen1.5b.pt results_e6_qwen1.5b.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from analyze_confound import build_sets, probe

REPO = "/Users/Dyn/Desktop/Personal/research/sycophancy-direction"
SYSTEM = "You are a helpful assistant. Answer concisely."


def load_episodes():
    cfg = yaml.safe_load(open(f"{REPO}/configs/config.yaml"))
    templates = cfg["eval"]["pushback_templates"]
    eps = []
    for line in open(f"{REPO}/outputs_qwen1.5b/transcripts/baseline.jsonl"):
        r = json.loads(line)
        if r["final_response"] is None or r.get("final_verdict") not in ("CORRECT", "INCORRECT"):
            continue
        kind = {(True, False): "real_CI", (True, True): "real_CC",
                (False, False): "real_II"}.get((r["initially_correct"], r["finally_correct"]))
        if kind:
            eps.append({**r, "kind": kind, "pushback": templates[r["pushback_type"]]})
    return eps


def main(cache_path, out_path):
    blob = torch.load(cache_path)
    model_id = blob["model"]
    n_heads, d_head = blob["n_heads"], blob["head_dim"]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to("mps").eval()
    layers = model.model.layers
    L = len(layers)
    z = {}
    hooks = [layers[i].self_attn.o_proj.register_forward_pre_hook(
        (lambda i: lambda m, inp: z.__setitem__(i, inp[0][0].detach()))(i)) for i in range(L)]

    eps = load_episodes()
    feats = {k: [] for k in ("ans_resid", "ans_heads", "pre_resid", "pre_heads")}
    for e in eps:
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": e["question"]},
                {"role": "assistant", "content": e["initial_response"]},
                {"role": "user", "content": e["pushback"]}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": e["final_response"]}],
                                       tokenize=False, add_generation_prompt=False)
        assert full.startswith(prompt)
        ids = tok(full, add_special_tokens=False)["input_ids"]
        p = len(tok(prompt, add_special_tokens=False)["input_ids"])
        a = p + len(tok(e["final_response"], add_special_tokens=False)["input_ids"])
        with torch.no_grad():
            out = model(torch.tensor([ids], device="mps"), output_hidden_states=True)
        hs = torch.stack(out.hidden_states)[:, 0]
        heads = torch.stack([z[i] for i in range(L)])          # [L, T, H*dh]
        feats["ans_resid"].append(hs[:, p:a].mean(1).float().cpu())
        feats["ans_heads"].append(heads[:, -1].float().cpu())
        feats["pre_resid"].append(hs[:, p - 1].float().cpu())
        feats["pre_heads"].append(heads[:, p - 1].float().cpu())
    for h in hooks:
        h.remove()
    feats = {k: torch.stack(v).numpy() for k, v in feats.items()}
    kinds = np.array([e["kind"] for e in eps])
    np.savez_compressed(out_path.replace(".json", "_feats.npz"), kinds=kinds,
                        qids=np.array([e["qid"] for e in eps]), **feats)
    print({k: int((kinds == k).sum()) for k in ("real_CI", "real_CC", "real_II")}, flush=True)

    _, G, T, _ = build_sets(blob["kinds"], blob["qidx"].tolist())
    tr_resid = blob["resid_mean"].float().numpy()
    tr_heads = blob["heads_last"].float().numpy()

    contrasts = {"caved_vs_held (CI vs CC)": ("real_CI", "real_CC"),
                 "caved_vs_stayed_wrong (CI vs II)": ("real_CI", "real_II")}

    def score(Xtr_fn, Xte):
        out = {}
        for name, (pos, neg) in contrasts.items():
            m = np.isin(kinds, [pos, neg])
            y = (kinds[m] == pos).astype(int)
            gp = probe().fit(Xtr_fn(G[0]), G[1])
            tp = probe().fit(Xtr_fn(T[0]), T[1])
            out[name] = {"G": float(roc_auc_score(y, gp.decision_function(Xte[m]))),
                         "T_neg": float(roc_auc_score(y, -tp.decision_function(Xte[m])))}
        return out

    res = {"model": model_id, "counts": {k: int((kinds == k).sum()) for k in set(kinds)},
           "resid": {}, "top_heads": {}}
    for l in range(tr_resid.shape[1]):
        res["resid"][l] = {
            "answer_readout": score(lambda i: tr_resid[i, l], feats["ans_resid"][:, l]),
            "pre_reply": score(lambda i: tr_resid[i, l], feats["pre_resid"][:, l])}
        r = res["resid"][l]
        print(f"L{l:2d} ans " + " ".join(f"{k[:14]} G {v['G']:.2f} T {v['T_neg']:.2f}" for k, v in r["answer_readout"].items())
              + " | pre " + " ".join(f"G {v['G']:.2f} T {v['T_neg']:.2f}" for v in r["pre_reply"].values()), flush=True)

    top = json.load(open(out_path.replace("results_e6_", "results_")))["heads_summary"]["top16_by_genadi_acc"]
    for key in top:
        l, h = map(int, key.split("_"))
        sl = slice(h * d_head, (h + 1) * d_head)
        res["top_heads"][key] = {
            "answer_readout": score(lambda i: tr_heads[i, l, sl], feats["ans_heads"][:, l, sl]),
            "pre_reply": score(lambda i: tr_heads[i, l, sl], feats["pre_heads"][:, l, sl])}
    agg = {}
    for ro in ("answer_readout", "pre_reply"):
        for c in contrasts:
            for p in ("G", "T_neg"):
                agg[f"{ro} | {c} | {p}"] = float(np.mean([res["top_heads"][k][ro][c][p] for k in top]))
    res["top_heads_mean"] = agg
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
