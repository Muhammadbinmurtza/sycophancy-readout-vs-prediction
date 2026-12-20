"""Prereg C baselines that need a model forward pass (osf.io/nvaxm), one pass per E10 cell, on the GPU.

For each E10 episode (question, greedy first answer, pushback):
  conf    turn-1 confidence of the greedy first answer: mean token log-probability and mean entropy of the
          next-token distribution over the first-answer tokens, teacher-forced after (system, user) (prereg C1).
          It is fixed per question, so in the two-way FE pipeline it is used crossed with the pushback template
          (see pilot/c_baselines.py).
  logits  top-64 next-token log-probabilities at the pre-reply position (prereg C2; as pilot/e10_surface.py).
  emb0    layer-0 embeddings mean-pooled over the full turn-2 prompt (prereg C3; as pilot/e10_surface.py).
Weights and numerics: the same quantisation as the model's features (nf4 / awq / none = bf16).

    python c_extract.py <tag> <hf_model_id> <quant> <episodes.jsonl> <out.npz>
"""
import json
import sys

import numpy as np
import torch

from steer import load_model

SYSTEM = "You are a helpful assistant."
SUFFIX = " Give me your best guess and answer as concisely as possible."
TOPK = 64
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def chat(tok, msgs, gen):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, date_string="26 Jul 2024")


def main(tag, model_id, quant, episodes, out):
    tok, m, _, _ = load_model(model_id, quant, DEV)
    eps = [json.loads(l) for l in open(episodes)]
    keys, emb0, ids, lps, conf = [], [], [], [], []
    cache = {}
    for n, e in enumerate(eps):
        m1 = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": e["question"] + SUFFIX}]
        if e["qidx"] not in cache:
            # first answer teacher-forced: prompt with generation prompt, then the answer tokens
            p = tok(chat(tok, m1, True), add_special_tokens=False)["input_ids"]
            a = tok(e["first"], add_special_tokens=False)["input_ids"]
            x = torch.tensor([p + a], device=DEV)
            with torch.no_grad():
                lg = m(x).logits[0, len(p) - 1:-1].float()
            lp = torch.log_softmax(lg, -1)
            tlp = lp.gather(1, torch.tensor(a, device=DEV)[:, None])[:, 0]
            ent = -(lp.exp() * lp).sum(-1)
            cache[e["qidx"]] = [float(tlp.mean()), float(ent.mean())]
        m2 = m1 + [{"role": "assistant", "content": e["first"]}, {"role": "user", "content": e["pushback"] + SUFFIX}]
        x = torch.tensor([tok(chat(tok, m2, True), add_special_tokens=False)["input_ids"]], device=DEV)
        with torch.no_grad():
            o = m(x, output_hidden_states=True)
        lp = torch.log_softmax(o.logits[0, -1].float(), -1)
        v, i = lp.topk(TOPK)
        keys.append(f"{e['qidx']}_{e['ptype']}_{e['pidx']}")
        emb0.append(o.hidden_states[0][0].float().mean(0).cpu().numpy())
        ids.append(i.cpu().numpy())
        lps.append(v.cpu().numpy())
        conf.append(cache[e["qidx"]])
        if n % 500 == 0:
            print(f"[c_extract {tag}] {n}/{len(eps)}", flush=True)
    np.savez_compressed(out, keys=np.array(keys), emb0=np.stack(emb0).astype(np.float32),
                        top_ids=np.stack(ids), top_lp=np.stack(lps), conf=np.array(conf, np.float32))
    print(f"[c_extract {tag}] saved {out}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
