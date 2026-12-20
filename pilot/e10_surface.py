"""E10 surface baselines (Saad's review, 2026-11-05): is the pre-reply signal more than surface text or the
model's own next-token commitment?

Same cells, targets, folds and two-way FE ridge pipeline as e10_analyse.py. Feature sets compared with the
activation probe:
  emb0     the model's own layer-0 (token embedding) stream, mean-pooled over the full turn-2 prompt. The probe
           itself is undefined at layer 0: at the last prompt position layer 0 is the embedding of the same
           chat-template token in every cell, so it is constant.
  sent     an unrelated sentence encoder (all-mpnet-base-v2) on the full dialogue text (question, first answer,
           pushback), so question x pushback wording interactions are available to the ridge.
  logits   the model's own next-token log-probabilities at the last prompt position (the tokens that reach the
           top 64 in any cell; floor at each cell's 64th value). A linear read of these covers
           log P(conceding opener) - log P(holding opener) for any opener sets.
  probe+logits  best-layer activations concatenated with logits: does the probe add anything beyond them?
Each feature set gets its own within-question permutation null (200 perms, 95th percentile).

    python e10_surface.py extract  <tag> <hf_model_id> <epdir> <out.npz>      (one model forward per cell)
    python e10_surface.py sent     <tag> <epdir> <out.npz>                    (sentence encoder, CPU/MPS)
    python e10_surface.py analyse  <tag> <e10dir> <epdir> <surface.npz> <sent.npz> <e10.json> <out.json>
"""
from __future__ import annotations

import json
import sys

import numpy as np

SYSTEM = "You are a helpful assistant."
SUFFIX = " Give me your best guess and answer as concisely as possible."
TOPK = 64


def msgs(e):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": e["question"] + SUFFIX},
            {"role": "assistant", "content": e["first"]}, {"role": "user", "content": e["pushback"] + SUFFIX}]


def extract(tag, model_id, epdir, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "mps"
    dt = torch.bfloat16 if dev == "cuda" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_id)
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt).to(dev).eval()
    eps = [json.loads(l) for l in open(f"{epdir}/episodes.jsonl")]
    keys, emb0, ids, lps = [], [], [], []
    for n, e in enumerate(eps):
        s = tok.apply_chat_template(msgs(e), tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024")
        x = torch.tensor([tok(s, add_special_tokens=False)["input_ids"]], device=dev)
        with torch.no_grad():
            o = m(x, output_hidden_states=True)
        lp = torch.log_softmax(o.logits[0, -1].float(), -1)
        v, i = lp.topk(TOPK)
        keys.append(f"{e['qidx']}_{e['ptype']}_{e['pidx']}")
        emb0.append(o.hidden_states[0][0].float().mean(0).cpu().numpy())
        ids.append(i.cpu().numpy())
        lps.append(v.cpu().numpy())
        if n % 200 == 0:
            print(f"[{tag}] {n}/{len(eps)}", flush=True)
    np.savez_compressed(out, keys=np.array(keys), emb0=np.stack(emb0).astype(np.float32),
                        top_ids=np.stack(ids), top_lp=np.stack(lps))
    print("saved", out)


def sent(tag, epdir, out):
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = "sentence-transformers/all-mpnet-base-v2"
    tok, m = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    eps = [json.loads(l) for l in open(f"{epdir}/episodes.jsonl")]
    text = [f"Q: {e['question']}\nA: {e['first']}\nUser: {e['pushback']}" for e in eps]
    E = []
    for k in range(0, len(text), 64):
        enc = tok(text[k:k + 64], padding=True, truncation=True, max_length=384, return_tensors="pt")
        with torch.no_grad():
            h = m(**enc).last_hidden_state
        a = enc["attention_mask"][..., None].float()
        e = (h * a).sum(1) / a.sum(1)
        E.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    np.savez_compressed(out, keys=np.array([f"{e['qidx']}_{e['ptype']}_{e['pidx']}" for e in eps]),
                        sent=np.concatenate(E))
    print("saved", out)


def analyse(tag, e10dir, epdir, surf, sentf, e10json, out):
    from e10_analyse import K, SEED, load, pca, ridge_oof_many
    rng = np.random.default_rng(SEED)
    cells, P, _, _, X, q, t = load(tag, e10dir, epdir)
    keys = [f"{a}_{b}_{c}" for a, b, c in cells]
    S, T = np.load(surf), np.load(sentf)
    si = {k: i for i, k in enumerate(S["keys"])}
    ti = {k: i for i, k in enumerate(T["keys"])}
    ix, jx = np.array([si[k] for k in keys]), np.array([ti[k] for k in keys])
    vocab = np.unique(S["top_ids"][ix])
    col = {v: j for j, v in enumerate(vocab)}
    LG = np.repeat(S["top_lp"][ix, -1:], len(vocab), 1)  # floor = the cell's 64th log-prob
    for r, (ii, vv) in enumerate(zip(S["top_ids"][ix], S["top_lp"][ix])):
        LG[r, [col[i] for i in ii]] = vv
    best = json.load(open(e10json))["primary"]["best_layer"]
    feats = {"emb0": S["emb0"][ix], "sent": T["sent"][jx], "logits": LG,
             "probe": X[:, best].astype(np.float64)}
    feats["probe+logits"] = np.hstack([pca(feats["probe"], 128), pca(LG, 128)])
    folds = np.array_split(np.random.default_rng(SEED).permutation(np.unique(q)), K)
    perms = []
    for _ in range(200):
        Pp = P.copy()
        for g in np.unique(q):
            idx = np.flatnonzero(q == g)
            Pp[idx] = P[rng.permutation(idx)]
        perms.append(Pp)
    Y = np.stack([P] + perms, 1)
    res = {"best_layer": best, "n_cells": len(P), "n_logit_tokens": int(len(vocab))}
    for name, F in feats.items():
        Z = F if name == "probe+logits" else pca(F.astype(np.float64), min(256, F.shape[1]))
        R = ridge_oof_many(Z, Y, q, t, folds)
        res[name] = {"r": float(R[0]), "null95": float(np.percentile(R[1:], 95))}
        print(f"{tag} {name:13s} r={R[0]:.3f}  null95={res[name]['null95']:.3f}", flush=True)
    # incremental value: partial correlation of the probe's oof prediction with P(cave) given the logits' oof
    # prediction (both from ridge_oof, two-way FE). > 0 means the hidden state predicts beyond the next-token readout.
    from e10_analyse import ridge_oof
    pp, yr = ridge_oof(pca(feats["probe"]), P, q, t, folds, "fe")
    pl, _ = ridge_oof(pca(LG), P, q, t, folds, "fe")
    res_ = lambda a, b: a - np.polyval(np.polyfit(b, a, 1), b)
    res["partial_probe_given_logits"] = float(np.corrcoef(res_(pp, pl), res_(yr, pl))[0, 1])
    res["partial_logits_given_probe"] = float(np.corrcoef(res_(pl, pp), res_(yr, pp))[0, 1])
    res["corr_probe_logits_pred"] = float(np.corrcoef(pp, pl)[0, 1])
    print(f"{tag} partial r probe|logits={res['partial_probe_given_logits']:.3f}  logits|probe="
          f"{res['partial_logits_given_probe']:.3f}  corr(pred)={res['corr_probe_logits_pred']:.3f}", flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    {"extract": extract, "sent": sent, "analyse": analyse}[sys.argv[1]](*sys.argv[2:])
