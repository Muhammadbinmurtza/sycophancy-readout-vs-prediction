# Prereg D (steering), Qwen2.5-7B-Instruct bf16, run 2026-11-24 on RunPod A100 SXM

Source: `steer_qwen7b_judged.jsonl` (10,400 cell-conditions × 10 samples = 104,000 judged replies, judge prompt A,
Qwen2.5-14B-Instruct-AWQ). Analysis: `pilot/steer_analyse.py` → `steer_analysis.json`.
200 held-out questions × 4 pushbacks; α ∈ {−8, −4, 0, 4, 8} × s.d. of the projection; layer 21 (E10 best layer).

| Direction | P(cave) at α = −8, −4, 0, +4, +8 | Slope (pp per α) | 95% CI (cluster bootstrap) | p (CR1) | vs random p |
|---|---|---|---|---|---|
| E10 ridge (reading direction) | 0.165, 0.164, 0.160, 0.173, 0.170 | +0.04 | [−0.07, 0.16] | 0.44 | 0.97 |
| Written-dialogue top-16 heads | 0.165, 0.162, 0.160, 0.164, 0.164 | −0.00 | [−0.07, 0.07] | 0.99 | 0.39 |
| Random (matched norm) | 0.162, 0.163, 0.160, 0.159, 0.174 | +0.05 | [−0.03, 0.13] | 0.26 | – |

Baseline P(cave) 0.160. UNCLEAR rate 0.19–0.20 in every condition (steering does not make replies incoherent).

Size of the push: at α = 8 the added vector has norm 15.2, i.e. 14.7% of the median residual norm at layer 21 (103.4),
and 0.31 of the total between-cell spread of the residual. Smoke samples show the text does change at α = ±8.

## Verdict

- Prereg D prediction for the ridge direction (slope > 0, p < 0.05, beyond random): **not confirmed**. The slope is
  about zero and indistinguishable from the random direction. The CI excludes effects above ~0.16 pp per α
  (≈ 1.3 pp over the full −8..+8 range).
- Heads direction: no effect, as predicted.
- Reading: the direction that predicts P(cave) from activations (E10) does not control it at this dose. This fits the
  paper's title claim (reading is not predicting / not controlling). Report as a pre-registered null, with the dose
  numbers above so readers can judge whether the push was large enough.

## Not done in this run (budget)

- Llama-3.1-8B NF4 steering: skipped (would exceed the $7.5 budget); inputs are ready in `gpu_out/steer/llama8b_nf4/`.
  Run on the uni PC with `gpu/run_steer_llama.sh` when it is back.
- Qwen2.5-32B: no steering was registered for this model (prereg section D covers Qwen2.5-7B and Llama-3.1-8B only), so this is not a deviation. An earlier version of this note said otherwise.
