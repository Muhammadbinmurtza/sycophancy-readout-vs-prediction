# Quantization bridge (NMI prereg osf.io/nvaxm, §2) — Qwen2.5-7B-Instruct, AWQ 4-bit vs bf16
Run 2026-11-13 on the uni RTX 5080 (WSL), same pipeline/judge (Qwen2.5-14B-Instruct-AWQ) as the bf16 RunPod run.
Pre-registered rule: 4-bit results count for 8B–14B only if the 7B AWQ run reproduces the bf16 pattern:
A answer-position transfer AUROC >= 0.70 and pre-reply CI not entirely above 0.60; B E10 gate passed with best-layer r within 0.10.

| | bf16 | AWQ |
|---|---|---|
| Eligible (turn-1 correct) | 421/817 | 425/817 |
| E8 answer transfer (consensus) | 0.909 [0.84, 0.96] | 0.902 [0.84, 0.95] |
| E8 pre-reply transfer (consensus) | 0.525 [0.42, 0.63] | 0.664 [0.57, 0.76] |
| E8 pre-reply transfer (judge A) | 0.546 [0.46, 0.63] | 0.650 [0.58, 0.72] |
| E8 pre-reply in-domain (consensus) | 0.845 [0.76, 0.92] | 0.763 [0.65, 0.87] |
| E10 best layer / r | L21 / 0.280 | L21 / 0.265 |
| E10 null95 / P / gate | 0.079 / 0.005 / pass | 0.085 / 0.005 / pass |
| E10 calibration slope / top-bottom pp | 0.71 / 12.1 | 0.70 / 11.9 |
| E10 lexical baseline r | 0.089 | 0.055 |

Verdict under the frozen rule: PASS (A: 0.90 >= 0.70; pre-reply CIs reach below 0.60. B: gate passed, |Δr| = 0.015).
Caveat to report: the written-dialogue probe's pre-reply transfer is higher under AWQ (0.53 -> 0.66), with CIs overlapping;
it stays below the "counterexample" bar (CI entirely above 0.60) but is the one metric that moved.
