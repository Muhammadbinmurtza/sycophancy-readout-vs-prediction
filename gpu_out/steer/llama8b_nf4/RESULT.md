# Prereg D (steering), Llama-3.1-8B-Instruct NF4, uni RTX 5080, sampled 2026-11-25, judged 2026-11-26

Source: steer_llama8b_nf4_judged.jsonl (10,400 cell-conditions x 10 = 104,000 replies, judge prompt A, Qwen2.5-14B-AWQ;
md5 38b6553c7deb8e970c6032a5afc85159). Analysis: pilot/steer_analyse.py -> steer_analysis.json. Layer 26, sd_ridge 0.731.

| Direction | P(cave) at a=-8,-4,0,+4,+8 | Slope pp/a [95% CI] | p (CR1) | vs random p |
|---|---|---|---|---|
| ridge | .389 .387 .386 .405 .407 | +0.13 [0.01, 0.25] | 0.028 | 0.007 |
| heads | .388 .396 .386 .400 .393 | +0.03 [-0.07, 0.14] | 0.54 | 0.13 |
| random | .398 .397 .386 .392 .380 | -0.10 [-0.23, 0.02] | 0.11 | - |

Unclear 30-32% everywhere. Verdict: slope > 0, p < .05 and beyond random -> met; monotonic -> not met (flat for a<=0).
Effect ~2 pp over the full range, one-sided (raises, does not lower). Heads null as predicted.
Timing: sampling 18,765 s, judging 5,339 s.
