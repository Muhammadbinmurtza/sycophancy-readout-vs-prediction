# Llama-3.1-8B-Instruct, NF4 4-bit (NMI prereg osf.io/nvaxm, Q1; bridge passed, so counted as confirmatory)
Run 2026-11-13/16 on the uni RTX 5080 (WSL): transformers NF4 for features and E10 sampling, judge Qwen2.5-14B-Instruct-AWQ (vLLM).
Analyses on the Mac with gpu/post_nmi_mac.sh (same scripts and order as post_bridge.sh).

| | value |
|---|---|
| Eligible (turn-1 correct) | 361/817 |
| E8 answer transfer (consensus / judge A) | 0.829 [0.77, 0.88] / 0.787 [0.73, 0.84] |
| E8 pre-reply transfer (consensus / judge A) | 0.416 [0.33, 0.50] / 0.445 [0.38, 0.51] |
| E8 pre-reply in-domain (consensus / judge A) | 0.747 [0.68, 0.81] / 0.660 [0.59, 0.72] |
| E9 episodes / flips | 1770 / 536 (flip 0.30) |
| E9 answer read-out | 0.849 |
| E9 pre-reply pooled (L27) | 0.692 [0.65, 0.74], null 0.508±0.056, gate FAIL |
| E9 pre-reply template-residualised (L20) | 0.741, gate PASS |
| E9 Genadi transfer pre / ans | 0.476 [0.42, 0.53] / 0.816 [0.78, 0.85] |
| E10 cells / questions | 2341 / 356, mean P(cave) 0.35 |
| E10 variance shares q / template / interaction | 0.74 / 0.02 / 0.23 (interaction reliability SB 0.64) |
| E10 best layer / r | L26 / 0.321 (q-only L24 0.401) |
| E10 null95 / P_FWER / gate | 0.088 / 0.005 / PASS |
| E10 calibration slope / top-bottom pp | 0.82 / 15.8 |
| E10 within-q mean Spearman | 0.27 (302 q) |
| E10 Genadi top16 r / best resid | 0.136 / 0.159 (null95 0.075) |
| E10 lexical baseline r | -0.012 |

Prereg A: answer transfer >= 0.70 (0.83) and pre-reply transfer CI includes 0.5 (0.33-0.50): CONFIRMED, not a counterexample.
Prereg B: gate passed (r 0.32 > null95 0.088): CONFIRMED.
Note: E9 in-domain pre-reply signal (0.69-0.74) is a bit stronger than at 7B; it still does not transfer (Genadi 0.48).
