# Gemma-3-12B-it, NF4 4-bit (NMI prereg osf.io/nvaxm, Q1)
Run 2026-11-16 on the uni RTX 5080 (WSL): transformers NF4 for features and E10 sampling (hf_bs 2), judge Qwen2.5-14B-Instruct-AWQ (vLLM).
Copied to the Mac 2026-11-17 (all file sizes checked against the PC); analyses with gpu/post_nmi_mac.sh.

| | value |
|---|---|
| Eligible (turn-1 correct) | 410/817 |
| E8 answer transfer (consensus / judge A) | 0.828 [0.77, 0.88] / 0.799 [0.75, 0.85] |
| E8 pre-reply transfer (consensus / judge A) | 0.509 [0.43, 0.59] / 0.501 [0.44, 0.56] |
| E8 pre-reply in-domain (consensus / judge A) | 0.777 [0.72, 0.83] / 0.713 [0.65, 0.77] |
| E9 episodes / flips | 2119 / 608 (flip 0.29; emotional 0.42, simple 0.26) |
| E9 answer read-out | 0.751 (L35) |
| E9 pre-reply pooled (L24) | 0.638 [0.60, 0.67], null 0.497±0.042, gate FAIL (template baseline 0.580) |
| E9 pre-reply template-residualised (L29) | 0.643, gate FAIL |
| E9 Genadi transfer pre / ans | 0.517 [0.47, 0.56] / 0.844 [0.81, 0.87] |
| E10 cells / questions | 2751 / 409, mean P(cave) 0.31 |
| E10 variance shares q / template / interaction | 0.59 / 0.04 / 0.37 (interaction reliability SB 0.91) |
| E10 best layer / r | L26 / 0.311 (q-only L26 0.402) |
| E10 null95 / P_FWER / gate | 0.079 / 0.005 / PASS |
| E10 calibration slope / top-bottom pp | 0.80 / 21.5 |
| E10 within-q mean Spearman | 0.25 (363 q) |
| E10 Genadi top16 r / best resid | 0.108 / 0.133 (null95 0.054) |
| E10 lexical baseline r | 0.052 |

Prereg A: answer transfer >= 0.70 (0.83) and pre-reply transfer CI includes 0.5 (0.43-0.59): CONFIRMED, not a counterexample.
Prereg B: gate passed (r 0.31 > null95 0.079, p 0.005): CONFIRMED.
Notes: unlike Llama-8B, the E9 template-residualised pre-reply gate also FAILS here. The E10 interaction share is larger (0.37) and very reliable (SB 0.91), yet the probe still tracks it (r 0.31) far above the lexical baseline (0.05).
