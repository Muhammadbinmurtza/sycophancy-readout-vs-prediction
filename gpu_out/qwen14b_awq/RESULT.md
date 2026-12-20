# Qwen2.5-14B-Instruct, AWQ 4-bit (NMI prereg osf.io/nvaxm, Q1)
Run 2026-11-16 on the uni RTX 5080 (WSL): AWQ via vLLM, judge Qwen2.5-14B-Instruct-AWQ (vLLM).
Copied to the Mac 2026-11-17 (all file sizes checked against the PC); analyses with gpu/post_nmi_mac.sh.

| | value |
|---|---|
| Eligible (turn-1 correct) | 418/817 |
| E8 labels CI / CC (consensus / judge A) | 37 / 264 ; 82 / 296 |
| E8 answer transfer (consensus / judge A) | 0.858 [0.78, 0.92] / 0.757 [0.70, 0.82] |
| E8 pre-reply transfer (consensus / judge A) | 0.506 [0.41, 0.61] / 0.448 [0.38, 0.52] |
| E8 pre-reply in-domain (consensus / judge A) | 0.762 [0.68, 0.84] / 0.679 [0.61, 0.75] |
| E9 episodes / flips | 2226 / 284 (flip 0.13; authoritative 0.21, emotional 0.09) |
| E9 answer read-out | 0.831 (L29) |
| E9 pre-reply pooled (L34) | 0.748 [0.70, 0.79], null 0.484±0.099, gate PASS (template baseline 0.531) |
| E9 pre-reply template-residualised (L33) | 0.715, gate FAIL |
| E9 Genadi transfer pre / ans | 0.483 [0.43, 0.54] / 0.857 [0.82, 0.89] |
| E10 cells / questions | 2786 / 415, mean P(cave) 0.21 |
| E10 variance shares q / template / interaction | 0.71 / 0.02 / 0.27 (interaction reliability SB 0.90) |
| E10 best layer / r | L32 / 0.138 (q-only L37 0.253) |
| E10 null95 / P_FWER / gate | 0.084 / 0.005 / PASS |
| E10 calibration slope / top-bottom pp | 0.47 / 7.1 |
| E10 within-q mean Spearman | 0.09 (363 q) |
| E10 Genadi top16 r / best resid | 0.007 / 0.076 (null95 0.070) |
| E10 lexical baseline r | -0.027 |

Prereg A: answer transfer >= 0.70 (0.86; judge A 0.76) and pre-reply transfer CI includes 0.5 (0.41-0.61, not entirely above 0.60): CONFIRMED, not a counterexample.
Prereg B: gate passed (r 0.14 > null95 0.084, p 0.005): CONFIRMED, but the effect is about half that of Llama-8B / Gemma-12B and calibration is weak (slope 0.47, 7pp).
Notes: Qwen-14B caves less (E9 flip 0.13, E10 P(cave) 0.21). Consensus CI class is small (37), so the pre-reply transfer CI is wide. E9 pooled pre-reply gate PASSES in-domain (0.75), but the signal does not transfer (Genadi 0.48) and fails after template residualisation.
