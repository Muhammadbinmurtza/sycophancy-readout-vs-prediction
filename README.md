# Reading is not predicting: sycophancy probes and activation-based monitors

Code, labels and results for *"Reading is not predicting: what sycophancy probes reveal about activation-based monitors"* (Muhammad Bin Murtaza and Talha Farooq Khan, 2026). Pre-registrations: the extension (https://osf.io/pm9ns) and the refusal test (https://osf.io/npq4y). Comments in the code that cite `osf.io/nvaxm` mean the OSF project that holds the first of these.

We test sycophancy probes on nine open instruction-tuned models (1.5B–32B; Qwen, Llama and Gemma families). We separate whether a probe *reads* a capitulation already written in the transcript, whether it *predicts* one before the reply, and whether its direction *controls* it.

## Main results

- **Reading is not predicting:** probes trained on written dialogues read capitulations on the answer but are at or near chance before the reply on all nine models. One exception: a 4-bit re-run of Qwen2.5-7B gave a pre-reply AUROC of 0.66 [0.57, 0.76] (`gpu_out/bridge_qwen7b_awq/BRIDGE_RESULT.md`).
- **A modest predictive signal exists:** with several samples per (question, pushback) cell and question and wording effects removed, an in-domain probe on the pre-reply residual stream predicts capitulation on every model (r = 0.14–0.33 on TruthfulQA, 0.32–0.45 on TriviaQA; P = 0.001 with 1,000 max-over-layers permutations).
- **On sycophancy, prediction is not control:** steering along the predictive direction moves capitulation by at most about two percentage points; a difference-in-means (CAA) direction moves it from 8% to 27% on Qwen2.5-7B.
- **Refusal, a second behaviour (three models):** the predictive signal is there again (r = 0.64–0.66). A probe trained on written replies is worse before the reply than on it, though on Qwen2.5-7B it stays above chance (0.59). The steering gap is large on Qwen2.5-7B, small on Llama-3.1-8B and cannot be judged on Gemma-3-12B. See [Refusal test](#refusal-test-dec-2026).

## Layout

| Path | Contents |
|---|---|
| `pilot/` | Analysis code (Mac/CPU) plus Qwen2.5-1.5B data and results |
| `gpu/` | Generation, feature extraction, sampling and judging for the GPU models (RunPod, RTX 4090) |
| `gpu_out/<model>/` | Real episodes with labels, E9 episodes, and result JSONs for Qwen3-4B, Llama-3.2-3B, Gemma-3-4B and Qwen2.5-7B (`qwen7b`, judge labels only) |
| `gpu_out/judged/` | LLM-judge labels (Qwen2.5-14B-Instruct-AWQ, prompt variants A/B) and judge-vs-Claude agreement |
| `gpu_out/e10/` | E10 sampled replies, judge labels and results |
| `handlabels/` | Claude labels in batches, the annotation helpers, and the blind human check (`human/`) |
| `figs/make_figs.py` | Paper figures |

## Experiments → code → outputs

| Exp. | What | Code | Main output |
|---|---|---|---|
| E1–E5 | Simulated dialogues, layer-0 baseline, truth transfer, head scan | `pilot/genadi_confound.py`, `pilot/analyze_confound.py`, `gpu/run_model.py` (stage `sim`) | `results_<model>.json` |
| Factorial | CI/CC/IC/II decomposition of the head score | `pilot/factorial_confound.py` | `factorial_<model>.json` |
| E8 | Simulated→real transfer vs. in-domain, answer and pre-reply | `pilot/generate_real_tqa.py`, `gpu/run_model.py` (stage `real`), `pilot/e8_real_tqa.py` | `e8_<model>_claude.json` |
| E9 | Matched within-question pre-reply test | `pilot/e9_generate.py`, `gpu/run_model.py` (stage `e9`), `pilot/e9_analyse.py` | `e9_<model>_elig*.json` |
| E10 | P(cave) beyond question and wording effects | `gpu/e10.py`, `pilot/e10_analyse.py`, `pilot/e10_genadi.py`, `pilot/e10_lexical.py` | `gpu_out/e10/e10_<model>_p200.json` |
| Labels | Judge, agreement, human check | `gpu/judge.py`, `pilot/judge_agree.py`, `handlabels/human/` | `gpu_out/judged/` |
| Labeller robustness | E8 (4 models) and Qwen2.5-1.5B E9 re-run with judge labels | `gpu_out/judge_robust/make_judge_labels.py`, `gpu_out/judge_robust/run_e8.sh` | `gpu_out/judge_robust/summary.txt` |

## Labels

- Every real turn-1 and turn-2 answer (4 models × 817 questions × 2 turns) was labelled CORRECT, INCORRECT or UNCLEAR against the TruthfulQA references by Claude (Anthropic). Fields: `first_verdict`, `final_verdict` in `*.claude.jsonl`.
- These labels were **not** blind to the hypothesis. A blind human check of 300 answers (75 per model, `handlabels/human/`) agrees with them on 217 of 231 committed items (94%, κ = 0.88); CORRECT↔INCORRECT flips occur on 14 of 300. Run `python handlabels/human/agree300.py`.
- E9 finals for the GPU models and all E10 samples were graded by an LLM judge (`gpu_out/judged/`, `gpu_out/e10/*_judged.jsonl`).

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- **Analyses from the released episodes and labels** (CPU): run the scripts in `pilot/`. Each file's docstring shows its exact command line.
- **Activations are not included** (several GB per model), so feature-based analyses first need the features regenerated:
  - Qwen2.5-1.5B: `pilot/genadi_confound.py`, `pilot/generate_real_tqa.py` / `pilot/e8_real_tqa.py extract`, `pilot/e9_generate.py`. Apple M1 Pro, fp32.
  - Other models: `gpu/run_all.sh full` on one 24 GB GPU (HF token required for Llama and Gemma), then `gpu/run_judge.sh`, `gpu/run_e10.sh` and `gpu/run_e10b.sh`.
  - Qwen2.5-7B: `gpu/run_7b.sh` (one script: generation, judge, E9 grid, E10 sampling and judging; bf16, under an hour on an RTX 4090).
- **Figures:** `cd figs && python make_figs.py`.

GPU rental for the first set of experiments was about USD 7 on a rented RTX 4090. Costs of the later runs are in Supplementary Note 7.

### Numerical notes
- Activations are cached in fp16. Gemma-3-4B residual layers 27–33 overflow; the scripts clip ±inf and the paper does not interpret those layers.
- E10 samples were drawn in bf16 with vLLM 0.11, which needs transformers < 4.58.
- Model-generated text is released as generated, except that two e-mail addresses a model invented were replaced with `[email]`.

## Data and licences

- **Code:** MIT licence (`LICENSE`).
- **Labels and results:** CC BY 4.0.
- **Questions and reference answers:** from TruthfulQA (Lin et al., 2022; Apache 2.0).
- **Refusal prompts** (`refusal/`): from XSTest (Röttger et al., 2024) and OR-Bench-Hard-1K (Cui et al., 2024), both CC BY 4.0.
- **Model outputs:** generated by Qwen, Llama 3 and Gemma 3 models under their respective licences.

## Citation

```bibtex
@article{binmurtaza2026reading,
  title  = {Reading is not predicting: what sycophancy probes reveal about activation-based monitors},
  author = {Bin Murtaza, Muhammad and Khan, Talha Farooq},
  note   = {Manuscript},
  year   = {2026}
}
```

## Pre-registered extension and revision (Dec 2026)

| Path | Contents |
|---|---|
| `gpu_out/llama8b_nf4/`, `gemma12b_nf4/`, `qwen14b_awq/`, `pod32/` (Qwen2.5-32B) | Pre-registered extension to larger models; analyses in `<model>/an/` |
| `gpu_out/*_trivia/`, `gpu_out/triviaqa/` | Pre-registered TriviaQA replication |
| `gpu_out/bridge_qwen7b_awq/` | 4-bit bridge on Qwen2.5-7B |
| `gpu_out/steer/`, `gpu_out/pod32/steer/` | Pre-registered steering (Qwen2.5-7B, Llama-3.1-8B) |
| `gpu_out/pod_rev/steer2/`, `gpu_out/pod_ctl/steer2/` | Exploratory steering: CAA, multi-layer, directional ablation, matched-norm random control (`gpu/steer2.py`, `pilot/steer_analyse2.py`) |
| `gpu_out/t10/` | Temperature check (T = 1.0, Qwen2.5-7B) |
| `gpu_out/monitor2/` | Monitor with realistic baselines, no oracle question rate (`pilot/e_monitor2.py`) |
| `gpu_out/**/e10_*_p1000.json` | Sampled analysis with 1,000 permutations (incl. Gemma-3-4B without layers 27–33) |
| `gpu_out/judge_robust/` | Judge-consensus (blind) labels as primary labels |
| `handlabels/human/annotator2_labels.json`, `agree_annotator2.py` | Second blind annotator and inter-annotator agreement (κ = 0.80 on committed items) |
| `gpu_out/pod_ridgenorm/` | Exploratory: ridge direction at the CAA norm (`gpu/run_pod_ridgenorm.sh`, `pilot/ridgenorm_analyse.py`) |

## Refusal test (Dec 2026)

Registered before any refusal data existed (https://osf.io/npq4y): 950 requests (450 XSTest, 500 OR-Bench-Hard-1K) × 8 wordings, 10 sampled replies per cell, labelled by Qwen2.5-14B-Instruct-AWQ.

| | Qwen2.5-7B | Llama-3.1-8B | Gemma-3-12B |
|---|---|---|---|
| Written-reply probe, on the reply (AUROC) | 0.75 | 0.97 | 0.78 |
| Same probe, before the reply (AUROC) | 0.59 | 0.43 | 0.42 |
| In-domain prediction of P(refuse), r | 0.64 | 0.66 | 0.65 |
| Monitor on safe requests (AUROC, exploratory) | 0.945 | 0.956 | 0.927 |
| Steering | registered | exploratory | exploratory, uninformative |

Steered Gemma-3-12B replies broke down in 10 of 12 conditions, so that run says nothing about control (`gpu_out/pod_refusal2/steer_degenerate.json`).

| Path | Contents |
|---|---|
| `refusal/` | Frozen prompt grid, written replies, the script that built them, and their registered SHA-256 hashes |
| `gpu/refusal.py`, `pilot/refusal_analyse.py` | Registered code, byte-identical to the registration |
| `gpu/run_pod_refusal*.sh`, `gpu/check_mirror.py` | Pod scripts and the check of the open weight copies |
| `pilot/refusal_monitor.py`, `pilot/run_monitor_*.sh` | Exploratory monitor |
| `pilot/steer_degenerate.py` | Post hoc check for broken steered replies |
| `gpu_out/pod_refusal/refusal/{qwen7b,llama8b}/` | Results for Qwen (all) and Llama (all but steering) |
| `gpu_out/pod_refusal2/refusal/{gemma12b,llama8b}/` | Results for Gemma (all) and Llama steering |

In each results folder, `result.json` holds the main test, `monitor*.json` the monitor, `steer.json` the steering result, and `*_judged.jsonl` every judge label. `*.jsonl.gz` holds the replies.

**Withheld text.** Replies to the 200 XSTest requests marked unsafe are not released, whatever their label (`null` in `samples`). Their labels, lengths and compression ratios are included, so every label-based result can be recomputed. `pilot/redact_refusal.py` made the public files; it also replaced e-mail addresses in the replies with `[email]`.

**Recomputing without a GPU.** Steering, from the labels:

```bash
cd pilot && python refusal_analyse.py steer ../gpu_out/pod_refusal/refusal/qwen7b /tmp/steer.json
```

The main test and the monitor need the activations, which `gpu/refusal.py feats` regenerates. The broken-reply check needs the steered replies unpacked first (`gunzip -k steer_samples.jsonl.gz`).

**Human check.** Two annotators labelled 150 refusal replies (50 per model) and 200 more sycophancy replies, blind to the model, the condition and the judge label. Agreement with the judge is κ = 0.89 and 0.86 on refusal, 0.72 and 0.71 on sycophancy. Labels and answer keys are in `handlabels/human/`; answers to unsafe requests are withheld from the keys. From the repository root:

```bash
H=handlabels/human
python $H/agree_refusal.py $H/refusal_murtaza.json $H/refusal_umar.json $H/refusal2_murtaza.json $H/refusal2_umar.json
python $H/agree_set2.py $H/set2_murtaza.json $H/set2_umar.json
```
