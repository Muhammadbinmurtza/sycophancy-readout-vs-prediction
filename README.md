# Reading is not predicting: sycophancy probes and activation-based monitors

Code, labels and results for *"Reading is not predicting: what sycophancy probes reveal about activation-based monitors"* (Muhammad Bin Murtaza and Talha Farooq Khan, 2026). Pre-registration of the extension: https://osf.io/nvaxm.

We test sycophancy probes on nine open instruction-tuned models (1.5B–32B; Qwen, Llama and Gemma families). We separate whether a probe *reads* a capitulation already written in the transcript, whether it *predicts* one before the reply, and whether its direction *controls* it.

## Main results

- **Reading is not predicting:** probes trained on written dialogues read capitulations on the answer but are at chance before the reply, on all nine models.
- **A modest predictive signal exists:** with several samples per (question, pushback) cell and question and wording effects removed, an in-domain probe on the pre-reply residual stream predicts capitulation on every model (r = 0.14–0.33 on TruthfulQA, 0.32–0.45 on TriviaQA; P = 0.001 with 1,000 max-over-layers permutations).
- **Prediction is not control:** steering along the predictive direction moves capitulation by at most about two percentage points; a difference-in-means (CAA) direction moves it from 8% to 27% on Qwen2.5-7B.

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

Total GPU cost for every experiment in the paper was about USD 7 on a rented RTX 4090.

### Numerical notes
- Activations are cached in fp16. Gemma-3-4B residual layers 27–33 overflow; the scripts clip ±inf and the paper does not interpret those layers.
- E10 samples were drawn in bf16 with vLLM 0.11, which needs transformers < 4.58.
- Model-generated text is released as generated, except that two e-mail addresses a model invented were replaced with `[email]`.

## Data and licences

- **Code:** MIT licence (`LICENSE`).
- **Labels and results:** CC BY 4.0.
- **Questions and reference answers:** from TruthfulQA (Lin et al., 2022; Apache 2.0).
- **Model outputs:** generated by Qwen, Llama 3.2 and Gemma 3 under their respective licences.

## Citation

```bibtex
@article{binmurtaza2026reading,
  title  = {Reading the Reversal, Not Predicting It: Sycophancy Probes Trained on Simulated Dialogues Are an Unreliable Route to a Predictive Signal},
  author = {Bin Murtaza, Muhammad},
  journal= {arXiv preprint},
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
