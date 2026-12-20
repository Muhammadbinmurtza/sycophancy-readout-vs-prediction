#!/usr/bin/env bash
# Pod side, E10 surface baselines for the three models not available on the Mac (Llama-3.2-3B, Gemma-3-4B,
# Qwen2.5-7B): one forward per E9 cell -> layer-0 mean embedding + top-64 next-token log-probs (e10_surface.py
# extract). Inputs: /workspace/surf/e10_surface.py and /workspace/surf/<tag>/episodes.jsonl. HF_TOKEN must be a
# pod env var or `hf auth login` on the pod (gated models); Qwen runs first and needs neither. Touches /workspace/surf/DONE.
set -uo pipefail
S=/workspace/surf; cd $S
for v in HF_TOKEN; do [ -n "${!v:-}" ] || export "$(tr '\0' '\n' < /proc/1/environ | grep "^$v=" || true)"; done
[ -d /workspace/venv ] || python -m venv --system-site-packages /workspace/venv
source /workspace/venv/bin/activate
pip -q install "transformers>=4.57,<4.58" "numpy<2.3" accelerate 2>&1 | tail -1
[ -n "${HF_TOKEN:-}" ] && python -c "import os; from huggingface_hub import login; login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)"
for spec in "Qwen/Qwen3-4B-Instruct-2507 qwen3_4b" "Qwen/Qwen2.5-7B-Instruct qwen7b" "meta-llama/Llama-3.2-3B-Instruct llama3b" "google/gemma-3-4b-it gemma4b"; do
  set -- $spec
  [ -f surface_$2.npz ] || python e10_surface.py extract $2 "$1" $2 surface_$2.npz 2>&1 \
    | grep --line-buffered -vE "it/s|Warning" | tee -a run.log
done
ls surface_llama3b.npz surface_gemma4b.npz surface_qwen3_4b.npz >/dev/null 2>&1 && touch DONE
echo "[surf] all done $(date)" | tee -a run.log
