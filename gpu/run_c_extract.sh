#!/usr/bin/env bash
# Uni RTX 5080 (WSL): prereg C forward-pass baselines (gpu/c_extract.py) for all 8 models, after the Llama steering.
# Same weights as each model's features, except Qwen2.5-7B (bf16 does not fit 16 GB): its AWQ checkpoint (bridge passed),
# and the 3-4B models (fp32 features) in bf16. Resumable per model.
#   setsid nohup bash run_c_extract.sh > ~/runs/cbase.out 2>&1 < /dev/null &
cd "$(dirname "$0")"
export HF_HUB_ENABLE_HF_TRANSFER=0
O=~/runs/cbase; mkdir -p $O
while [ ! -s ~/runs/steer/llama8b_nf4/steer_llama8b_nf4_judged.jsonl ] && pgrep -f run_steer_llama.sh >/dev/null; do sleep 60; done
run() { # tag model quant episodes
  [ -s $O/c_$1.npz ] && return
  echo "[cbase] $1 start $(date +%T)"
  ~/venv-awq/bin/python c_extract.py $1 $2 $3 $4 $O/c_$1.npz 2>&1 | grep --line-buffered -E "^\[c_extract|Traceback|Error"
}
run llama8b_nf4 meta-llama/Llama-3.1-8B-Instruct nf4 ~/runs/llama8b_nf4/e9out/llama8b_nf4/e9_llama8b_nf4/episodes.jsonl
run gemma12b_nf4 google/gemma-3-12b-it nf4 ~/runs/gemma12b_nf4/e9out/gemma12b_nf4/e9_gemma12b_nf4/episodes.jsonl
run qwen14b_awq Qwen/Qwen2.5-14B-Instruct-AWQ awq ~/runs/qwen14b_awq/e9out/qwen14b_awq/e9_qwen14b_awq/episodes.jsonl
run qwen7b Qwen/Qwen2.5-7B-Instruct-AWQ awq $O/qwen7b/episodes.jsonl
run qwen3_4b Qwen/Qwen3-4B-Instruct-2507 none $O/qwen3_4b/episodes.jsonl
run llama3b meta-llama/Llama-3.2-3B-Instruct none $O/llama3b/episodes.jsonl
run gemma4b google/gemma-3-4b-it none $O/gemma4b/episodes.jsonl
run qwen1.5b Qwen/Qwen2.5-1.5B-Instruct none $O/qwen1.5b/episodes.jsonl
echo "[cbase] ALL DONE $(date +%T)"; touch $O/ALL_DONE
