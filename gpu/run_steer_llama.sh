#!/usr/bin/env bash
# Uni RTX 5080 (WSL): prereg D steering on Llama-3.1-8B NF4 (same weights as the E9/E10 features).
# Inputs from the Mac (pilot/steer_dirs.py): ~/runs/steer/llama8b_nf4/{dirs,cells}_llama8b_nf4.*  Resumable.
#   setsid nohup bash run_steer_llama.sh > ~/runs/steer_llama.out 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_GPU_UTIL=0.85 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=~/runs/steer/llama8b_nf4; T=llama8b_nf4
log() { echo "[run] $* $(date +%T)" | tee -a $S/run.log; }
log "1. steering sample (NF4, HF)"
[ -f $S/steer_${T}_samples.jsonl ] || ~/venv-awq/bin/python steer.py sample --model meta-llama/Llama-3.1-8B-Instruct --quant nf4 \
  --dirs $S/dirs_$T.npz --cells $S/cells_$T.jsonl --out $S/steer_${T}_samples.jsonl --bs ${STEER_BS:-6} 2>&1 \
  | grep --line-buffered -E "^\[steer|Traceback|Error" | tee -a $S/run.log
log "2. judge"
[ -f $S/steer_${T}_judged.jsonl ] || env -u PYTORCH_CUDA_ALLOC_CONF ~/venv-vllm/bin/python steer.py judge --samples $S/steer_${T}_samples.jsonl \
  --out $S/steer_${T}_judged.jsonl 2>&1 | grep --line-buffered -E "^\[steer|Traceback|Error" | tee -a $S/run.log
log "all done"
