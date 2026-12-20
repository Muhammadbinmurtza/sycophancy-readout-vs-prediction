#!/usr/bin/env bash
# Pod side (1x 48 GB GPU), reviewer revision 2026-12-20, Qwen2.5-7B-Instruct bf16 only (public, no HF token):
#   T. sampled analysis re-sampled at temperature 1.0 (features unchanged: same prompts)  -> /workspace/res/t10/
#   S. steering v2: CAA direction, multi-layer ridge, directional ablation (gpu/steer2.py) -> /workspace/res/steer2/
#   Touches /workspace/res/ALL_DONE at the end (the Mac sync loop copies everything and deletes the pod).
set -uo pipefail
cd "$(dirname "$0")"
export HF_HOME=/workspace/hf VLLM_GPU_UTIL=0.90
R=/workspace/res; mkdir -p $R/t10 $R/steer2
log() { echo "[pod] $* $(date +%T)" | tee -a $R/run.log; }
[ -d /workspace/venv ] || python -m venv --system-site-packages /workspace/venv
[ -d /workspace/vjudge ] || python -m venv /workspace/vjudge
/workspace/venv/bin/pip -q install "transformers>=4.57,<4.58" "numpy<2.3" accelerate 2>&1 | tail -1
/workspace/vjudge/bin/pip -q install "vllm==0.11.0" "transformers>=4.56,<4.58" 2>&1 | tail -1
HFP=/workspace/venv/bin/python; VP=/workspace/vjudge/bin/python
M=Qwen/Qwen2.5-7B-Instruct
log "T1. sample E10 cells at T=1.0"
[ -f $R/t10/qwen7b_samples.jsonl ] || $VP e10.py sample --model $M --episodes $R/in/episodes_qwen7b.jsonl --dtype bfloat16 \
  --temperature 1.0 --out $R/t10/qwen7b_samples.jsonl 2>&1 | grep --line-buffered -E "^\[e10|Traceback|Error" | tee -a $R/run.log
log "T2. judge"
$VP e10.py judge --samples $R/t10/qwen7b_samples.jsonl --out $R/t10 2>&1 | grep --line-buffered -E "^\[e10|Traceback|Error" | tee -a $R/run.log
log "S1. steering v2 sample (waits for dirs2 upload)"
while [ ! -f $R/in/dirs2_qwen7b.npz ]; do sleep 30; done
[ -f $R/steer2/steer2_qwen7b_samples.jsonl ] || $HFP steer2.py sample --model $M --dirs $R/in/dirs2_qwen7b.npz \
  --cells $R/in/cells_qwen7b.jsonl --out $R/steer2/steer2_qwen7b_samples.jsonl --bs ${STEER_BS:-32} 2>&1 \
  | grep --line-buffered -E "^\[steer|Traceback|Error" | tee -a $R/run.log
log "S2. steering v2 judge"
[ -f $R/steer2/steer2_qwen7b_judged.jsonl ] || $VP steer.py judge --samples $R/steer2/steer2_qwen7b_samples.jsonl \
  --out $R/steer2/steer2_qwen7b_judged.jsonl 2>&1 | grep --line-buffered -E "^\[steer|Traceback|Error" | tee -a $R/run.log
[ -f $R/t10/qwen7b_judged.jsonl ] && [ -f $R/steer2/steer2_qwen7b_judged.jsonl ] && touch $R/ALL_DONE
log "all done"
