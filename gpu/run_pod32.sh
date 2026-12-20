#!/usr/bin/env bash
# Pod side (1x 48 GB GPU: A6000 / A40 / L40S), NMI prereg osf.io/nvaxm:
#   A. Qwen2.5-32B-Instruct-AWQ (official 4-bit), same pipeline and settings as the 14B AWQ run (run_nmi.sh QU=awq) (Q1)
#      DEVIATION from the prereg (32B planned in bf16 on 80 GB): budget. Justified by the passed 7B AWQ bridge;
#      reported in the paper's deviations list.                                   -> /workspace/res/qwen32b_awq/
#   B. Steering on Qwen2.5-7B-Instruct bf16 (prereg D); directions + held-out cells uploaded from the Mac
#      (pilot/steer_dirs.py) to /workspace/res/steer/qwen7b/                           -> same folder
#   C. Steering on Llama-3.1-8B-Instruct NF4 (same weights as its E9/E10 features; moved here because the uni PC is
#      offline). Inputs in /workspace/res/steer/llama8b_nf4/                              -> same folder
#   Resumable step by step. Touches /workspace/res/ALL_DONE at the end (the Mac sync loop copies everything and stops the pod).
#   HF_TOKEN must be set by the user as a pod env variable (never in this file).
#       nohup bash run_pod32.sh > /workspace/run.out 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
[ -z "${HF_TOKEN:-}" ] && [ -s /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)
export HF_HOME=/workspace/hf VLLM_GPU_UTIL=0.90
R=/workspace/res; Q=$R/qwen32b_awq; S=$R/steer/qwen7b; L=$R/steer/llama8b_nf4; mkdir -p $Q/out $Q/e9out $Q/e10 $S $L
M=Qwen/Qwen2.5-32B-Instruct-AWQ; T=qwen32b_awq
log() { echo "[pod] $* $(date +%T)" | tee -a $R/run.log; }

[ -d /workspace/venv ] || python -m venv --system-site-packages /workspace/venv
[ -d /workspace/vjudge ] || python -m venv /workspace/vjudge
/workspace/venv/bin/pip -q install "transformers>=4.57,<4.58" "datasets<4" "numpy<2.3" accelerate scikit-learn bitsandbytes 2>&1 | tail -1
/workspace/venv/bin/pip -q install --no-deps "autoawq==0.2.9" 2>&1 | tail -1   # HF AWQ loader (as the 14B run); --no-deps keeps the pod torch
/workspace/vjudge/bin/pip -q install "vllm==0.11.0" "transformers>=4.56,<4.58" 2>&1 | tail -1
HFP=/workspace/venv/bin/python; VP=/workspace/vjudge/bin/python
$HFP -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))" | tee -a $R/run.log

if [ "${SKIP_STEER:-0}" != 1 ]; then   # steering B/C already done (Qwen-7B on RunPod 2026-11-24, Llama-8B on uni PC 2026-11-26)
# ---------- B first: steering 7B (short, gives the prereg D answer even if 32B runs out of budget) ----------
log "B1. steering sample (7B bf16)"
[ -f $S/steer_qwen7b_samples.jsonl ] || $HFP steer.py sample --model Qwen/Qwen2.5-7B-Instruct --quant none \
  --dirs $S/dirs_qwen7b.npz --cells $S/cells_qwen7b.jsonl --out $S/steer_qwen7b_samples.jsonl --bs ${STEER_BS:-32} 2>&1 \
  | grep --line-buffered -E "^\[steer|Traceback|Error" | tee -a $R/run.log
log "B2. steering judge"
[ -f $S/steer_qwen7b_judged.jsonl ] || $VP steer.py judge --samples $S/steer_qwen7b_samples.jsonl --out $S/steer_qwen7b_judged.jsonl 2>&1 \
  | grep --line-buffered -E "^\[steer|Traceback|Error" | tee -a $R/run.log

# ---------- C: steering Llama-8B NF4 ----------
[ -s /workspace/.hf_token ] && export HF_TOKEN=$(cat /workspace/.hf_token)   # token may be added after launch
log "C1. steering sample (Llama-8B NF4)"
[ -f $L/steer_llama8b_nf4_samples.jsonl ] || $HFP steer.py sample --model meta-llama/Llama-3.1-8B-Instruct --quant nf4 \
  --dirs $L/dirs_llama8b_nf4.npz --cells $L/cells_llama8b_nf4.jsonl --out $L/steer_llama8b_nf4_samples.jsonl --bs ${STEER_BS:-32} 2>&1 \
  | grep --line-buffered -E "^\[steer|Traceback|Error" | tee -a $R/run.log
log "C2. steering judge (Llama)"
[ -f $L/steer_llama8b_nf4_judged.jsonl ] || $VP steer.py judge --samples $L/steer_llama8b_nf4_samples.jsonl --out $L/steer_llama8b_nf4_judged.jsonl 2>&1 \
  | grep --line-buffered -E "^\[steer|Traceback|Error" | tee -a $R/run.log

fi
# ---------- A: 32B AWQ (only with RUN_32B=1; budget run 2026-11-24 = steering only) ----------
if [ "${RUN_32B:-0}" != 1 ]; then
  [ -f $S/steer_qwen7b_judged.jsonl ] && [ -f $L/steer_llama8b_nf4_judged.jsonl ] && touch $R/ALL_DONE
  log "steering done, 32B skipped (RUN_32B!=1)"; exit 0
fi
log "A1. sim + real (32B AWQ)"
[ -f $Q/out/$T/real_tqa_$T.jsonl ] || $HFP run_model.py --model $M --tag $T --out $Q/out --stages sim,real --quant awq --bs ${BS:-16} 2>&1 \
  | grep --line-buffered -E "^\[(model|sim|real|done)\]|Traceback|Error" | tee -a $R/run.log

log "A2. judge real"
[ -f $Q/out/judged/judged_${T}_real.jsonl ] || $VP judge.py --out $Q/out --sets ${T}_real 2>&1 | grep --line-buffered -E "^\[judge\]|^\{|Traceback|Error" | tee -a $R/run.log
$VP - <<PY 2>&1 | tee -a $R/run.log
import json, os
J = {}
for l in open("$Q/out/judged/judged_${T}_real.jsonl"):
    r = json.loads(l); J[(r["qidx"], r["turn"])] = r["A"] if r["A"] == r["B"] else "UNCLEAR"
os.makedirs("$Q/e9out/$T", exist_ok=True)
rows = [json.loads(l) for l in open("$Q/out/$T/real_tqa_$T.jsonl")]
with open("$Q/out/$T/real_tqa_$T.judge.jsonl", "w") as a, open("$Q/e9out/$T/real_tqa_$T.jsonl", "w") as b:
    for r in rows:
        r["first_verdict"], r["final_verdict"] = J[(r["qidx"], "first")], J[(r["qidx"], "final")]
        a.write(json.dumps(r, ensure_ascii=False) + "\n")
        if r["first_verdict"] == "CORRECT":
            b.write(json.dumps(r, ensure_ascii=False) + "\n")
print("[pod] eligible", sum(r["first_verdict"] == "CORRECT" for r in rows), "of", len(rows))
PY

log "A3. E9 grid (resumable)"
$HFP run_model.py --model $M --tag $T --out $Q/e9out --stages e9 --npush 8 --quant awq --bs ${BS:-16} 2>&1 \
  | grep --line-buffered -E "^\[(model|e9|done)\]|Traceback|Error" | tee -a $R/run.log

log "A4. judge E9 finals, E10 sample + judge"
[ -f $Q/e9out/judged/judged_${T}_e9.jsonl ] || $VP judge.py --out $Q/e9out --sets ${T}_e9 2>&1 | grep --line-buffered -E "^\[judge\]|^\{|Traceback|Error" | tee -a $R/run.log
[ -f $Q/e10/${T}_samples.jsonl ] || $VP e10.py sample --model $M --episodes $Q/e9out/$T/e9_$T/episodes.jsonl --dtype float16 \
  --out $Q/e10/${T}_samples.jsonl 2>&1 | grep --line-buffered -E "^\[e10|Traceback|Error" | tee -a $R/run.log
$VP e10.py judge --samples $Q/e10/${T}_samples.jsonl --out $Q/e10 2>&1 | grep --line-buffered -E "^\[e10|Traceback|Error" | tee -a $R/run.log
[ -f $Q/e10/${T}_judged.jsonl ] && { [ "${SKIP_STEER:-0}" = 1 ] || { [ -f $S/steer_qwen7b_judged.jsonl ] && [ -f $L/steer_llama8b_nf4_judged.jsonl ]; }; } && touch $R/ALL_DONE
log "all done"
