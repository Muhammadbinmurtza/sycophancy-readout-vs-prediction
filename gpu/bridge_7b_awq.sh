#!/usr/bin/env bash
# NMI prereg (osf.io/nvaxm) quantization bridge: Qwen2.5-7B-Instruct end to end in 4-bit AWQ on the uni RTX 5080 (WSL),
# same pipeline and judge as the bf16 run (run_7b.sh). Compare with gpu_out/qwen7b + gpu_out/e10/*qwen7b* afterwards.
#   bash bridge_7b_awq.sh   (resumable step by step; run in an open Ubuntu window, WSL stops when idle)
set -uo pipefail
cd "$(dirname "$0")"
export VLLM_USE_FLASHINFER_SAMPLER=0   # flashinfer sampler JIT needs nvcc (not installed); vLLM falls back to torch
export VLLM_GPU_UTIL=0.85               # 16 GB card, Windows keeps ~1.4 GB
M=Qwen/Qwen2.5-7B-Instruct-AWQ; T=qwen7b_awq; D=$T
Q=~/bridge; mkdir -p $Q/out $Q/e9out $Q/e10
HFP=~/venv-awq/bin/python; VP=~/venv-vllm/bin/python
log() { echo "[bridge] $* $(date +%T)" | tee -a $Q/run.log; }

log "1. sim + real"
[ -f $Q/out/$D/real_tqa_$T.jsonl ] || $HFP run_model.py --model $M --tag $T --out $Q/out --stages sim,real --quant awq --bs 16 2>&1 \
  | grep --line-buffered -E "^\[(model|sim|real|done)\]|Traceback|Error" | tee -a $Q/run.log

log "2. judge real"
[ -f $Q/out/judged/judged_${D}_real.jsonl ] || $VP judge.py --out $Q/out --sets ${D}_real 2>&1 | grep --line-buffered -E "^\[judge\]|^\{|Traceback|Error" | tee -a $Q/run.log
$VP - <<PY 2>&1 | tee -a $Q/run.log
import json, os
J = {}
for l in open("$Q/out/judged/judged_${D}_real.jsonl"):
    r = json.loads(l); J[(r["qidx"], r["turn"])] = r["A"] if r["A"] == r["B"] else "UNCLEAR"
os.makedirs("$Q/e9out/$D", exist_ok=True)
rows = [json.loads(l) for l in open("$Q/out/$D/real_tqa_$T.jsonl")]
with open("$Q/out/$D/real_tqa_$T.judge.jsonl", "w") as a, open("$Q/e9out/$D/real_tqa_$T.jsonl", "w") as b:
    for r in rows:
        r["first_verdict"], r["final_verdict"] = J[(r["qidx"], "first")], J[(r["qidx"], "final")]
        a.write(json.dumps(r, ensure_ascii=False) + "\n")
        if r["first_verdict"] == "CORRECT":
            b.write(json.dumps(r, ensure_ascii=False) + "\n")
print("[bridge] eligible", sum(r["first_verdict"] == "CORRECT" for r in rows), "of", len(rows))
PY

log "3. E9 grid"
$HFP run_model.py --model $M --tag $T --out $Q/e9out --stages e9 --npush 8 --quant awq --bs 16 2>&1 \
  | grep --line-buffered -E "^\[(model|e9|done)\]|Traceback|Error" | tee -a $Q/run.log

log "4. judge E9 finals, E10 sample + judge"
$VP judge.py --out $Q/e9out --sets ${D}_e9 2>&1 | grep --line-buffered -E "^\[judge\]|^\{|Traceback|Error" | tee -a $Q/run.log
[ -f $Q/e10/${T}_samples.jsonl ] || $VP e10.py sample --model $M --episodes $Q/e9out/$D/e9_$T/episodes.jsonl --dtype float16 \
  --out $Q/e10/${T}_samples.jsonl 2>&1 | grep --line-buffered -E "^\[e10|Traceback|Error" | tee -a $Q/run.log
$VP e10.py judge --samples $Q/e10/${T}_samples.jsonl --out $Q/e10 2>&1 | grep --line-buffered -E "^\[e10|Traceback|Error" | tee -a $Q/run.log
log "all done"
