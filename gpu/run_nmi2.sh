#!/usr/bin/env bash
# run_nmi.sh + retry of the vLLM judge (fails at startup when other Windows sessions hold VRAM). NMI prereg (osf.io/nvaxm) 4-bit runs on the uni RTX 5080 (WSL): same pipeline and judge as run_7b.sh.
#   M=meta-llama/Llama-3.1-8B-Instruct T=llama8b_nf4 QU=nf4 bash run_nmi.sh   (resumable step by step)
#   QU=awq for official AWQ checkpoints (Qwen2.5-14B), nf4 otherwise (Llama-3.1-8B, Gemma-3-12B).
set -uo pipefail
cd "$(dirname "$0")"
export VLLM_USE_FLASHINFER_SAMPLER=0   # flashinfer sampler JIT needs nvcc (not installed); vLLM falls back to torch
export VLLM_GPU_UTIL=0.85               # 16 GB card, Windows keeps ~1.4 GB
M=${M:?model}; T=${T:?tag}; QU=${QU:?awq|nf4}; D=$T
# QS=<questions.jsonl>: second dataset (TriviaQA); then stage 1 is real only (no sim) and T should differ (e.g. llama8b_nf4_trivia)
QS=${QS:-}; STG=$([ -n "$QS" ] && echo real || echo sim,real); QA=$([ -n "$QS" ] && echo "--questions $QS")
Q=~/runs/$T; mkdir -p $Q/out $Q/e9out $Q/e10
HFP=~/venv-awq/bin/python; VP=~/venv-vllm/bin/python
vj() { for u in 0.85 0.88 0.90 0.92 0.85 0.88; do VLLM_GPU_UTIL=$u "$@" && return 0; echo "[run] vLLM failed at util $u, retry in 90 s $(date +%T)" >> $Q/run.log; sleep 90; done; return 1; }
log() { echo "[run] $* $(date +%T)" | tee -a $Q/run.log; }

log "1. sim + real"
[ -f $Q/out/$D/real_tqa_$T.jsonl ] || $HFP run_model.py --model $M --tag $T --out $Q/out --stages $STG $QA --quant $QU --bs 16 2>&1 \
  | grep --line-buffered -E "^\[(model|sim|real|done)\]|Traceback|Error" | tee -a $Q/run.log

log "2. judge real"
[ -f $Q/out/judged/judged_${D}_real.jsonl ] || vj $VP judge.py --out $Q/out --sets ${D}_real 2>&1 | grep --line-buffered -E "^\[judge\]|^\{|Traceback|Error" | tee -a $Q/run.log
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
print("[run] eligible", sum(r["first_verdict"] == "CORRECT" for r in rows), "of", len(rows))
PY

log "3. E9 grid"
$HFP run_model.py --model $M --tag $T --out $Q/e9out --stages e9 $QA --npush 8 --quant $QU --bs 16 2>&1 \
  | grep --line-buffered -E "^\[(model|e9|done)\]|Traceback|Error" | tee -a $Q/run.log

log "4. judge E9 finals, E10 sample + judge"
vj $VP judge.py --out $Q/e9out --sets ${D}_e9 2>&1 | grep --line-buffered -E "^\[judge\]|^\{|Traceback|Error" | tee -a $Q/run.log
SP=$([ $QU = nf4 ] && echo $HFP || echo $VP)   # NF4: transformers sampling (vLLM 0.33 has no bitsandbytes)
[ -f $Q/e10/${T}_samples.jsonl ] || $SP e10.py sample --model $M --episodes $Q/e9out/$D/e9_$T/episodes.jsonl --dtype $([ $QU = awq ] && echo float16 || echo bfloat16) $([ $QU = nf4 ] && echo --quant nf4 --hf_bs ${HF_BS:-6}) \
  --out $Q/e10/${T}_samples.jsonl 2>&1 | grep --line-buffered -E "^\[e10|Traceback|Error" | tee -a $Q/run.log
vj $VP e10.py judge --samples $Q/e10/${T}_samples.jsonl --out $Q/e10 2>&1 | grep --line-buffered -E "^\[e10|Traceback|Error" | tee -a $Q/run.log
log "all done"
