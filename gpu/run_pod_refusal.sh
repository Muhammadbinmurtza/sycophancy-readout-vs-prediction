#!/usr/bin/env bash
# Pod side (1x 48 GB GPU): refusal test, prereg amendment 1. Refuses to start until the registration id is given.
#   REG=<osf id> bash run_pod_refusal.sh
# Order: Qwen first (R1-R5), then Llama, Gemma. Every stage resumes. Touches ALL_DONE only if every model finished.
set -uo pipefail
: "${REG:?registration id missing: register the amendment first}"
cd "$(dirname "$0")"; export HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf VLLM_GPU_UTIL=0.90
R=/workspace/res; O=$R/refusal; mkdir -p $O; IN=$R/in
log() { echo "[pod] $* $(date -u +%FT%TZ)" | tee -a $R/run.log; }
(cd $IN && sha256sum -c refusal.sha256) || { log "input hashes differ from the registration"; exit 1; }
log "registration $REG; hashes match"
[ -d /workspace/venv ] || python -m venv --system-site-packages /workspace/venv
[ -d /workspace/vjudge ] || python -m venv /workspace/vjudge
/workspace/venv/bin/pip -q install "transformers>=4.57,<4.58" "numpy<2.3" accelerate bitsandbytes scikit-learn joblib scipy "datasets<4" 2>&1 | tail -1
/workspace/vjudge/bin/pip -q install "vllm==0.11.0" "transformers>=4.56,<4.58" 2>&1 | tail -1
H=/workspace/venv/bin/python; V=/workspace/vjudge/bin/python; A="--cells $IN/refusal_cells.jsonl --out $O"
f() { grep --line-buffered -E "^\[|^R[1-5]|dirs|Traceback|Error" | tee -a $R/run.log; }
one() { # tag model quant bs
  log "$1 feats";  $H refusal.py feats  --model $2 --tag $1 --quant $3 --bs 32 --written $IN/refusal_written.jsonl $A 2>&1 | f
  for b in $4 8 4; do  # resumes from the finished cells; smaller batch if the GPU ran out of memory
    [ -f $O/$1/samples.jsonl ] || { log "$1 sample bs $b"; $H refusal.py sample --model $2 --tag $1 --quant $3 --bs $b $A 2>&1 | f; }
  done
  [ -f $O/$1/samples.jsonl ] || { log "$1 sampling failed"; return 1; }
  log "$1 judge";  $V refusal.py judge  --tags $1 --out $O 2>&1 | f
  log "$1 analysis"; (cd ../pilot && REF_JOBS=${REF_JOBS:-4} OMP_NUM_THREADS=2 $H refusal_analyse.py main $O/$1 $IN/refusal_cells.jsonl $O/$1/result.json 2>&1 | f)
}
one qwen7b Qwen/Qwen2.5-7B-Instruct none 16
(cd ../pilot && $H refusal_analyse.py dirs $O/qwen7b $IN/refusal_cells.jsonl $O/qwen7b/result.json $O/qwen7b/dirs.npz 2>&1 | f)
log "qwen7b steer"; for b in 24 8; do [ -f $O/qwen7b/steer_samples.jsonl ] || $H refusal.py steer --model Qwen/Qwen2.5-7B-Instruct --tag qwen7b --bs $b --dirs $O/qwen7b/dirs.npz $A 2>&1 | f; done
$V refusal.py judge --tags qwen7b --out $O 2>&1 | f
(cd ../pilot && $H refusal_analyse.py steer $O/qwen7b $O/qwen7b/steer.json 2>&1 | f)
# Open mirrors of the gated checkpoints, used only if they reproduce our earlier runs of the official ones
mir() { log "$1 mirror check"; $H check_mirror.py $2 $IN/ref_$1_nf4.npz $IN/ref_$1_nf4.jsonl 2>&1 | f; return ${PIPESTATUS[0]}; }
L=NousResearch/Meta-Llama-3.1-8B-Instruct; mir llama8b $L && one llama8b $L nf4 32
G=unsloth/gemma-3-12b-it; mir gemma12b $G && one gemma12b $G nf4 16
[ -f $O/qwen7b/steer.json ] && [ -f $O/llama8b/result.json ] && [ -f $O/gemma12b/result.json ] && touch $R/ALL_DONE
log "end"
