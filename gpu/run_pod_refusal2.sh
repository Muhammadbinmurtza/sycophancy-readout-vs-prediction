#!/usr/bin/env bash
# Pod side, second refusal run (approved 25 Dec 2026, max $10). Order: Gemma-3-12B R1-R4 (registered), Llama steering, Gemma steering (exploratory).
# refusal.py and refusal_analyse.py are the registered files, unchanged.
set -uo pipefail; cd "$(dirname "$0")"
R=/workspace/res; O=$R/refusal; IN=$R/in; mkdir -p $O; log() { echo "[pod] $* $(date -u +%FT%TZ)" | tee -a $R/run.log; }
export HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf VLLM_GPU_UTIL=0.90
(cd $IN && sha256sum -c refusal.sha256) || { log "input hashes differ from the registration"; exit 1; }
echo "22ce1f6a0fdaf17dd605eaa9f24e3b900eed445a6c3429762cd687a7555e9a95  refusal.py
3bc12a47e2bd97b7ae185e6794f2bdb647a1e1cc929e47f3eb748f339d6f2e19  ../pilot/refusal_analyse.py" | sha256sum -c || { log "code differs from the registration"; exit 1; }
log "registration npq4y; hashes match"
[ -d /workspace/venv ] || python -m venv --system-site-packages /workspace/venv
[ -d /workspace/vjudge ] || python -m venv /workspace/vjudge
( while pgrep -f "^/workspace/vjudge/bin/python /workspace/vjudge/bin/pip" >/dev/null; do sleep 3; done; exec /workspace/vjudge/bin/pip -q install "vllm==0.11.0" "transformers>=4.56,<4.58" > /workspace/pipj.log 2>&1 ) & PJ=$!
/workspace/venv/bin/pip -q install "transformers>=4.57,<4.58" "numpy<2.3" accelerate bitsandbytes scikit-learn joblib scipy "datasets<4" 2>&1 | tail -1
H=/workspace/venv/bin/python; V=/workspace/vjudge/bin/python; A="--cells $IN/refusal_cells.jsonl --out $O"; C=$IN/refusal_cells.jsonl
f() { grep --line-buffered -E "^\[(pod|model|mirror|refusal)|^R[1-5]|dirs|Traceback|Error" | tee -a $R/run.log; }
mir() { log "$1 mirror check"; $H check_mirror.py $2 $IN/ref_$1_nf4.npz $IN/ref_$1_nf4.jsonl 2>&1 | f; return ${PIPESTATUS[0]}; }
steer() { # tag model bs
  for b in $3 8 4; do [ -f $O/$1/steer_samples.jsonl ] || { log "$1 steer bs $b"; $H refusal.py steer --model $2 --tag $1 --quant nf4 --bs $b --dirs $O/$1/dirs.npz $A 2>&1 | f; }; done
  log "$1 steer judge"; $V refusal.py judge --tags $1 --out $O 2>&1 | f
  (cd ../pilot && $H refusal_analyse.py steer $O/$1 $O/$1/steer.json > $O/$1/steer.log 2>&1); log "$1 steer done"
}
G=${GEMMA:-unsloth/gemma-3-12b-it}; T=gemma12b; AN=""
if grep -q "$G: SHA-256 of all weight files and tokenizer.json identical" $R/run.log || mir $T $G; then
  log "$T feats"; $H refusal.py feats --model $G --tag $T --quant nf4 --bs 32 --written $IN/refusal_written.jsonl $A 2>&1 | f
  for b in 16 8 4; do [ -f $O/$T/samples.jsonl ] || { log "$T sample bs $b"; $H refusal.py sample --model $G --tag $T --quant nf4 --bs $b $A 2>&1 | f; }; done
  wait $PJ; log "$T judge"; $V refusal.py judge --tags $T --out $O 2>&1 | f
  log "$T analysis (CPU, in parallel)"
  ( cd ../pilot; [ -s $O/$T/result.json ] || REF_JOBS=${REF_JOBS:-4} OMP_NUM_THREADS=2 $H refusal_analyse.py main $O/$T $C $O/$T/result.json 2>&1 | f
    $H - <<P
import json,numpy as np
d="$O/$T"; t=json.load(open(d+"/result.json"))["R1"]["top16"]; n=int(np.load(d+"/greedy.npz")["head_dim"]); Z=np.load(d+"/cells_heads.npz")["pre_heads"]; np.save(d+"/pre_top16.npy",np.stack([Z[:,l,h*n:(h+1)*n] for l,h in t],1))
P
    $H refusal_analyse.py dirs $O/$T $C $O/$T/result.json $O/$T/dirs.npz 2>&1 | f ) & AN=$!
else log "gemma mirror FAILED"; fi
wait $PJ
L=/workspace/llama31_official_fmt; bash make_llama_fmt.sh 2>&1 | tail -3
if grep -q "llama31_official_fmt: median.*OK" $R/run.log || mir llama8b $L; then steer llama8b $L 24; fi
[ -n "$AN" ] && wait $AN; [ -s $O/$T/dirs.npz ] && steer $T $G 16
[ -s $O/$T/result.json ] && [ -s $O/$T/pre_top16.npy ] && [ -s $O/$T/steer.json ] && [ -s $O/llama8b/steer.json ] && touch $R/ALL_DONE
log "end"
