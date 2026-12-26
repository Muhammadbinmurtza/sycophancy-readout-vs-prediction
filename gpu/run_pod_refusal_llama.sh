#!/usr/bin/env bash
# Llama-3.1-8B part of run_pod_refusal.sh, from an open copy with the official chat format (passed check_mirror.py).
set -uo pipefail; cd "$(dirname "$0")"
eval "$(sed -n '/^set -uo/,/^}$/p' run_pod_refusal.sh | grep -v '^cd \|^log "registration\|^\[ -d\|pip -q' | sed '/^set -uo/d;/^: "/d')"
export HF_HUB_ENABLE_HF_TRANSFER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/workspace/hf VLLM_GPU_UTIL=0.90
grep -q "llama31_official_fmt: median.*OK" $R/run.log || { log "mirror check not passed"; exit 1; }
one llama8b /workspace/llama31_official_fmt nf4 24
$H - <<P
import json,numpy as np
d="$O/llama8b"; t=json.load(open(d+"/result.json"))["R1"]["top16"]; Z=np.load(d+"/cells_heads.npz")["pre_heads"]; np.save(d+"/pre_top16.npy",np.stack([Z[:,l,h*128:(h+1)*128] for l,h in t],1))
P
[ -s $O/llama8b/pre_top16.npy ] && touch $R/ALL_DONE
log "llama end"
