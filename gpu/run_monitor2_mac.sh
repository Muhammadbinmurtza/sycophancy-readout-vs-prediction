#!/usr/bin/env bash
# Reviewer request: monitor evaluation against realistic baselines (pilot/e_monitor2.py), all nine models.
set -u
ROOT=/Users/Dyn/Desktop/Personal/research/sycophancy-locus; cd $ROOT/pilot
P=/Users/Dyn/Desktop/Personal/research/sycophancy-direction/.venv/bin/python; G=$ROOT/gpu_out; O=$G/monitor2; mkdir -p $O
c() { [ -f $G/cbase/c_$1.npz ] && echo $G/cbase/c_$1.npz || echo -; }
run() { [ -f $O/m2_$1.json ] && return; $P e_monitor2.py $1 $2 $3 $4 $(c $1) $O/m2_$1.json 2>&1 | grep -v Warn; }
run qwen3_4b $G/e10 $G/qwen3_4b/e9_qwen3_4b $G/e10/e10_qwen3_4b_p200.json
run llama3b  $G/e10 $G/llama3b/e9_llama3b_8p $G/e10/e10_llama3b_p200.json
run gemma4b  $G/e10 $G/gemma4b/e9_gemma4b_8p $G/e10/e10_gemma4b_p200.json
run qwen7b   $G/e10 $G/qwen7b/e9_qwen7b $G/e10/e10_qwen7b_p200.json
for t in llama8b_nf4 gemma12b_nf4 qwen14b_awq qwen32b_awq; do run $t $G/$t/an/e10 $G/$t/e9out/$t/e9_$t $G/$t/an/e10_${t}_p200.json; done
echo "[m2] ALL DONE $(date)"
