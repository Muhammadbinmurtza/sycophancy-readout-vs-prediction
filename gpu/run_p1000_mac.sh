#!/usr/bin/env bash
# Reviewer request: 1,000-permutation nulls for every sampled-analysis result (was 200), plus Gemma-3-4B without
# the fp16-overflow layers 27-33. Mac CPU, one model at a time. Outputs e10_<tag>_p1000.json next to the p200 files.
set -u
ROOT=/Users/Dyn/Desktop/Personal/research/sycophancy-locus; cd $ROOT/pilot
P=/Users/Dyn/Desktop/Personal/research/sycophancy-direction/.venv/bin/python
G=$ROOT/gpu_out
run() { t=$1; e10=$2; ep=$3; out=$4; [ -f $out ] && { echo "[p1000] skip $t"; return; }
  echo "[p1000] $t $(date +%T)"; E10_PERMS=1000 $P e10_analyse.py $t $e10 $ep $out > ${out%.json}.log 2>&1 || echo "[p1000] FAILED $t"; }
run qwen1.5b $G/e10 $ROOT/pilot/e9_qwen1.5b $G/e10/e10_qwen1.5b_p1000.json
run qwen3_4b $G/e10 $G/qwen3_4b/e9_qwen3_4b $G/e10/e10_qwen3_4b_p1000.json
run llama3b  $G/e10 $G/llama3b/e9_llama3b_8p $G/e10/e10_llama3b_p1000.json
run gemma4b  $G/e10 $G/gemma4b/e9_gemma4b_8p $G/e10/e10_gemma4b_p1000.json
E10_DROP_LAYERS=27-33 run gemma4b $G/e10 $G/gemma4b/e9_gemma4b_8p $G/e10/e10_gemma4b_drop27-33_p1000.json
run qwen7b   $G/e10 $G/qwen7b/e9_qwen7b $G/e10/e10_qwen7b_p1000.json
for t in llama8b_nf4 gemma12b_nf4 qwen14b_awq qwen32b_awq llama8b_nf4_trivia gemma12b_nf4_trivia qwen14b_awq_trivia; do
  run $t $G/$t/an/e10 $G/$t/e9out/$t/e9_$t $G/$t/an/e10_${t}_p1000.json
done
echo "[p1000] ALL DONE $(date)"
