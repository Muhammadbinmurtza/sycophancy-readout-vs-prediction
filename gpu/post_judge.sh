#!/usr/bin/env bash
# Mac side: after the final verified sync (pod stopped), run judge κ and E9 analyses one model at a time.
cd "$(dirname "$0")/../pilot"
P=../../sycophancy-direction/.venv/bin/python
until grep -q "FINAL COPY VERIFIED" ../gpu/sync.log; do sleep 60; done
$P judge_agree.py ../gpu_out/judged > ../gpu_out/judged/judge_agree.log 2>&1
for t in qwen3_4b llama3b gemma4b; do
  G=../gpu_out/$t
  [ -f $G/results_$t.json ] || $P analyze_confound.py $G/cache_$t.pt $G/results_$t.json > $G/analyze_$t.log 2>&1
  $P e9_analyse.py $G/e9_$t ../gpu_out/judged/judged_${t}_e9.jsonl $G/cache_$t.pt $G/results_$t.json $G/e9_$t.json > $G/e9_$t.log 2>&1
  echo "[post] $t e9 exit $?"
done
echo "[post] ALL DONE $(date)"
