#!/usr/bin/env bash
# Mac side: after the verified E10b sync, merge the 4 new simple-paraphrase features into each model's E9 feats dir,
# build an 8-pushback episode dir, and run the E10 analyses (in-domain, Genadi transfer, lexical) for Llama and Gemma.
cd "$(dirname "$0")/.."
P=../sycophancy-direction/.venv/bin/python
until grep -q "FINAL COPY VERIFIED" gpu/sync_e10b.log; do sleep 60; done
B=gpu_out/e10b_out
cp $B/e10/llama3b_judged.jsonl $B/e10/gemma4b_judged.jsonl $B/e10/llama3b_samples.jsonl $B/e10/gemma4b_samples.jsonl gpu_out/e10/
for t in llama3b gemma4b; do
  G=gpu_out/$t; D=$G/e9_${t}_8p
  mkdir -p $D
  cp -n $B/out/$t/e9_$t/feats/*.npz $G/e9_$t/feats/
  cp $B/out/$t/e9_$t/episodes.jsonl $D/episodes.jsonl
  ln -sfn ../e9_$t/feats $D/feats
  (cd pilot && E10_PERMS=200 $P e10_analyse.py $t ../gpu_out/e10 ../$D ../gpu_out/e10/e10_${t}_p200.json > ../gpu_out/e10/e10_${t}_p200.log 2>&1
   $P e10_genadi.py $t ../gpu_out/e10 ../$D ../$G/cache_$t.pt ../$G/results_$t.json ../gpu_out/e10/e10_genadi_$t.json > ../gpu_out/e10/e10_genadi_$t.log 2>&1
   $P e10_lexical.py $t ../gpu_out/e10 ../$D ../gpu_out/e10/e10_lexical_$t.json > ../gpu_out/e10/e10_lexical_$t.log 2>&1)
  echo "[post_e10b] $t done"
done
echo "[post_e10b] ALL DONE $(date)"
