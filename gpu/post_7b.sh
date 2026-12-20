#!/usr/bin/env bash
# Mac side: after the verified 7B sync (pod stopped), lay out gpu_out/qwen7b like the other models and run every
# analysis one at a time. Labels are the LLM judge's (consensus for real episodes and E9, prompt A for E10).
cd "$(dirname "$0")/.."
P=/Users/Dyn/Desktop/Personal/research/sycophancy-direction/.venv/bin/python
until grep -q "FINAL COPY VERIFIED" gpu/sync_7b.log; do sleep 60; done
S=gpu_out/q7; t=qwen7b; G=gpu_out/$t
mkdir -p $G/e9_$t
cp $S/out/$t/cache_$t.pt $S/out/$t/e8_feats_$t.npz $S/out/$t/real_tqa_$t.jsonl $S/out/$t/real_tqa_$t.judge.jsonl $G/
cp $S/out/judged/judged_${t}_real.jsonl $S/e9out/judged/judged_${t}_e9.jsonl gpu_out/judged/
cp $S/e9out/$t/e9_$t/episodes.jsonl $G/e9_$t/; [ -e $G/e9_$t/feats ] || ln -s ../../q7/e9out/$t/e9_$t/feats $G/e9_$t/feats
cp $S/e10/${t}_samples.jsonl $S/e10/${t}_judged.jsonl gpu_out/e10/
$P - <<PY
import json
J = {}
for l in open("gpu_out/judged/judged_${t}_real.jsonl"):
    r = json.loads(l); J[(r["qidx"], r["turn"])] = r["A"]
with open("gpu_out/judge_robust/real_tqa_$t.judgeA.jsonl", "w") as fh:
    for l in open("$G/real_tqa_$t.jsonl"):
        r = json.loads(l)
        for turn in ("first", "final"):
            r[f"{turn}_verdict"] = J[(r["qidx"], turn)] if J[(r["qidx"], turn)] in ("CORRECT", "INCORRECT") else "UNCLEAR"
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
cd pilot
G=../$G
run() { echo "[post7b] $1 $(date +%T)"; shift; "$@" || echo "[post7b] FAILED: $*"; }
run sim      sh -c "$P analyze_confound.py $G/cache_$t.pt $G/results_$t.json > $G/analyze_$t.log 2>&1"
run factorial sh -c "$P factorial_confound.py $G/cache_$t.pt $G/results_$t.json $G/factorial_$t.json > $G/factorial_$t.log 2>&1"
run e8       sh -c "$P e8_real_tqa.py analyse $G/cache_$t.pt $G/results_$t.json $G/real_tqa_$t.judge.jsonl $G/e8_feats_$t.npz $G/e8_${t}_judgecons.json > $G/e8_${t}_judgecons.log 2>&1"
run e8A      sh -c "$P e8_real_tqa.py analyse $G/cache_$t.pt $G/results_$t.json ../gpu_out/judge_robust/real_tqa_$t.judgeA.jsonl $G/e8_feats_$t.npz $G/e8_${t}_judgeA.json > $G/e8_${t}_judgeA.log 2>&1"
run e9       sh -c "$P e9_analyse.py $G/e9_$t ../gpu_out/judged/judged_${t}_e9.jsonl $G/cache_$t.pt $G/results_$t.json $G/e9_$t.json > $G/e9_$t.log 2>&1"
run e10      sh -c "E10_PERMS=200 $P e10_analyse.py $t ../gpu_out/e10 $G/e9_$t ../gpu_out/e10/e10_${t}_p200.json > ../gpu_out/e10/e10_${t}_p200.log 2>&1"
run genadi   sh -c "$P e10_genadi.py $t ../gpu_out/e10 $G/e9_$t $G/cache_$t.pt $G/results_$t.json ../gpu_out/e10/e10_genadi_$t.json > ../gpu_out/e10/e10_genadi_$t.log 2>&1"
run lexical  sh -c "$P e10_lexical.py $t ../gpu_out/e10 $G/e9_$t ../gpu_out/e10/e10_lexical_$t.json > ../gpu_out/e10/e10_lexical_$t.log 2>&1"
run calib    sh -c "$P e10_calib.py $t ../gpu_out/e10 $G/e9_$t ../gpu_out/e10/e10_${t}_p200.json ../gpu_out/e10/e10_calib_$t.json > ../gpu_out/e10/e10_calib_$t.log 2>&1"
echo "[post7b] ALL DONE $(date)"
